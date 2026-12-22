"""Frozen SK2 plus chain merge from the historical modal benchmark."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
from scipy.linalg import lstsq
ORDERS=list(range(2,37,2))
CUT=5.071567770038975
def relative(a: complex | float, b: complex | float) -> float | None:
    d = max(abs(a), abs(b))
    return abs(a - b) / d if d > 0 else None


def pole_distance(a: dict, b: dict) -> float | None:
    ra = complex(a["residue_real"], a["residue_imag"])
    rb = complex(b["residue_real"], b["residue_imag"])
    vals = [relative(a["frequency_Hz"], b["frequency_Hz"]), relative(a["damping"], b["damping"]), relative(ra, rb)]
    limits = [0.005, 0.10, 0.15]
    if any(v is None or v > lim for v, lim in zip(vals, limits)):
        return None
    return float(sum(v / lim for v, lim in zip(vals, limits)))


def stable_chains(poles: list[dict], curve: str) -> list[dict]:
    by_order = {p: sorted([x for x in poles if x["order"] == p and x["reason"] == "accepted"],
                          key=lambda x: (x["frequency_Hz"], x["damping"], x["pole_index"])) for p in ORDERS}
    chains: list[list[dict]] = [[x] for x in by_order[ORDERS[0]]]
    for prev_order, order in zip(ORDERS[:-1], ORDERS[1:]):
        prev = [c for c in chains if c[-1]["order"] == prev_order]
        curr = by_order[order]
        if prev and curr:
            cost = np.full((len(prev), len(curr) + len(prev)), 10.0)
            for i, chain in enumerate(prev):
                cost[i, len(curr) + i] = 4.0
                for j, candidate in enumerate(curr):
                    dist = pole_distance(chain[-1], candidate)
                    if dist is not None:
                        cost[i, j] = dist + 1e-12 * (i * len(curr) + j)
            rr, cc = linear_sum_assignment(cost)
            used = set()
            for i, j in zip(rr, cc):
                if j < len(curr) and cost[i, j] < 4.0:
                    prev[i].append(curr[j]); used.add(j)
            for j, candidate in enumerate(curr):
                if j not in used:
                    chains.append([candidate])
        else:
            chains.extend([[candidate] for candidate in curr])
    chains = [c for c in chains if len(c) >= 3]
    # Fragment merging is allowed only when both representative poles pass the
    # original fixed thresholds and no order is shared.
    changed = True
    while changed:
        changed = False
        for i in range(len(chains)):
            if changed: break
            for j in range(i + 1, len(chains)):
                if set(x["order"] for x in chains[i]) & set(x["order"] for x in chains[j]):
                    continue
                ai = min(chains[i], key=lambda x: abs(x["frequency_Hz"] - np.median([v["frequency_Hz"] for v in chains[i]])))
                bj = min(chains[j], key=lambda x: abs(x["frequency_Hz"] - np.median([v["frequency_Hz"] for v in chains[j]])))
                if pole_distance(ai, bj) is not None:
                    chains[i] = sorted(chains[i] + chains[j], key=lambda x: x["order"])
                    chains.pop(j); changed = True; break
    output = []
    for ix, chain in enumerate(chains):
        output.append({"curve": curve, "chain_id": ix, "orders": ",".join(str(x["order"]) for x in chain),
                       "member_poles": ",".join(f"{x['order']}:{x['pole_index']}" for x in chain),
                       "member_count": len(chain), "frequency_Hz": float(np.median([x["frequency_Hz"] for x in chain])),
                       "damping": float(np.median([x["damping"] for x in chain])),
                       "residue_real": float(np.median([x["residue_real"] for x in chain])),
                       "residue_imag": float(np.median([x["residue_imag"] for x in chain]))})
    return sorted(output, key=lambda x: (x["frequency_Hz"], x["damping"], x["chain_id"]))


def longest(sequence):
    prev=None;run=best=0
    for q in map(int,sequence.split(",")):
        run=run+1 if prev is not None and q==prev+2 else 1
        prev=q;best=max(best,run)
    return best


@lru_cache(maxsize=24)
def vandermonde(n,sample_rate):
    g=np.fft.rfftfreq(n,1/512)
    return np.exp(-2j*np.pi*g[:,None]*np.arange(max(ORDERS)+1)/sample_rate)


def poles(h,w,v,sample_rate,lower,upper):
    """Real-coefficient rational SK, linear fit and two denominator reweightings."""
    rms=np.sqrt(np.mean(abs(h)**2))
    if rms==0:return np.empty(0),np.empty(0),np.empty(0)
    hn=h/rms; b=-np.r_[hn.real,hn.imag]
    vg=np.r_[v.real,v.imag];hv=hn[:,None]*v;dv=np.r_[hv.real,hv.imag]
    limit=1e-8*abs(h).max();roots=[]
    for k in ORDERS:
        design=np.column_stack((dv[:,1:k+1],-vg[:,:k+1]))
        denominator=np.ones(len(h))
        for _ in range(3):
            weight=w/denominator;wt=np.tile(weight,2)
            aw=np.asfortranarray(design*wt[:,None])
            scales=np.linalg.norm(aw,axis=0)
            fitted=lstsq(aw/scales,b*wt,cond=max(aw.shape)*np.finfo(float).eps,
                         lapack_driver="gelsd",check_finite=False)[0]/scales
            den=np.r_[1.,fitted[:k]];val=abs(v[:,:k+1]@den)
            denominator=np.maximum(val, np.sqrt(np.finfo(float).eps)*val.max())
        num=fitted[k:]*rms
        rr=np.roots(den);der=np.polyder(den)
        for i in np.flatnonzero((rr.imag>0)&(abs(rr)>0)&(abs(rr)<1)):
            z=rr[i];s=sample_rate*np.log(z)
            fn=abs(s)/(2*np.pi);zeta=-s.real/abs(s)
            derivative=np.polyval(der,z)
            if not (lower<=fn<=upper and 0<zeta<1 and abs(derivative)>1e-14):continue
            res=np.polyval(num,z)/derivative
            if abs(res/z)<limit:continue
            roots.append(dict(order=k,pole_index=int(i),reason="accepted",frequency_Hz=fn,damping=zeta,
                              residue_real=res.real,residue_imag=res.imag))
    chain=stable_chains(roots,"sweep")
    fn=np.array([r["frequency_Hz"] for r in chain]);z=np.array([r["damping"] for r in chain])
    return fn*np.sqrt(1-z*z),2*np.pi*fn*z,np.array([longest(r["orders"]) for r in chain])


def force_spectrum(force,pre):
    joined=np.asarray(force,dtype=float).copy()
    if len(pre):joined[-len(pre):]+=pre
    return np.fft.rfft(joined)


