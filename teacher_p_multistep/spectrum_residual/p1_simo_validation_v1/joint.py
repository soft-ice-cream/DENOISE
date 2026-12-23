"""Shared-denominator real SK2, one numerator and complex residue per sensor.
Stabilization adapted from frozen stable.py, replacing the scalar residue by a vector.
"""
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import linear_sum_assignment
import mechanical as mech, reader as rd, stable
ORDERS=stable.ORDERS
EPS=np.finfo(float).eps
def pole_distance(a,b):
    ra=a['residue_real']+1j*a['residue_imag']
    rb=b['residue_real']+1j*b['residue_imag']
    df=stable.relative(a['frequency_Hz'],b['frequency_Hz'])
    dz=stable.relative(a['damping'],b['damping'])
    dr=np.linalg.norm(ra-rb)/max(np.linalg.norm(ra),np.linalg.norm(rb),1.e-300)
    if df is None or dz is None or df>.005 or dz>.10 or dr>.15:return None
    return float(df/.005+dz/.10+dr/.15)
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
                       "residue_real": np.median([x["residue_real"] for x in chain],axis=0),
                       "residue_imag": np.median([x["residue_imag"] for x in chain],axis=0)})
    return sorted(output, key=lambda x: (x["frequency_Hz"], x["damping"], x["chain_id"]))



def ls(A,b):
    sc=np.linalg.norm(A,axis=0)
    sc[sc==0]=1
    v=lstsq(A/sc,b,cond=max(A.shape)*EPS,lapack_driver='gelsd',check_finite=False)[0]
    return v/sc if v.ndim==1 else v/sc[:,None]

def step(X,Y,w,k):
    # min sum ||diag(w_c)(Y_c d - X n_c)||^2, d0=1.
    # Thin QR eliminates the individual numerators without normal equations.
    blocks=[];terms=[]
    for i in range(len(w)):
        shape=w[i,:,None]
        A=X[:,:k+1]*shape
        B=Y[i,:,:k+1]*shape
        Q=np.linalg.qr(A,mode='reduced')[0]
        blocks.append(B-Q@(Q.T@B))
        terms.append((A,B))
    E=np.vstack(blocks)
    d=np.r_[1.,ls(E[:,1:],-E[:,0])]
    return d,np.stack([ls(A,B@d) for A,B in terms])

def roots(H,weights,V):
    amp=np.sqrt(np.mean(abs(H)**2))
    assert amp>0 and H.shape==weights.shape
    X=np.r_[V.real,V.imag]
    hv=H[:,:,None]/amp*V[None,:,:]
    Y=np.concatenate([hv.real,hv.imag],axis=1)
    raw=[]
    for k in ORDERS:
        previous=np.ones(H.shape[1])
        for _ in range(3):
            w=np.tile(weights/previous,(1,2))
            den,nums=step(X,Y,w,k)
            val=abs(V[:,:k+1]@den)
            previous=np.maximum(val,np.sqrt(EPS)*val.max())
        R=np.roots(den);der=np.polyder(den)
        for j in np.flatnonzero((R.imag>0)&(abs(R)>0)&(abs(R)<1)):
            z=R[j];p=mech.FS*np.log(z)
            fn=abs(p)/(2*np.pi);zeta=-p.real/abs(p)
            dv=np.polyval(der,z)
            if not (10<=fn<=220 and 0<zeta<1 and abs(dv)>1e-14):continue
            res=amp*(nums@(z**np.arange(k,-1,-1)))/dv
            if np.linalg.norm(res/z)<1e-8*np.linalg.norm(H,axis=0).max():continue
            raw.append(dict(order=k,pole_index=int(j),reason='accepted',frequency_Hz=float(fn),
                damping=float(zeta),residue_real=res.real,residue_imag=res.imag))
    return raw
def vectors(H,fd,alpha,info):
    p=-alpha+2j*np.pi*fd
    B=(p**2/(1j*p.imag))[:,None]*mech.filtered_states(p)
    unit=mech.acquisition()[7]
    mask=info['mask']
    Z=np.fft.rfft(np.vstack((B.real,-B.imag,unit)))[:,mask].T/info['unit_spectrum'][mask,None]
    A=np.r_[Z.real,Z.imag]
    sc=np.linalg.norm(A,axis=0)
    C=lstsq(A/sc,np.r_[H.real.T,H.imag.T],cond=1.e-10,lapack_driver='gelsd',check_finite=False)[0]/sc[:,None]
    m=len(p);shape=C[:m]+1j*C[m:2*m]
    cols=Z[:,:m,None]*C[None,:m]+Z[:,m:2*m,None]*C[None,m:2*m]
    strength=np.linalg.norm(cols,axis=(0,2))/max(np.linalg.norm(H),1.e-300)
    return shape,strength
def weights(info,k):
    w=np.broadcast_to(abs(info['spectrum'][info['mask']]),k.shape).copy()
    w/=np.sqrt(np.maximum(k,EPS*k.max()))
    return w/np.sqrt(np.mean(w*w))
def detect(H,w,info):
    raw=roots(H,w,info['v'])
    c=stable_chains(raw,'joint')
    if not c:return []
    f=np.array([x['frequency_Hz'] for x in c]);z=np.array([x['damping'] for x in c])
    fd=f*np.sqrt(1-z*z);alpha=2*np.pi*f*z
    phi,strength=vectors(H,fd,alpha,info)
    return [dict(fd=fd[j],zeta=z[j],alpha=alpha[j],shape_re=phi[j].real,shape_im=phi[j].imag,
        score=stable.longest(x['orders'])+2/np.pi*np.arctan(strength[j]),orders=x['orders'])
        for j,x in enumerate(c)]
def sanity():
    info=rd.setup(*mech.acquisition()[7:9])
    V=info['v'];X=np.r_[V.real,V.imag]
    p=np.array([-.8+2j*np.pi*24,-1.9+2j*np.pi*146])
    den=np.poly(np.exp(np.r_[p,p.conj()]/mech.FS)).real
    rng=np.random.default_rng(272211)
    nums=rng.normal(size=(3,5))
    H=(nums@V[:,:5].T)/(V[:,:5]@den)
    W=rng.uniform(.5,1.5,H.shape)
    Y=H[:,:,None]*V
    d,n=step(X,np.concatenate([Y.real,Y.imag],axis=1),np.tile(W,(1,2)),4)
    assert abs(d-den).max()<1.e-8 and abs(n-nums).max()<1.e-8
    # Independent dense noisy joint fit, with different sensor weights.
    A=[];b=[];h=H+.03*rng.normal(size=H.shape)
    Y=h[:,:,None]*V
    d1,n1=step(X,np.concatenate([Y.real,Y.imag],axis=1),np.tile(W,(1,2)),4)
    for i in range(3):
        a=np.zeros((len(V),19),complex);a[:,:4]=Y[i,:,1:5];a[:,4+5*i:9+5*i]=-V[:,:5]
        A.append(a*W[i,:,None]);b.append(-h[i]*W[i])
    A=np.vstack(A);b=np.concatenate(b)
    beta=np.linalg.lstsq(np.r_[A.real,A.imag],np.r_[b.real,b.imag],rcond=None)[0]
    gap=abs(beta-np.r_[d1[1:],n1.ravel()]).max()
    assert gap<1e-8
    return dict(den_err=max(abs(d-den)),num_err=abs(n-nums).max(),noisy_joint_error=gap)
