"""Single-response complex FRF reader, same impulse convention, cutoff and matching."""
import mechanical as physics
import stable as old
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import linear_sum_assignment
FS, N, FREQ = physics.FS, physics.N, physics.FREQ
HISTORICAL_CUT = old.CUT
BANDS = {"common": (10.,100.), "legacy_band": (10.,204.8),
         "full": (10.,220.), "high_extension": (204.8,220.)}
ABS_FLOOR = np.finfo(float).tiny


def setup(force, pre):
    spectrum = old.force_spectrum(force,pre)
    require_force = abs(spectrum[0])
    if not (require_force > 1e-14):
        raise ValueError("Force impulse below numerical threshold")
    passband = physics.acquisition()[-1]
    energized = abs(spectrum) >= .1*require_force
    mask = passband & energized & (FREQ >= 10.) & (FREQ <= 220.)
    if int(mask.sum()) < 74:
        raise ValueError("Insufficient supported force lines")
    weights = abs(spectrum[mask])
    weights /= physics.rms(weights)
    return dict(spectrum=spectrum,passband=passband,energized=energized,mask=mask,w=weights,
                v=old.vandermonde(N,FS)[mask],unit_spectrum=physics.acquisition()[-2])


def conform(wave, info):
    h = np.zeros(len(FREQ), dtype=np.complex128)
    valid = info["mask"]
    h[valid] = np.fft.rfft(wave)[valid]/info["spectrum"][valid]
    return h


def complex_fit(h, fd, alpha, info):
    """Exact finite-window pole basis, plus independently fitted real direct term."""
    p = -alpha+2j*np.pi*fd
    k = p**2/(1j*p.imag)
    z = k[:,None]*physics.filtered_states(p)
    unit = physics.acquisition()[7]
    waves = np.vstack((z.real, -z.imag, unit))
    mask = info["mask"]
    B = np.fft.rfft(waves,axis=1)[:,mask].T/info["unit_spectrum"][mask,None]
    A = np.r_[B.real,B.imag]
    scales = np.linalg.norm(A,axis=0)
    coef = lstsq(A/scales, np.r_[h.real,h.imag], cond=1e-10, lapack_driver="gelsd",
                 check_finite=False)[0]/scales
    m = len(p)
    kappa = coef[:m]+1j*coef[m:2*m]
    one = B[:,:m]*coef[:m]+B[:,m:2*m]*coef[m:2*m]
    strength = np.linalg.norm(one,axis=0)/max(np.linalg.norm(h),ABS_FLOOR)
    return kappa, float(coef[-1]), float(physics.relative(B@coef,h)), strength


def detect(h, info):
    fd, alpha, stability = old.poles(h[info["mask"]],info["w"],info["v"],FS,10.,220.)
    if not len(fd):
        return [], None, None
    coef, direct, fit_error, strength = complex_fit(h[info["mask"]],fd,alpha,info)
    confidence = stability+2/np.pi*np.arctan(strength)
    zeta = alpha/np.hypot(alpha,2*np.pi*fd)
    rows = [dict(candidate=i,fd=float(f),alpha=float(a),zeta=float(z),orders=int(n),
                 residue_real=float(k.real),residue_imag=float(k.imag),
                 fitted_energy_norm_ratio=float(e),score=float(s)) for i,(f,a,z,n,k,e,s)
            in enumerate(zip(fd,alpha,zeta,stability,coef,strength,confidence,strict=True))]
    return rows,direct,fit_error


def indices(frequencies):
    return np.clip(np.floor(np.asarray(frequencies)*4+.5).astype(int),0,len(FREQ)-1)


def band_mask(mask, name):
    low,high = BANDS[name]
    return mask & (FREQ >= low) & (FREQ <= high)


def eligible(fd, mask, name):
    low,high = BANDS[name]
    f = np.asarray(fd)
    return (f >= low)&(f <= high)&mask[indices(f)]


def score_modes(truth, pops, mask, name, cut):
    fd = np.asarray(truth["fd_hz"])
    valid = eligible(fd,mask,name)
    physical = int(np.count_nonzero((fd >= BANDS[name][0])&(fd <= BANDS[name][1])))
    with_force = int(valid.sum())
    if truth["hidden_index"] is not None:
        valid[truth["hidden_index"]] = False
    goals = np.flatnonzero(valid)
    candidates = np.array([r["fd"] for r in pops])
    use = np.flatnonzero(eligible(candidates,mask,name)&(np.array([r["score"] for r in pops]) >= cut))
    delta = abs(fd[goals,None]-candidates[use])
    i,j = linear_sum_assignment(np.where(delta <= 1,delta,1e6))
    match = delta[i,j] <= 1.
    linked = list(zip(goals[i[match]].tolist(),use[j[match]].tolist(),strict=True))
    hits = len(linked)
    repeat = int(any(np.count_nonzero(delta[k] <= 1.)>1 for k in range(len(goals))))
    extra = len(use)-hits
    weak = np.asarray(truth["isolated_h_peak"])
    is_weak = weak <= .2*weak.max()
    common = dict(n_physical=len(fd),n_band=physical,n_force_supported=with_force,
                  n_eligible=len(goals), hits=hits, reported=len(use), extras=extra,
                  complete=int(hits==len(goals)==len(use)), any_extra=int(extra>0),
                  lowest_eligible=int(0 in goals), lowest_hit=int(any(k==0 for k,_ in linked)),
                  highest_eligible=int(len(fd)-1 in goals), highest_hit=int(any(k==len(fd)-1 for k,_ in linked)),
                  weak_eligible=int(is_weak[goals].sum()), weak_hit=sum(int(is_weak[k]) for k,_ in linked),
                  strong_eligible=int((~is_weak[goals]).sum()), strong_hit=sum(int(not is_weak[k]) for k,_ in linked),
                  extra_near_removed=0, duplicate_near_truth=repeat)
    hidden = truth["hidden_index"]
    if hidden is not None:
        assigned = {j for _,j in linked}
        common["extra_near_removed"] = sum(int(abs(pops[j]["fd"]-fd[hidden])<=1.) for j in use if j not in assigned)
    pairs = [(i,i+1) for i in range(len(fd)-1) if i in goals and i+1 in goals and fd[i+1]-fd[i]<=4.]
    matched = {k for k,_ in linked}
    common["near_pairs"] = len(pairs)
    common["near_pairs_both"] = sum(int(a in matched and b in matched) for a,b in pairs)
    common["near_pairs_one"] = sum(int((a in matched)!=(b in matched)) for a,b in pairs)
    return common,linked,goals.tolist(),use.tolist()


