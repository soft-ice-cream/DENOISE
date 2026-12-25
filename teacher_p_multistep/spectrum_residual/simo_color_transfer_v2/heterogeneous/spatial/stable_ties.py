"""Explicit median ties for the IPPT pLSCF readout. No dependency on the neural model.
Use H[bin, response, excitation] and the increasing, equally spaced IPPT frequency grid.
The underlying order path, pole filters, MAC evaluation and least squares are unchanged.
"""
import numpy as np
from ippt_plscf import pair, poles, residues

def median_member(run):
    """Select an actual pole, breaking an exact middle tie by the original traversal."""
    if not run:
        raise ValueError('empty pole chain')
    fs = sorted(z.imag for z, _ in run)
    lo, hi = fs[(len(fs)-1)//2], fs[len(fs)//2]
    return next(q for q in run if q[0].imag == lo or q[0].imag == hi)

def stable_ties(H, f):
    """Use only on the 160:4:1200 Hz four-position, three-output truss benchmark."""
    H = np.asarray(H, dtype=np.complex128)
    f = np.asarray(f, dtype=np.float64)
    if H.shape != (261, 3, 4) or not np.array_equal(f, np.arange(160., 1201., 4.)):
        raise ValueError('requires [261,3,4] FRFs on 160:4:1200 Hz')
    if not np.all(np.isfinite(H)):
        raise ValueError('nonfinite FRF')
    runs, prev, idx = [], [], []
    for order in range(16, 65, 4):
        p = poles(H, f, order // H.shape[-1])
        now = [dict(f=v.imag/(2*np.pi), z=-v.real/abs(v)) for v in p]
        match = pair(now, prev, 4, True)
        ids = []
        for j, v in enumerate(p):
            if j in match:
                key = idx[match[j]]
            else:
                key = len(runs)
                runs.append([])
            runs[key].append((v, order))
            ids.append(key)
        prev, idx = now, ids
    cand = []
    for run in sorted(runs, key=lambda x: -len(x)):
        if len(run) < 3:
            continue
        v, order = median_member(run)
        if all(abs(v.imag-q[0].imag) > 8*np.pi for q in cand):
            cand.append((v, len(run), order))
    modes = residues(H, f, np.array([q[0] for q in cand]))
    return sorted([dict(m, orders=n, order=k) for m, (_, n, k) in zip(modes, cand, strict=True)],
                  key=lambda x: x['f'])
