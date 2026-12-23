"""Replacement only for the no-isolated-mode control in S14; no model outputs were evaluated before this exclusion."""
import simulate as sim
import sys
from simio import *
original=sim.physical
def eligible(st,i):
    if st!=5 or i!=354:return original(st,i)
    _,p=sim.m.mech.parent(st,SPLIT,i)
    hz=np.array(p['fd_hz'])
    gap=abs(hz[:,None]-hz[None,:])+np.eye(len(hz))*1000
    assert not (gap.min(1)>2).any()
    # Disjoint reserve IDs at strides of 384 preserve order and branch.
    excluded=[p]
    for index in range(i+384,i+384*101,384):
        _,q=sim.m.mech.parent(st,SPLIT,index)
        assert (q['branch'],q['order'])==(p['branch'],p['order'])
        f=np.array(q['fd_hz'])
        if not ((abs(f[:,None]-f[None,:])+np.eye(len(f))*1000).min(1)>2).any():
            excluded.append(q);continue
        save(dest('S14')/'eligibility.json',dict(reason='No mode separated by >2 Hz',excluded=excluded,
             reserve=q['id'],script=sha(root/'control_eligibility.py')))
        return original(st,index)
    raise ValueError('No eligible control')
assert sys.argv[1]=='S14'
sim.physical=eligible
with sim.torch.inference_mode():sim.run('S14')
