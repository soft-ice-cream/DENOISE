"""Fixed midpoint ablation. Only y, noise covariance, and an independent noise calibration."""
import numpy as np
from marginal_noise import adapt,joint,estimate,zero_lag
ARMS=['raw','Wjoint','MU','M','MixU','Mix','eWjoint','eM','eMix']
def all_waves(net,heads,test,cal,level=None):
    a,n=adapt(net,heads,test,level=level)
    b,m=adapt(net,heads,cal,level=level)
    ans=[]
    for t,h,(y,K),(u,E) in zip(a,b,test,cal,strict=True):
        assert np.array_equal(y,u)
        v=dict(raw=y,Wjoint=joint(y,K),MU=t['MU'],M=t['M'],eWjoint=joint(u,E),eM=h['M'])
        v.update(MixU=(v['MU']+v['Wjoint'])*.5,Mix=(v['M']+v['Wjoint'])*.5,eMix=(v['eM']+v['eWjoint'])*.5)
        assert all(np.isfinite(w).all() and w.shape==y.shape for w in v.values())
        ans.append(v)
    return ans,n+m

def closure(v,x):
    # Physical time domain only. The aggregate script also verifies independent FRF errors.
    e=[]
    for a,b,r in [('M','Wjoint','Mix'),('MU','Wjoint','MixU'),('eM','eWjoint','eMix')]:
        y,z=v[a]-x,v[b]-x
        q=np.sum((v[r]-x)**2)
        l=.5*np.sum(y*y)+.5*np.sum(z*z)-.25*np.sum((y-z)**2)
        e.append(abs(q-l)/(1+abs(q)))
    assert max(e)<1.e-12
    return max(e)
