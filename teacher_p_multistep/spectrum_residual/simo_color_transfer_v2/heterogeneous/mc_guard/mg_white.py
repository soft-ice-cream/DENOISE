"""Quiet-record test. No vibration signal or added noise spectrum enters the decision.
Exact within the i.i.d. multivariate Gaussian white null for rectangular complete FFTs.
"""
from functools import lru_cache
import numpy as np

@lru_cache(None)
def draws(n):
    # Predeclared, independent of all response, calibration and training seeds.
    r=np.random.default_rng([296009,n])
    return np.stack([r.permutation(n) for _ in range(199)])
def permutation(q,more=False):
    # q [number of full independent segments, channels, native length].
    # Never use zero-padded or smoothed Fourier bins in this test.
    q=np.asarray(q,dtype=float)
    if q.ndim!=3 or q.shape[-1]<32 or q.shape[-1]%2:raise ValueError('need even length')
    p=(abs(np.fft.rfft(q,axis=-1,norm='ortho')[...,1:-1])**2).mean(0)
    n=p.shape[-1]//2
    a=p[:,:2*n:2];b=p[:,1:2*n:2]
    # Condition on both unordered column sets. The denominator is permutation invariant.
    a=a/np.maximum(a.mean(1,keepdims=True),1e-30)-1
    b=b/np.maximum(b.mean(1,keepdims=True),1e-30)-1
    obs=(a*b).sum()
    count=0
    tested=0
    for idx in np.array_split(draws(n),[4,19,49,99,149]):
        hits=np.einsum('cf,cif->i',a,b[:,idx],optimize=False)
        count+=np.count_nonzero(hits>=obs-1e-12*max(abs(obs),1.))
        tested+=len(idx)
        if count and not more:break
    # Stop early only on a definite decision. Never present a truncated p-value as exact.
    return dict(active=bool(count==0),p_lower=(1+count)/200.,p_upper=(200-tested+count)/200.,
       evaluated=tested,width=q.shape[-1],windows=len(q),stat=float(obs/a.size))
def softshape(d,effective):
    # Pointwise comparator only. Recenter to retain the same zero-lag noise power.
    ell=np.log(d)
    z=np.sign(ell)*np.maximum(abs(ell)-2./np.sqrt(max(1.,5*effective)),0.)
    d0=np.exp(z)
    m=(2*d0.sum(1)-d0[:,0]-d0[:,-1])/2048
    return d0/m[:,None]
