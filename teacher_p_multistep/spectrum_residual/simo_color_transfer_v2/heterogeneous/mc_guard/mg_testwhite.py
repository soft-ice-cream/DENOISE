"""Gaussian controls only, no learned estimator."""
import numpy as np
from mg_white import permutation
from scipy.stats import binomtest
def validate_white():
    rng=np.random.default_rng(296008)
    summary=[]
    def check(u,full):
        zap=permutation(u)
        if full:
            z=permutation(u,True)
            assert z['p_lower']==z['p_upper'] and zap['p_lower']<=z['p_lower']<=zap['p_upper']
            assert zap['active']==z['active']==permutation(1.91*u)['active']
        return int(zap['active'])
    for c in [3,12]:
        for n,l in [(2048,4),(2048,16),(512,1),(1024,1),(2048,1)]:
            for rho in [0.,.9]:
                hits=0;total=320
                for i in range(total):
                    v=rng.standard_normal((l,c+1,n))
                    u=np.sqrt(rho)*v[:,-1:,:]+np.sqrt(1-rho)*v[:,:-1,:]
                    hits+=check(u,i<2)
                ci=binomtest(hits,total).proportion_ci(.95)
                summary.append(dict(sensors=c,n=n,l=l,rho=rho,trial=total,hits=hits,rate=hits/total,lo=ci.low,hi=ci.high))
    return summary
