"""Paired innovation and independent quiet windows per channel and actual impact."""
from collections import Counter
import numpy as np
from fixture import train
from single import scalar

SEED=20261230


def colors(rng,spec):
    W,D,L=train.shapes()
    if spec=='W':return np.tile(W,(6,1)),['W']*6
    if spec=='Mx':
        # fixture.expose's three-channel exchangeable D/L mixture, twice.
        tags=[]
        for _ in range(2):
            mix='DLD' if rng.integers(2) else 'LDL'
            tags.extend(mix[i] for i in rng.permutation(3))
        return np.array([D if k=='D' else L for k in tags]),tags
    assert spec=='HetColor'
    bins=np.arange(1025)
    out=[];tags=[]
    for _ in range(6):
        k=rng.choice(['white','red','blue','one','two'])
        tags.append(str(k))
        if k=='white':d=W
        elif k in ('red','blue'):
            d=np.geomspace(1.,.01 if k=='red' else 100.,len(W))
        else:
            d=W.copy()
            for j in range(1 if k=='one' else 2):
                center=rng.uniform(17,409)
                width=rng.uniform(2,12)
                d+=99*np.exp(-.5*((bins-center)/width)**2)
        out.append(d/((2*d.sum()-d[0]-d[-1])/2048))
    return np.stack(out),tags


def expose(raw,i,offset,sp,db):
    obs=raw.copy()
    spectra=[];counts=Counter();error=0.
    for m in range(8):
        key=[SEED,i,m+offset+1]
        d,tags=colors(np.random.default_rng(key+[1]),sp)
        counts.update(tags)
        e=np.random.default_rng(key+[2]).normal(size=(5,6,2048))
        shaped=np.fft.irfft(np.fft.rfft(e,norm='ortho')*np.sqrt(d),norm='ortho')
        y=raw[m,:6,:2048]
        scale=np.linalg.norm(y,axis=1,keepdims=True)*10**(-db/20)/np.linalg.norm(shaped[0],axis=1,keepdims=True)
        noise=scale*shaped[0]
        obs[m,:6,:2048]+=noise
        actual=20*np.log10(np.linalg.norm(y,axis=1)/np.linalg.norm(obs[m,:6,:2048]-y,axis=1))
        error=max(error,np.max(abs(actual-db)))
        spectra.append(scalar(scale*shaped[1:]))
    assert error<1e-10 and np.array_equal(obs[:,6],raw[:,6])
    return obs,np.stack(spectra),dict(test=i,offset=offset,spectrum=sp,db=db,counts=counts,max_db_error=error)
