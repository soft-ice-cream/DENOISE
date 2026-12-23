"""Frozen-P1 adapters. Rows are normalized sensor traces. No physical labels."""
from pathlib import Path
import json, hashlib
import numpy as np
from scipy.ndimage import uniform_filter1d

def filt(x,d):
    return np.fft.irfft(np.fft.rfft(x,axis=-1)*d,n=x.shape[-1],axis=-1)

def avg(d):
    return (2*d.sum(-1)-d[...,0]-d[...,-1])/(2*(d.shape[-1]-1))

def wiener(y,s,d):
    # Estimate the stationary signal spectrum from one trace, no clean statistics.
    z=np.fft.rfft(y,norm='ortho')
    k=s[:,None]**2*d
    c=np.maximum(0,uniform_filter1d(np.abs(z)**2-k,9,axis=-1,mode='reflect'))
    return np.fft.irfft(z*c/(c+k),n=y.shape[-1],norm='ortho')

def whiten(y,s,d,D):
    return filt(D(filt(y,1/np.sqrt(d)),s),np.sqrt(d))

def ce(y,s,d,D,save=(2,4,8),p1=None):
    """DR with t=s^2. a=t/(t+K), b=K/(t+K). At white, z remains y."""
    ans={};trace=[]
    z=y.copy()
    for step in range(1,max(save)+1):
        x=(p1 if p1 is not None and step==1 else D(z,s)).astype(float)
        assert np.isfinite(x).all()
        if step in save: ans['CE'+str(step)]=x
        # prox(2x-z)-x computed without subtracting large terms.
        r=filt(y-x,1/(1+d))+filt(x-z,d/(1+d))
        trace.append(np.mean(r*r,-1)/(s*s))
        z=z+r
    return ans,np.stack(trace,1)

def p4c(y,s,d,D,active,p1,key):
    from infer import trajectory,DRAWS
    assert DRAWS==4
    shape=np.broadcast_to(d,(len(y),1+y.shape[-1]//2))
    ok=active&(s>.015)
    good=ok&(s*np.sqrt(shape.max(1))<=1.)
    names=np.where(~active,'pass',np.where(~ok,'P1',np.where(good,'C','P4')))
    results=[]
    for draw in range(DRAWS):
        eps=np.random.default_rng([*key,draw]).standard_normal((4,*y.shape),dtype=np.float32).astype(float)
        v=p1.astype(float).copy()
        for mask,kind in ((good,'C'),(ok&~good,'P4')):
            if mask.any():
                v[mask]=trajectory(y[mask],s[mask,None],shape[mask],eps[:,mask],kind,lambda a,b:D(a,b[:,0]))
        results.append(v)
    return np.mean(results,axis=0),names

def bs_load():
    import torch, train as tr
    from frozen_audit_v1 import experiment as ex
    folder=Path(tr.__file__).resolve().parent/'train_v2'/'artifacts'/'fit'
    info=json.loads((folder/'OK.json').read_text())
    f=folder/'weights_0512.pt';sha=hashlib.sha256(f.read_bytes()).hexdigest()
    assert sha==info['checkpoints'][-1]['sha256']
    ck=torch.load(f,weights_only=True,map_location='cpu')
    assert ck['step']==512 and ck['seen']==6144 and info['gate']==ex.gamma
    assert info['teacher']==ck['teacher']=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
    models=[]
    for i in range(3):
        tag='BS'+str(i)
        m=tr.Head().eval()
        m.load_state_dict(ck['heads'][tag])
        assert tr.weight_hash(m)==info['checkpoints'][-1]['hashes'][tag]
        models.append(m)
    @torch.inference_mode()
    def fn(y,p,s,d):
        dt=np.broadcast_to(d,(len(y),y.shape[1]//2+1)).copy()
        args=[torch.tensor(q,dtype=torch.float32) for q in (y,p,s,dt,ex.gate(dt))]
        return np.mean([h(*args).numpy().astype(float) for h in models],axis=0)
    return fn,sha
