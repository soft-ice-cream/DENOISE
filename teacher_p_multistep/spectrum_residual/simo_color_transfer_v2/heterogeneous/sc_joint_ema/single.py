"""Each row of y and S is a separate, stateless observation."""
import numpy as np
import torch
from numpy.linalg import norm
from adapter import fft,inv,wiener,wgroup
from mg_gate import local,trust
from qe_core import odd_teacher,mm,estimate,draw_quiet,quiet_key

def scalar(q):
    return np.stack([estimate(q[:,c:c+1],(len(q),))['L'+str(len(q))][:,0,0].real for c in range(q.shape[1])])

def quiet(pn,uid,b,J,log):
    result=[]
    for (_,K),t in zip(J,log,strict=True):
        z=draw_quiet(K,quiet_key(pn,uid,t['drive'],t['hit'],b),16)
        result.append(dict(K=K.real.diagonal(axis1=1,axis2=2).T,L4=scalar(z[:4]),L16=scalar(z)))
    return {k:np.stack([v[k] for v in result]) for k in result[0]}

def protect(y,S,x):
    beta=np.stack([trust(local(v[None],s[:,None,None])) for v,s in zip(y,S,strict=True)])
    return y+inv(fft(x-y)*beta)

@torch.inference_mode()
def single(net,heads,y,S):
    assert y.shape[-1]==2048 and S.shape==(*y.shape[:-1],1025)
    assert np.isfinite(y).all() and np.isfinite(S).all()
    Y=y.reshape(-1,2048);K=S.reshape(-1,1025)
    on=np.any(K!=0,axis=1)
    keys=['Ws','WhiteFirst','C']+[a+i for a in ['SA','Head','ST'] for i in '01']
    result={k:Y.copy() for k in keys}
    if not on.any():return {k:v.reshape(y.shape) for k,v in result.items()},0
    u=Y[on];k=K[on]
    assert k.min()>0
    s=np.sqrt((2*k.sum(1)-k[:,0]-k[:,-1])/2048)
    d=k/s[:,None]**2
    flat=np.max(abs(d-1),axis=1)<1e-12
    d[flat]=1.
    z=.03*u/s[:,None]
    result['Ws'][on]=wiener(u,s,d)
    a=fft(u)/np.sqrt(k)
    result['WhiteFirst'][on]=inv(wgroup(a,a,debit=1.,method='diag')*np.sqrt(k))
    def evaluate(v):
        c=odd_teacher(net,v)
        args=[torch.from_numpy(x) for x in mm.input_args(v,c,d)]
        out={'C':c}
        for i in '01':
            for label,h in [('SA','A'),('Head','Tune')]:
                out[label+i]=mm.launch(heads[h+i],args).numpy()
                assert np.array_equal(out[label+i][flat],c[flat])
        return out
    plus=evaluate(z);minus=evaluate(-z)
    for key in plus:result[key][on]=.5*(plus[key].astype(float)-minus[key])*s[:,None]/.03
    for i in '01':result['ST'+i][on]=protect(u,k,result['Head'+i][on])
    assert all(np.isfinite(v).all() for v in result.values())
    return {k:v.reshape(y.shape) for k,v in result.items()},2*len(z)

def test(net,heads):
    g=np.random.default_rng(299031)
    q=g.normal(size=(4,3,2048));s=scalar(q)
    q[:,1:]*=99
    assert np.array_equal(s[0],scalar(q)[0])
    y=g.normal(size=(3,2048))*2
    s[-1]=1.
    base,n=single(net,heads,y,s)
    zero,m=single(net,heads,y,s*0)
    assert m==0 and all(np.array_equal(v,y) for v in zero.values())
    for ids,scale in [([0],1.),([2,0,1],1.),([0,1],-2.)]:
        other,count=single(net,heads,y[ids]*scale,s[ids]*scale**2)
        n+=count
        for k,v in base.items():
            assert norm(other[k]/scale-v[ids])<=2e-5*max(norm(v[ids]),1e-10),k
    return n
