"""Krylov solve and preconditioned conditional sampler. Inputs are rows."""
import numpy as np
def filt(x,b):
    return np.fft.irfft(np.fft.rfft(x)*b,n=x.shape[-1])
def norms(x):return np.linalg.norm(x,axis=-1)
def rat(a,b):return norms(a)/np.maximum(norms(b),1e-30)
def krylov(rhs,op,steps):
    # One Arnoldi basis for each right-hand side. Twice-modified Gram-Schmidt.
    n=len(rhs); beta=norms(rhs); V=[rhs/np.maximum(beta[:,None],1e-30)]
    H=np.zeros((n,steps+1,steps))
    for j in range(steps):
        v=op(V[j]).copy()
        for _ in range(2):
            for i in range(j+1):
                proj=np.sum(V[i]*v,axis=1)
                H[:,i,j]+=proj
                v-=proj[:,None]*V[i]
        H[:,j+1,j]=norms(v)
        V.append(v/np.maximum(H[:,j+1,j,None],1e-14))
    V=np.stack(V,axis=1)
    e=np.eye(steps+1)[0]
    c=np.stack([np.linalg.lstsq(h,e*t,rcond=None)[0] for h,t in zip(H,beta)])
    sol=np.einsum('bn,bnd->bd',c,V[:,:steps])
    return sol,rat(op(sol)-rhs,rhs)

def chain(y,t,hfun,rootfun,D,centres,seed,steps=48,dt=.5,track=None):
    # hfun applies H=I-t K^-1. Conditional z given fixed x ~ N(y+H(x-y),t H).
    chains,b,d=centres.shape
    rng=np.random.default_rng(seed)
    a=np.exp(-dt); noise=lambda:rootfun(rng.standard_normal(centres.shape))
    z=y+hfun(centres-y)+np.sqrt(t)*noise()
    av=np.zeros((2,)+z.shape);zs=np.zeros_like(z); vals=[]; diags=[]
    for j in range(steps):
        pred=D(z.reshape(-1,d)).reshape(z.shape).astype(float)
        if j>=steps//2:
            av[int(j>=3*steps//4)]+=pred/(steps//4)
            zs+=z/(steps//2)
        if track is not None:vals.append(track(pred))
        if (j+1)%(steps//8)==0:
            diags.append([j+1,float(np.sqrt(np.mean((z-y)**2))),float(np.sqrt(np.mean((pred-y)**2)))])
        if j+1<steps:z=a*z+(1-a)*(y+hfun(pred-y))+np.sqrt(t*(1-a*a))*noise()
    return av,zs,np.array(vals),np.array(diags)
