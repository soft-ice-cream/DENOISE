"""EMA single-record controls. All transforms orthonormal."""
import numpy as np
import pywt
from scipy.special import i0e,i1e
from functools import lru_cache
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import svd
N=2048
METHODS=('He-STSA-adapt','DWT-db14','Hankel-SVD')
def fft(x,n=None):return np.fft.rfft(x,n=n,norm='ortho')
def inv(y):return np.fft.irfft(y,norm='ortho')
def dwt(y,bypass=False):
    a,*ds=pywt.wavedec(y,'db14',mode='symmetric',level=4)
    t=0 if bypass else np.median(abs(ds[-1]))/.6745*np.sqrt(2*np.log(N))
    z=[np.sign(v)*np.maximum(abs(v)-t,0) for v in ds]
    return pywt.waverec([a,*z],'db14',mode='symmetric')[:N],[t,*[np.mean(v!=0) for v in z]]
def retained(a):return np.count_nonzero(a>=.05*a[0])
def hankel(y,full=False):
    if not np.any(y):return y.copy(),[0,0.]
    mat=sliding_window_view(y,300).T
    u,s,v=svd(mat,full_matrices=False)
    k=len(s) if full else retained(s)
    a=(u[:,:k]*s[:k])@v[:k]
    z=np.zeros(N)
    for i,b in enumerate(a):z[i:i+len(b)]+=b
    ratios=s/s[0]
    return z/np.minimum(np.minimum(np.arange(1,N+1),np.arange(N,0,-1)),300),[k,ratios[np.argmin(abs(ratios-.05))]]
@lru_cache(None)
def grid(L):
    h=L//2
    i=np.arange((N+h-1)//h+1)[:,None]*h-h+np.arange(L)
    mask=(i>=0)&(i<N)
    w=np.sin(np.pi*np.arange(L)/L)
    m=mask*w
    return i,mask,w,m
def analysis(y,L):
    i,_,_,m=grid(L)
    return fft(y[...,i.clip(0,N-1)]*m)
def synth(z,L):
    x=inv(z)
    i,mask,w,m=grid(L)
    out=np.zeros((*x.shape[:-2],N))
    den=np.zeros(N)
    for j,t in enumerate(i):
        good=mask[j]
        lo,hi=t[good][0],t[good][-1]+1
        sl=slice(lo-t[0],hi-t[0])
        out[...,lo:hi]+=x[...,j,sl]*w[sl]
        den[lo:hi]+=w[sl]**2
    return out/den
def two(s):return np.r_[s,s[-2:0:-1]]
@lru_cache(None)
def kernels(L):
    return fft(two_batch(abs(fft(grid(L)[3][[0,1,-1]],N))**2/L))
def two_batch(s):return np.concatenate([s,s[..., -2:0:-1]],-1)
@lru_cache(None)
def slow_matrix(L):
    m=grid(L)[3]
    # Each distinct edge mask has its own projection.
    masks,idx=np.unique(m,axis=0,return_inverse=True)
    mats=[]
    for v in masks:
        a=np.exp(-2j*np.pi*np.arange(L//2+1)[:,None]*np.arange(L)/L)
        mats.append(abs(np.fft.ifft(a*v,n=N,norm='ortho'))**2/L)
    return np.stack(mats),idx
def projection(s,L,slow=False):
    if slow or L!=512:
        mat,idx=slow_matrix(L)
        return (mat@two(s))[idx]
    d=inv(fft(two(s))*kernels(L))*np.sqrt(N)
    return d[[0]+[1]*7+[2],:N//2+1:4].clip(0)
def first(y,d,eps,L):
    Y=analysis(y,L)
    r=(abs(Y)**2/np.maximum(d,eps)-1).clip(0)
    return synth(Y*np.where(d<=eps,1,r/(1+r)),L)
def probes(s,count=64,seed=298022):
    a,b=np.random.default_rng(seed).standard_normal((count,N//2+1,2)).transpose(2,0,1)
    v=(a+1j*b)*np.sqrt(s/2)
    v[:,[0,-1]]=a[:,[0,-1]]*np.sqrt(s[[0,-1]])
    return inv(v)
def moments(x,d,e,L):
    return abs(analysis(first(x,d,e,L),L))**2
@lru_cache(128)
def noise(buf,L,fs):
    s=np.frombuffer(buf,dtype='<f8')
    d=projection(s,L)
    eps=1.e-12*s.max()
    p=moments(probes(s),d,eps,L)
    return d,sum(p)/64,eps
def amp(xi,rho,d):
    a=xi/(1+xi)
    v=a*rho
    return np.sqrt(np.pi*a*d)/2*((1+v)*i0e(v/2)+v*i1e(v/2))
def second(z,d,eps,trace=None):
    safe=d.clip(eps)
    rho=abs(z)**2/safe
    u=(rho-1).clip(0)
    out=[]
    for i,a in enumerate(z):
        def T(xi):
            q=amp(xi,rho[i],safe[i])
            return np.where(d[i]<=eps,a,q*np.divide(a,abs(a),out=np.zeros_like(a),where=a!=0))
        xi=u[i] if not i else .98*abs(prev)**2/safe[i]+.02*u[i]
        prev=T(xi)
        nxt=.98*abs(prev)**2/safe[i]+.02*u[min(i+1,len(z)-1)]
        if trace is not None:trace.append([xi,prev.real,nxt])
        out.append(T(nxt))
    return np.stack(out)
def he(y,s,fs=100):
    L={100:512,8192:512,1024:62}[fs]
    if not s.max() or not np.any(y):return y.copy(),y.copy()
    d,g,e=noise(np.ascontiguousarray(s,dtype='<f8').tobytes(),L,fs)
    x=first(y,d,e,L)
    return synth(second(analysis(x,L),g,e),L),x
def apply(m,y,s,fs=100):
    if y.shape!=(N,) or s.shape!=(1025,) or not np.isfinite(y).all() or not np.isfinite(s).all() or s.min()<0:
        raise ValueError('invalid single record')
    y=np.asarray(y,dtype='float64')
    if m==METHODS[0]:
        z,_=he(y,s,fs)
        info=[]
    elif m==METHODS[1]:z,info=dwt(y)
    elif m==METHODS[2]:z,info=hankel(y)
    else:raise ValueError(m)
    if not np.isfinite(z).all():raise ArithmeticError(m)
    return z,[*info,float(z@z/max(y@y,1e-300))]
