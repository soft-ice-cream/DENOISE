import warnings
import numpy as np
from scipy.fft import fft,ifft,fftfreq,next_fast_len

def order(q):
    if not np.isfinite(q) or q<=0:raise ValueError("Q must be positive")
    return max(1,round(2*q*q-.5))

def bounds(f,gap,duration,cfg):
    lo=cfg.cf*f/(2*gap)
    hi=duration*np.pi*f/cfg.ct
    if hi<=lo:warnings.warn("insufficient duration or modal separation",RuntimeWarning)
    return lo,hi

def kernel(freqs,grid,q):
    x=np.asarray(freqs)[None,:]/np.asarray(grid)[:,None]
    h=np.zeros_like(x)
    good=x>0
    h[good]=2*np.exp(order(q)*np.minimum(0,np.log(x[good])+1-x[good]))
    return h

def cwt(a,fs,grid,q):
    a=np.asarray(a,float)
    if not 0<min(grid)<=max(grid)<fs/2:raise ValueError("grid outside Nyquist interval")
    n=next_fast_len(2*a.shape[-1])
    return ifft(fft(a,n=n,axis=-1)[...,None,:]*kernel(fftfreq(n,1/fs),grid,q),axis=-1)[...,:a.shape[-1]]

def ridge(w,grid):
    mag=np.abs(w)
    k=mag.argmax(axis=-2)
    def pick(x,j):return np.take_along_axis(x,j[...,None,:],axis=-2)[...,0,:]
    l=pick(mag,np.maximum(0,k-1))
    m=pick(mag,k)
    r=pick(mag,np.minimum(len(grid)-1,k+1))
    den=2*(l-2*m+r)
    delta=np.divide(l-r,den,out=np.zeros_like(m),where=(den<0)&(k>0)&(k<len(grid)-1))
    return grid[k]+(grid[1]-grid[0])*np.clip(delta,-.5,.5),pick(w,k)

def compress(w,cfg):
    if not cfg.svd_enabled:return w
    if cfg.svd_mode not in ('per_channel','joint'):raise ValueError("SVD mode")
    def lowrank(x):
        # Project onto complex left singular vectors via Hermitian eigendecomposition.
        if x.shape[0]>x.shape[1]:
            return lowrank(x.conj().T).conj().T
        v,u=np.linalg.eigh(x@x.conj().T)
        v=np.maximum(0,v[::-1])
        k=cfg.svd_rank
        if k is None:
            if not 0<cfg.svd_energy_ratio<=1:raise ValueError("energy fraction")
            k=min(len(v),1+np.searchsorted(v.cumsum(),v.sum()*cfg.svd_energy_ratio))
        if k<1:raise ValueError("positive rank")
        b=u[:,-k:]
        return b@(b.conj().T@x)
    if cfg.svd_mode=='joint':return lowrank(w.reshape(-1,w.shape[-1])).reshape(w.shape)
    return np.stack([lowrank(x) for x in w])
