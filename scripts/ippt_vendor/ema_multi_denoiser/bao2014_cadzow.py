import numpy as np
from scipy.linalg import hankel
from scipy.sparse.linalg import LinearOperator,svds
from scipy.fft import rfft,irfft,next_fast_len
from .base import PerChannel

def H(x):
    m=len(x)//2+1
    return hankel(x[:m],x[m-1:])
def inverse(A):
    m,n=A.shape
    return np.bincount(np.add.outer(np.arange(m),np.arange(n)).ravel(),A.ravel())/counts(m,n)
def counts(m,n):
    a=np.arange(1,m+n)
    return np.minimum(np.minimum(a,m+n-a),min(m,n))
def components(x,k):
    m=len(x)//2+1;n=len(x)-m+1
    if min(m,n)<=max(k+2,90):
        u,s,v=np.linalg.svd(H(x),full_matrices=False)
        return u[:,:k],s[:k],v[:k]
    size=next_fast_len(len(x))
    X=rfft(x,n=size)
    def mul(z):
        y=irfft(X*rfft(z.ravel()[::-1],n=size),n=size)
        return y[z.size-1:len(x)]
    op=LinearOperator((m,n),matvec=mul,rmatvec=mul,dtype=float)
    u,s,v=svds(op,k=k,tol=1.e-11,rng=np.random.default_rng(1401))
    return u[:,::-1],s[::-1],v[::-1]

def prony(x,r,fs):
    A=np.lib.stride_tricks.sliding_window_view(x,r+1)
    a=np.linalg.lstsq(A[:,:r],-A[:,r],rcond=None)[0]
    z=np.roots(np.r_[1.,a[::-1]])
    w=fs*np.log(z[z.imag>0].astype(complex))
    return sorted((abs(p)/(2*np.pi),-p.real/abs(p)) for p in w)
class Cadzow(PerChannel):
    def run(self,a,fs,rank=None,enforce_even=False,max_iter=50,tol=1e-5,rmax=40):
        m=len(a)//2+1;n=len(a)-m+1
        if not a.any():return a.copy(),dict(rank=0,iterations=0,converged=True)
        u,s,v=components(a,min(rmax+1,n,m))
        moi=-np.diff(s)/(s[1:]+s[0]*1.e-15)
        r=int(np.argmax(moi)+1) if rank is None else rank
        if enforce_even and r%2:r=r+1 if r+1<=min(n,m) else r-1
        if not 1<=r<=min(n,m):raise ValueError('rank')
        weight=counts(m,n)
        size=next_fast_len(len(a));history=[]
        for i in range(max_iter):
            if i or r>len(s):u,s,v=components(a,r)
            diag=irfft((rfft(u[:,:r].T,n=size)*rfft(v[:r],n=size)*s[:r,None]).sum(0),n=size)
            b=diag[:len(a)]/weight
            change=np.sqrt(np.dot(weight,(b-a)**2)/max(np.dot(weight,a*a),1e-30))
            a=b;history.append(change)
            if change<tol:break
        return a,dict(rank=r,moi=moi,iterations=i+1,relative=history,converged=bool(change<tol))
denoise=Cadzow().denoise
