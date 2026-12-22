"""The retained-triplet constraints in ema_1.md alone do not prescribe zero tail singular values."""
from .base import *
from scipy.sparse.linalg import LinearOperator,lsqr
from scipy.fft import rfft,irfft,next_fast_len
def operator(u,v):
    m,g=u.shape;n=v.shape[1];N=m+n-1;L=next_fast_len(N)
    U=rfft(u.T,n=L);V=rfft(v,n=L)
    Vrev=rfft(v[:,::-1],n=L);Urev=rfft(u.T[:,::-1],n=L)
    def mv(x):
        a=rfft(x.ravel(),n=L)
        return np.hstack([irfft(a*Vrev,n=L)[:,n-1:N],irfft(a*Urev,n=L)[:,m-1:N]]).ravel()
    def tmv(y):
        y=y.reshape(g,-1)
        return irfft((rfft(y[:,:m],n=L)*V+rfft(y[:,m:],n=L)*U).sum(0),n=L)[:N]
    return LinearOperator((g*(m+n),N),matvec=mv,rmatvec=tmv,dtype=float)
def system(y,rank=None,enforce_even=False):
    u,s,v=components(y,min(len(y)//2,41 if rank is None else max(41,rank)))
    k,nr=rank_gap(s,even=enforce_even);g=rank or k
    if not 1<=g<=len(s):raise ValueError('invalid rank')
    return operator(u[:,:g],v[:g]),(s[:g,None]*np.hstack([u[:,:g].T,v[:g]])).ravel(),g,nr
class Bao(PerChannel):
    def run(self,a,fs,rank=None,enforce_even=False,max_iter=30,tol=1.e-10,cold=False):
        b=a.copy();norm=max(np.linalg.norm(a),1.e-25);trace=[]
        if not a.any():return b,dict(rank=0,converged=True,iterations=0)
        for i in range(max_iter):
            op,f,g,nr=system(b,rank,enforce_even)
            if i==0:rank=g;score=nr
            scale=max(np.linalg.norm(f),1.e-25)
            before=np.linalg.norm(op@b-f)/scale
            if len(b)<=300:
                c=np.linalg.lstsq(op@np.eye(len(a)),f,rcond=None)[0];steps=0;reason=0
            else:
                q=lsqr(op,f,atol=1.e-13,btol=1.e-13,iter_lim=4*len(b),x0=None if cold else b)
                c,reason,steps=q[:3]
            dx=np.linalg.norm(c-b)/norm
            trace.append(dict(change=dx,initial_residual=before,residual=np.linalg.norm(op@c-f)/scale,steps=steps,reason=reason))
            b=c
            if dx<=tol:break
        return b,dict(rank=g,nrdi=score,iterations=i+1,converged=bool(dx<=tol),trace=trace,relative_change=np.linalg.norm(b-a)/norm)
denoise=Bao().denoise
