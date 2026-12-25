"""Conjugate-pair common pole regression. H[method,excitation,response,frequency]."""
import numpy as np
from ippt_plscf import mac
freq=np.arange(160.,1201.,4.)
def roots(modes):
    f=np.array([x['f'] for x in modes],float)
    z=np.array([x['z'] for x in modes],float)
    assert ((z>=0)&(z<1)&(f>0)).all()
    return 2*np.pi*f*(1j-z/np.sqrt(1-z*z))
def basis(p):
    s=2j*np.pi*freq[:,None]
    a=1/(s-p);b=1/(s-p.conj())
    return np.c_[a+b,1j*(a-b),np.ones(len(freq)),(s/abs(s).max())**2]
def fit(h,ls,F=None):
    n,d,c,k=h.shape
    assert (d,c,k)==(4,3,len(freq))
    m=len(ls);X=basis(roots(ls))
    Y=h.transpose(3,0,2,1).reshape(k,-1,d)
    diagnostics=[]
    def solve(B,T):
        mat=np.r_[B.real,B.imag]
        scale=np.linalg.norm(mat,axis=0)
        assert np.min(scale)>0
        q,_,rank,s=np.linalg.lstsq(mat/scale,np.r_[T.real,T.imag],rcond=1e-10)
        diagnostics.append((float(s[0]/max(s[-1],1e-300)),int(rank),float(s[-1])))
        return q/scale[:,None]
    if F is None:
        co=solve(X,Y.reshape(k,-1)).reshape(2*m+2,-1,d)
    else:
        assert F.shape==(d,k)
        co=np.stack([solve(X*u[:,None],Y[:,:,j]*u[:,None]) for j,u in enumerate(F)],-1)
    r=(co[:m]+1j*co[m:2*m]).reshape(m,n,c,d).swapaxes(0,1)
    pred=(X@co.reshape(2*m+2,-1)).reshape(k,n,c,d).transpose(1,3,2,0)
    assert np.isfinite(pred).all() and np.isfinite(r).all()
    cond,rank,smin=zip(*diagnostics)
    return r,pred,dict(ncol=X.shape[1],rank=min(rank),cond=max(cond),smin=min(smin),
               deficient=int(min(rank)<X.shape[1]),ill=int(max(cond)>1e8))
def factors(r):
    u,s,v=np.linalg.svd(r,full_matrices=False)
    return u,s,v
def compare(est,ref):
    """Phase referenced to largest entry of reference. Relative amplitude uses s1."""
    u,w,v=est; ur,wr,vr=ref
    le=u[:,0];lr=ur[:,0]
    ok=bool(w[0]>0 and wr[0]>0)
    a=mac(le,lr) if ok else None
    piv=int(np.argmax(abs(lr)))
    rel=(le*le[piv].conjugate())*(lr*lr[piv].conjugate()).conjugate()
    valid=(abs(le)>1e-10)&(abs(lr)>1e-10)&ok
    valid &= valid[piv]
    phi=[float(ph) if active else None for ph,active in zip(np.angle(rel,deg=True),valid)]
    e=[abs(z) for i,z in enumerate(phi) if z is not None and i!=piv]
    ratio=float(w[1]/w[0]) if w[0]>0 else None
    return dict(rmac=a,s1=w[0],ref_s1=wr[0],r21=ratio,r21_ref=wr[1]/wr[0] if wr[0]>0 else None,
       fraction=w[0]**2/(w@w) if w[0]>0 else None,amp=w[0]/wr[0]-1 if wr[0]>0 else None,
       ramprms=np.linalg.norm(w)/np.linalg.norm(wr)-1 if wr[0]>0 else None,
       pivot=piv,phase0=phi[0],phase1=phi[1],phase2=phi[2],phase_mae=float(np.mean(e)) if e else None,
       nphase=len(e),tie=int(ratio>=.95) if ratio is not None else None,
       mac2=float(np.linalg.norm(ur[:,:2].conj().T@u[:,:2])**2/2) if ok and wr[1]>1e-10*wr[0] and w[1]>1e-10*w[0] else None)
