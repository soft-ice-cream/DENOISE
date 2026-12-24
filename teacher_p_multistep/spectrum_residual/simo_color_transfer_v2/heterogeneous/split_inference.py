"""Single-event split-risk mixing of a frozen neural and an empirical Wiener estimate.
Takes no response reference, labels, known modes, or true clean. Requires known CSD.
"""
import numpy as np
from marginal_noise import adapt,roots,apply,fft,inv,joint,N,cov_check
from adapter import sha_bytes
ALPHA=.25
ARMS=['raw','MU','M','Wjoint','Mix','AutoU','Auto']
def noise(K,rng):
    _,L=roots(K)
    e=rng.standard_normal((K.shape[-1],N))
    z=inv(apply(L,fft(e)))
    return z,sha_bytes(e)
def specs(x,bins,F):
    if len(F)!=len(bins) or not np.all(np.isfinite(F)) or min(abs(F))<=0:
        raise ValueError('Need measured force on every supported frequency')
    return fft(x)[:,bins]/F
def dot(x,y):return float(np.vdot(x,y).real)
def fraction(n,d):
    assert np.isfinite(n) and np.isfinite(d) and d>=0
    return float(np.clip(n/d,0.,1.)) if d>0 else 0.
def solve_split(rows):
    p=sum(row[0] for row in rows)
    q=sum(row[1] for row in rows)
    t=fraction(p,q)
    # Actual surrogate, including the constant. Cross-check the real-inner-product coefficient.
    d0=sum(dot(r,r) for _,_,u,r in rows)
    err=0.
    for b in [0.,t,.5,1.]:
        exact=sum(dot(b*u-r,b*u-r) for _,_,u,r in rows)
        pred=d0+b*b*q-2*b*p
        err=max(err,abs(exact-pred)/max(1e-200,d0,exact))
        assert pred+1.e-11*max(exact,d0)>=d0+t*t*q-2*t*p
    assert err<1.e-10
    return t,dict(coef=t,numer=p,denom=q,plus_num=rows[0][0],minus_num=rows[1][0],plus_den=rows[0][1],
                  minus_den=rows[1][1],loss_constant=d0,check=err)
def compute(net,heads,jobs,keys,band,level=None):
    assert len(jobs)==len(keys)==len(band)
    plus=[];minus=[];zs=[];diags=[]
    for (y,K),k in zip(jobs,keys,strict=True):
        cov_check(K)
        z,ehash=noise(K,np.random.default_rng(k))
        zs.append(z);Hi=K*(1.+ALPHA**2)
        plus.append((y+ALPHA*z,Hi));minus.append((y-ALPHA*z,Hi))
        diags.append(dict(aux_seed=k[0],aux_white=ehash,aux=sha_bytes(z),aux_cov=sha_bytes(Hi)))
    outputs=[];bill=0
    for inputs in (jobs,plus,minus):
        a,n=adapt(net,heads,inputs,level=level)
        bill+=n
        for (y,K),r in zip(inputs,a,strict=True):r['Wjoint']=joint(y,K)
        outputs.append(a)
    ret=[]
    for j,((y,K),(bins,F)) in enumerate(zip(jobs,band,strict=True)):
        v=outputs[0][j].copy();v['raw']=y
        v['Mix']=(v['M']+v['Wjoint'])*.5
        for name,dest in [('M','Auto'),('MU','AutoU')]:
            vals=[]
            for k,s in [(1,1),(2,-1)]:
                target=y-s*zs[j]/ALPHA
                alt=outputs[k][j]
                left=specs(alt['Wjoint']-alt[name],bins,F)
                right=specs(target-alt[name],bins,F)
                vals.append((dot(left,right),dot(left,left),left,right))
            t,row=solve_split(vals)
            v[dest]=v[name]+t*(v['Wjoint']-v[name])
            diags[j].update({dest+'_'+k:z for k,z in row.items()})
        ordered={m:v[m] for m in ARMS}
        assert all(t.shape==y.shape and np.isfinite(t).all() for t in ordered.values())
        ret.append(ordered)
    return ret,diags,bill

def gaussian_control():
    # Multichannel time-domain Kronecker covariance, n=16, exact second moments and an independent trace check.
    d=np.arange(8)
    K=np.kron(np.array([[1.,.35],[.35,.75]]),.69**abs(d[:,None]-d[None,:]))
    L=np.linalg.cholesky(K)
    a=ALPHA;I=np.eye(16)
    T=np.zeros((8,16),complex)
    for ch in (0,1):T[ch*4:ch*4+4,ch*8:ch*8+8]=np.fft.fft(np.eye(8),norm='ortho')[1:5]/np.array([1.,.83,1.5,1.8])[:,None]
    x=np.linspace(-1.,2.,16)
    rng=np.random.default_rng(274900)
    P,Q=rng.normal(size=(2,16,16))*.13
    worst=[];cross=[]
    for s in (-1.,1.):
        U=np.column_stack([L,s*a*L])
        V=np.column_stack([L,-s*L/a])
        cross.extend([np.linalg.norm(U@V.T),np.linalg.norm(U@U.T-(1+a*a)*K),np.linalg.norm(V@V.T-(1+a**-2)*K)])
        for m in [0,.25,.87,1.]:
            R=P+m*(Q-P)
            risk=np.linalg.norm(T@(R-I)@x)**2+(1+a*a)*np.trace(T@R@K@R.T@T.conj().T).real
            bx=np.linalg.norm(T@(R-I)@x)**2+np.linalg.norm(T@(R@U-V))**2
            ref=risk+(1+a**-2)*np.trace(T@K@T.conj().T).real
            worst.append(abs(ref-bx))
    assert max(worst)<1.e-10 and max(cross)<1.e-10
    return dict(max_covariance_error=max(cross),risk_identity_error=max(worst))
