"""Frozen multi-sensor inference for a known or independently calibrated stationary spectrum.
All powers correspond to an orthonormal FFT of real, length-2048, equally sampled signals.
The API only accepts simultaneously acquired responses and noise properties.
"""
from adapter import models,smooth,wiener,wgroup,avg,fft,inv,N
from orientation import bases
import numpy as np

def cov_check(K):
    p,c,_=K.shape
    assert p==N//2+1 and c>=2 and K.shape==(p,c,c) and np.isfinite(K).all()
    scale=float(abs(K).max())
    if (not scale or np.max(abs(K-K.conj().transpose(0,2,1)))>scale*1e-10
        or np.max(abs(K[[0,-1]].imag))>scale*1e-10 or np.linalg.eigvalsh(K).min()<=0):
        raise ValueError('Need positive definite Hermitian noise CSD, real DC and Nyquist.')

def estimate(quiet):
    """quiet[windows, sensors, samples]. Requires an adequate independent noise calibration."""
    q=np.asarray(quiet,dtype=float)
    assert q.ndim==3 and q.shape[-1]==N
    Y=fft(q)
    m=np.einsum('acf,adf->fcd',Y,Y.conj())/len(q)
    m=smooth(m)
    K=.5*(m+m.conj().transpose(0,2,1))
    K[[0,-1]]=K[[0,-1]].real
    cov_check(K)
    return K

def zero_lag(K):
    return avg(np.moveaxis(K.real,0,-1))

def roots(K):
    vals,U=np.linalg.eigh(K)
    if vals.min()<=0:raise ValueError('singular noise matrix')
    H=np.swapaxes(U.conj(),-1,-2)
    return tuple((U*vals[...,None,:]**p)@H for p in (-.5,.5))

def apply(A,y):
    return np.einsum('fcd,df->cf',A,y)

def joint(y,K):
    B,L=roots(K);w=apply(B,fft(y))
    q=wgroup(w,w,debit=1.)
    return inv(apply(L,q))

def views(K):
    """Exact per-view power after a static transform. Keep full K for the Wjoint baseline."""
    a,b=roots(zero_lag(K))
    I=np.eye(len(a));assert abs(a@b-I).max()<1e-9
    C=[]
    for r in bases(len(a)):
        T=r@a;L=b@r.T
        d=np.einsum('ic,fcd,id->if',T,K.real,T)
        assert np.max(abs(avg(d)-1))<1e-9 and d.min()>0
        if np.max(abs(d-1))<1.e-12:d=np.ones_like(d)
        C.append((T,L,d))
    return C

def unit(C,level=None):
    if level is None:
        u=float(np.sqrt(np.trace(C)/len(C)))
        return u if .003<=u<=1 else .1
    if not .003<=level<=1:raise ValueError('internal noise level out of range')
    return float(level)

def batched(net,heads,z,s,power):
    """Apply fixed heads in bounded batches."""
    out=[]
    for a in range(0,len(z),96):
        c=slice(a,a+96)
        p=net.predict(z[c],s[c])
        q=heads(z[c],p,s[c],power[c]).astype('f4')
        out.append((p.astype(float),q.astype(float)))
    return tuple(np.vstack(a) for a in zip(*out))

def adapt(net,heads,jobs,level=None,controls=False):
    """Jobs contain (waveform, physical CSD). All operations within the same impact."""
    n=0;las=[];x=[];s=[];Kall=[];pooled=[]
    for y,K in jobs:
        cov_check(K);c=len(y)
        assert y.shape==(c,N) and K.shape[1]==c and np.isfinite(y).all()
        C=zero_lag(K);t=unit(C,level)
        pooled_psd=np.trace(K.real,axis1=1,axis2=2)/np.trace(C)
        if abs(pooled_psd-1).max()<1.e-12:pooled_psd=np.ones_like(pooled_psd)
        trial=[]
        for T,L,power in views(K):
            trial.append((n,L))
            z=t*(T@y);n+=c
            x.append(z);s.extend([t]*c);Kall.append(power)
            if controls:pooled.append(np.broadcast_to(pooled_psd,power.shape))
        las.append((t,trial))
    z=np.vstack(x);s=np.asarray(s)
    power=np.vstack(Kall)
    def run(t):
        p,q=batched(net,heads,t,s,power)
        if not controls:return p,q,q
        shaped=np.vstack(pooled)
        j=[]
        for i in range(0,len(t),96):
            c=slice(i,i+96)
            j.append(heads(t[c],p[c],s[c],shaped[c]).astype('f4').astype(float))
        return p,q,np.vstack(j)
    pos=run(z);neg=run(-z)
    odd=[.5*(a-b) for a,b in zip(pos,neg)]
    vals=[]
    for t,trial in las:
        c=len(trial[0][1])
        def back(v):return np.mean([L@v[j:j+c] for j,L in trial],axis=0)/t
        u=dict(MU=back(odd[0]),M=back(odd[1]))
        if controls:u['Pooled']=back(odd[2])
        vals.append(u)
    return vals,2*n

def marginal_means(y,K):
    return np.diagonal(K.real,axis1=1,axis2=2).T

def diagonal(K):
    return K*np.eye(K.shape[1])[None]

def estimate_all(net,heads,jobs,level=None):
    """Include a single coordinate estimator, analytic controls and same-cost ablations."""
    v,bill=adapt(net,heads,jobs,level,controls=True)
    z=[];s=[];d=[];basis=[];extra=[];changes=[]
    for i,(y,K) in enumerate(jobs):
        diag=diagonal(K)
        if abs(diag-K).max()>0:extra.append((y,diag));changes.append(i)
        else:v[i]['Gdiag']=v[i]['M']
        c=len(y)
        sd=np.sqrt(np.diag(zero_lag(K)))
        u=unit(zero_lag(K),level)
        basis.append(sd/u);s.extend([u]*c)
        z.append(u*y/sd[:,None])
        di=marginal_means(y,K)/sd[:,None]**2
        if abs(di-1).max()<1.e-12:di=np.ones_like(di)
        d.append(di)
        v[i]['raw']=y
        v[i]['Wiener']=wiener(y,sd,di)
        v[i]['Wjoint']=joint(y,K)
    if extra:
        res,n=adapt(net,heads,extra,level)
        bill+=n
        for i,r in zip(changes,res):v[i]['Gdiag']=r['M']
    p,q=batched(net,heads,np.vstack(z),np.asarray(s),np.vstack(d))
    j=0
    for a,u in zip(v,basis):
        a['U']=u[:,None]*p[j:j+len(u)];a['BS']=u[:,None]*q[j:j+len(u)]
        j+=len(u)
    return v,bill+j

def predict(net,heads,response,noise_csd=None,quiet=None,level=None):
    """Single impact, no calibration on the test response. Inputs float [C,2048] in one physical unit.
    Supply exactly one of CSD [1025,C,C] in power units, or quiet [segments,C,2048].
    """
    if (noise_csd is None)==(quiet is None):raise ValueError('Supply CSD or synchronized quiet readings')
    K=estimate(quiet) if quiet is not None else np.asarray(noise_csd)
    values,_=adapt(net,heads,[(np.asarray(response,float),K)],level)
    return values[0]['M']
