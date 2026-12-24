"""Matched nonseparable multi-sensor spectral exposures. No labels passed to denoisers."""
from marginal_noise import *
from adapter import train,mech,sha_bytes
import reader as rd
def unexpected(st,index,sensor):
    W,D,L=train.shapes()
    rng=np.random.default_rng([274312,st,index,sensor])
    w=rng.uniform()
    f=np.fft.rfftfreq(N,1/512)
    freq1,freq2=rng.uniform(12,218,2)
    width1,width2=rng.uniform(1.5,6.5,2)
    b=rng.uniform(-1.,1.)
    slope=b*np.log(np.maximum(f,10)/80)
    peak=np.exp(-.5*((f-freq1)/width1)**2)
    notch=np.exp(-.5*((f-freq2)/width2)**2)
    d=np.exp(w*np.log(D)+(1-w)*np.log(L)+slope+np.log(8)*peak-np.log(5)*notch)
    d=np.clip(d,.02,30.)
    return d/avg(d),dict(mix=w,slope=b,peak=freq1,notch=freq2,wp=width1,wn=width2)

def spectrum(d,rho):
    # h_i is a true integer circular delay in the common source, in samples.
    c,p=d.shape
    ph=np.exp(-2j*np.pi*np.arange(p)[:,None]*2*np.arange(c)[None]/(2*(p-1)))
    ph[[0,-1]]=ph[[0,-1]].real
    h=ph*np.sqrt(d.T)
    C=(1-rho)*np.eye(c)[None]*d.T[:,:,None]+rho*h[:,:,None]*h.conj()[:,None,:]
    assert np.max(abs(C.diagonal(axis1=1,axis2=2).real-d.T))<1e-10
    return C
def draw(d,e,rho):
    combine=np.concatenate([np.roll(e[...,-1:,:],2*i,axis=-1) for i in range(len(d))],axis=-2)
    eps=np.sqrt(1-rho)*e[...,:-1,:]+np.sqrt(rho)*combine
    return inv(fft(eps)*np.sqrt(d))

def power(x,bins):
    return 2*np.sum(abs(fft(x)[:,bins])**2)

def expose(x,st,draw_id,spec,db,seed=274311):
    c=len(x)
    W,D,L=train.shapes()
    v=np.random.default_rng([274312,st,draw_id,4401])
    if spec=='W':d=np.ones((c,N//2+1))
    elif spec=='Mx':
        d=np.array([D,L,D] if v.integers(2) else [L,D,L])[:c];d=d[v.permutation(c)]
    elif spec in ('X','R'):d=np.array([unexpected(st,draw_id,i)[0] for i in range(c)])
    else:raise ValueError(spec)
    rho=.55 if spec=='R' else 0
    K=spectrum(d,rho)
    bins=np.flatnonzero(rd.setup(*mech.acquisition()[7:9])['mask'])
    assert not any(a in bins for a in (0,N//2))
    t=power(x,bins)
    s=np.sqrt(t*10**(-db/10)/(2*d[:,bins].sum()))
    e=np.random.default_rng([seed,st,draw_id,db]).standard_normal((c+1,N))
    n=s*draw(d,e,rho)
    qt=np.random.default_rng([seed+2,st,draw_id,db]).standard_normal((8,c+1,N))
    a=s*draw(d,qt,rho)
    z=x+n
    known=s*s*K
    calibrated=estimate(a)
    exp=10*np.log10(t/(2*np.trace(known[bins].real,axis1=1,axis2=2).sum()))
    assert abs(exp-db)<1.e-10
    h=zero_lag(K)
    return (z,known),(z,calibrated),dict(sd=s,rho=rho,expected=exp,band=10*np.log10(t/power(n,bins)),
        full=10*np.log10(np.sum(x*x)/np.sum(n*n)),innovation=sha_bytes(e),observation=sha_bytes(z),quiet=sha_bytes(a),
        quiet_innovation=sha_bytes(qt),spectrum_hash=sha_bytes(known),est_hash=sha_bytes(calibrated),diagonal=sha_bytes(d),
        rmslog=np.mean(np.log(marginal_means(x,calibrated)/marginal_means(x,known))**2)**.5,
        relcsd=np.linalg.norm(calibrated-known)/np.linalg.norm(known),cov0=np.linalg.norm(zero_lag(calibrated)-s*s*h)/np.linalg.norm(s*s*h),
        offdiag=abs(h-np.eye(c)).max(),condition=np.linalg.cond(h),
        condition_est=np.linalg.cond(zero_lag(calibrated)),noise_ratio=np.sqrt(np.trace(zero_lag(calibrated))/c)/s)
