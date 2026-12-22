import numpy as np
from scipy.signal import ellip,filtfilt
from .cauchy_cwt import cwt,ridge,compress,bounds
EPS=np.finfo(float).tiny

def shape_filter(raw,x,cfg):
    filtered=raw.copy()
    if x is not None and len(raw)>=cfg.spatial_min:
        d=np.diff(np.asarray(x))
        if len(x)!=len(raw) or d.min()<=0 or not np.allclose(d,d[0]):raise ValueError("uniform increasing coordinates required")
        filtered=filtfilt(*ellip(4,.5,40,min(.8,2*cfg.spatial_cutoff*d[0])),raw)
    return filtered,raw/max(abs(filtered).max(),EPS)

def estimate(a,fs,f,gap,x,cfg):
    n=a.shape[1]
    grid=f*np.linspace(1-cfg.half_band,1+cfg.half_band,cfg.n_freqs)
    lo,hi=bounds(f,gap,n/fs,cfg)
    omega=2*np.pi*f
    def fail(why,q1,q2,end):
        return dict(seed_hz=f,status=why,Q1=q1,Q2=q2,t_end=end/fs),None
    if hi<=lo:return fail("unresolved",hi,hi,n)
    q1=np.clip((lo+hi)/5,lo,.95*hi)
    edge=int(np.ceil(cfg.ct*q1*fs/omega))
    if n-2*edge<4:return fail("short_pass1",q1,.95*hi,n)
    amp=[]
    for j in range(0,len(a),4):
        amp.extend(abs(ridge(cwt(a[j:j+4],fs,grid,q1),grid)[1]))
    amp=np.asarray(amp)
    zone=amp[:,edge:n-edge]
    scale=np.median(zone,axis=1)
    if scale.max()<=EPS:return fail("zero",q1,.95*hi,n)
    end=n
    for z in zone[scale>=cfg.node_trunc_thresh*scale.max()]:
        log=np.log(np.maximum(z,EPS))
        floor=np.percentile(log[int(.75*len(z)):],5)
        u=np.clip((log-floor)/max(log.max()-floor,1.e-14),0,1)
        j=int(log.argmax())
        hit=np.flatnonzero(u[j+1:]<cfg.decay_thresh)
        if len(hit):end=min(end,int(edge+j+1+hit[0]))
    min_end=int(np.floor(1.2*lo*cfg.ct*fs/(np.pi*f)))+1
    end=min(n,max(min_end,end))
    q2=.95*np.pi*f*end/(cfg.ct*fs)
    e=int(np.ceil(cfg.ct*q2*fs/omega))
    if end-2*e<4 or q2<lo:return fail("short_pass2",q1,q2,end)
    fr=[];zr=[]
    chunk=len(a) if cfg.svd_mode=="joint" else 4
    for j in range(0,len(a),chunk):
        w=cwt(a[j:j+chunk,:end],fs,grid,q2)
        fre,z=ridge(compress(w,cfg),grid)
        fr.extend(fre);zr.extend(z)
    zr=np.array(zr)
    valid=slice(e,end-e)
    t=np.arange(end)[valid]/fs
    t-=t.mean()
    z=zr[:,valid]
    mag=abs(z)
    fj=np.mean(np.array(fr)[:,valid],axis=1)
    slopes=np.log(np.maximum(mag,EPS))@t/(t@t)
    dj=-slopes/(2*np.pi*fj)
    unsigned=(mag/np.maximum(mag.max(axis=0),EPS)).mean(axis=1)
    phase=np.unwrap(np.angle(z),axis=1)
    sign=np.sign(np.cos(np.median(phase-phase[np.argmax(unsigned)],axis=1)))
    raw=unsigned*sign
    filt,renorm=shape_filter(raw,x,cfg)
    keep=abs(renorm)>=cfg.amp_thresh
    if not keep.any():return fail("no_points",q1,q2,end)
    def rs(v):return float(100*np.std(v[keep],ddof=1)/max(abs(v[keep].mean()),1e-15)) if keep.sum()>1 else None
    fm=float(fj[keep].mean());dm=float(dj[keep].mean())
    return dict(seed_hz=f,status='ok',freq_mean=fm,freq_per_point=fj,damping_mean=dm,
        damping_per_point=dj,freq_rsd=rs(fj),damping_rsd=rs(dj),mode_shape_raw=raw,
        mode_shape_renorm=renorm,mode_shape_filtered=filt,retained_point_mask=keep,
        t_end=end/fs,edge_window=[e/fs,(end-e-1)/fs],valid_samples=len(t),Q1=q1,Q2=q2,
        duration_limited=bool(min_end>n),stable=bool(0<dm<1),
        natural_hz=fm/np.sqrt(1-dm**2) if 0<dm<1 else None),zr

def synthesize(a,fs,modes):
    t=np.arange(a.shape[1])/fs
    cols=[]
    for m in modes:
        if not m.get('stable'):continue
        u=2*np.pi*m['freq_mean']*t
        h=np.exp(-m['damping_mean']*u)
        cols.extend([h*np.cos(u),h*np.sin(u)])
    if not cols:return np.zeros_like(a)
    X=np.array(cols).T
    return (X@np.linalg.lstsq(X,a.T,rcond=None)[0]).T
