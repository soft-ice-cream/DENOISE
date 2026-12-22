import numpy as np
from scipy.signal import detrend,find_peaks
from scipy.fft import rfft,rfftfreq,next_fast_len

def prepare(Y, cfg, idx_start=None, clamped_indices=None):
    a=np.atleast_2d(np.asarray(Y,dtype=float))
    if a.ndim!=2 or not np.isfinite(a).all():raise ValueError("finite M x N input required")
    start=int(np.argmax(np.sum(a**2,axis=0)) if idx_start is None else idx_start)+cfg.guard_samples
    if start<0 or start> a.shape[1]-16:raise ValueError("invalid free-decay interval")
    a=a[:,start:]
    if clamped_indices is not None:
        if not len(clamped_indices):raise ValueError("empty reference")
        a=a-np.mean(a[list(clamped_indices)],axis=0,keepdims=True)
    else:a=detrend(a,axis=1,type=cfg.detrend)
    return a,start

def candidates(a,fs,cfg):
    # A rectangular free-decay FFT preserves the highly informative early transient.
    n=next_fast_len(4*a.shape[1])
    f=rfftfreq(n,1/fs)
    p=np.mean(abs(rfft(a,n=n,axis=1))**2,axis=0)
    valid=(f>=cfg.lo)&(f<=min(cfg.hi,.49*fs))
    if not np.any(valid) or p.max()==0:return np.array([])
    db=10*np.log10(np.maximum(p,np.finfo(float).tiny))
    i,_=find_peaks(db,height=np.median(db[valid])+cfg.peak_floor_db,
                   distance=max(1,int(np.ceil(cfg.peak_distance_hz*n/fs))),prominence=cfg.min_prominence_db)
    i=i[valid[i]]
    return np.sort(f[i[np.argsort(-p[i])[:cfg.max_modes]]])
