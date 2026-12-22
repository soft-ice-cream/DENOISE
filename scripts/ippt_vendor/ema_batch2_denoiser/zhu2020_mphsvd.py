from .base import *
from scipy.signal import find_peaks
class Zhu(PerChannel):
    def run(self,a,fs,peak_freqs=None,threshold_T=.15,bandwidth_d=10.,max_components=80):
        N=len(a);m=N//2;n=N+1-m
        f=np.fft.rfftfreq(N,1/fs);mag=abs(np.fft.rfft(a))
        if peak_freqs is None:
            valid=(f>=10)&(f<=min(.49*fs,220))
            db=20*np.log10(np.maximum(mag,1.e-30))
            peaks=find_peaks(db,prominence=6.,height=np.median(db[valid])+12,distance=max(1,int(np.ceil(N/fs))))[0]
            peaks=peaks[valid[peaks]]
            ix=peaks[np.argsort(-mag[peaks])[:12]]
        else:ix=np.array([np.argmin(abs(f-fc)) for fc in peak_freqs],dtype=int)
        if not len(ix):return np.zeros_like(a),dict(found=False,retained=0)
        if N>2000 and N%2==0:
            u,s,v=components(a,min(m-1,max_components))
            u,v=v.T,u.T
        else:u,s,v=np.linalg.svd(np.lib.stride_tricks.sliding_window_view(a,n),full_matrices=False)
        out=np.zeros_like(a);weight=counts(m,n);partial=out.copy();keep=[];err=[]
        for j,c in enumerate(s):
            h=fftconvolve(u[:,j],v[j])*c/weight
            partial+=h
            e=abs(abs(np.fft.rfft(partial)[ix])-mag[ix])/np.maximum(mag[ix],1.e-24)
            err.append(e.max())
            fc=f[abs(np.fft.rfft(h)).argmax()]
            if min(abs(fc-f[ix]))<=bandwidth_d/2:
                out+=h;keep.append(j+1)
            if err[-1]<=threshold_T:break
        return out,dict(found=True,targets=f[ix],components=len(err),retained=len(keep),indices=keep,
              met=bool(err[-1]<=threshold_T),max_error=err[-1])
denoise=Zhu().denoise
