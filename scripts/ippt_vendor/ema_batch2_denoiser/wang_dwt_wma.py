from .base import *
import pywt
kernel=np.array([-.019,-.028,0,.066,.147,.214,.240,.214,.147,.066,0,-.028,-.019])
kernel/=kernel.sum()

def end(a,fs):
    y=a/max(abs(a).max(),1.e-20)
    w=max(3,round(.005*fs))
    rms=np.sqrt(np.convolve(y*y,np.ones(w)/w,'valid'))
    ix=np.flatnonzero((np.arange(len(rms))>abs(y).argmax())&(rms<=.01))
    return int(ix[0]) if len(ix) else len(a)

class Wang(PerChannel):
    def denoise(self,y,fs,u=None,enable_truncation=False,enable_rms_truncation=False,**kw):
        a=np.asarray(y)
        if enable_truncation or enable_rms_truncation:
            n=max(end(v,fs) for v in np.atleast_2d(a))
            a=a[...,:max(1,n)]
        if a.shape[-1]<8:return dict(y_denoised=a.astype(float),meta=dict(short=True))
        return super().denoise(a,fs,u)
    def run(self,a,fs):
        c=pywt.wavedec(a,'db14',level=4)
        t=np.median(abs(c[-1]))/.6745*np.sqrt(2*np.log(len(a)))
        if t>0:c[1:]=[pywt.threshold(v,t,'soft') for v in c[1:]]
        v=pywt.waverec(c,'db14')[:len(a)]
        return np.convolve(np.pad(v,6,mode='reflect'),kernel,'valid'),dict(threshold=t,end=end(a,fs))
denoise=Wang().denoise
