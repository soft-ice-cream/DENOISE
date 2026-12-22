from .base import *
import pywt
def threshold(v,rule):
    n=len(v)
    if rule=='minimax':return .3936+.1829*np.log2(n) if n>32 else 0.
    t=np.sqrt(2*np.log(n))
    if rule=='sqtwolog':return t
    d=np.sort(v*v);j=np.arange(1,n+1)
    risk=n-2*j+d.cumsum()+(n-j)*d
    z=np.sqrt(d[risk.argmin()])
    if rule=='rigrsure':return z
    if rule!='heursure':raise ValueError(rule)
    return t if d.mean()-1<np.log2(n)**1.5/np.sqrt(n) else min(t,z)
class Ravizza(PerChannel):
    def run(self,a,fs,method='dwt',wavelet='sym2',level=2,rule='heursure',mode='hard',preset='transient',m=None,l_pct=5.):
        if method=='svd':
            A,U,s=rect(a,m or min(300,len(a)//2))
            k=int((s>=s[0]*l_pct/100).sum())
            return reconstruct(A,U,k),dict(rank=k,pct=l_pct)
        if method!='dwt':raise ValueError(method)
        if preset=='stationary':wavelet,level,rule='coif4',3,'minimax'
        c=pywt.wavedec(a,wavelet,level=level);ts=[]
        for i in range(1,len(c)):
            sigma=np.median(abs(c[i]))/.6745
            t=sigma*threshold(c[i]/sigma,rule) if sigma else 0.
            if t>0:c[i]=pywt.threshold(c[i],t,mode)
            ts.append(t)
        return pywt.waverec(c,wavelet)[:len(a)],dict(thresholds=ts)
denoise=Ravizza().denoise
