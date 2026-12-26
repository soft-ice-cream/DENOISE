"""Observer-independent scoring ONLY. Uses the reference after inference."""
import numpy as np
from scipy.signal import find_peaks
from numpy.linalg import norm

def partitions(X):
    # [hits, channels, frequencies] across a single excitation and impact
    p=(abs(X)**2).sum(1)
    q=np.argsort(np.argsort(-p,axis=-1,kind='stable'),axis=-1)
    strong=q<np.ceil(.10*p.shape[-1])
    low=q>=np.ceil(.50*p.shape[-1])
    assert not np.any(strong&low)
    peak=np.zeros_like(p,dtype=bool)
    for k,r in enumerate(p):
        a=find_peaks(10*np.log10(np.maximum(r,np.finfo(float).tiny)),prominence=3,wlen=17)[0]
        for j in a[strong[k,a]]:peak[k,max(0,j-2):j+3]=True
    return dict(all=np.ones_like(strong),top10=strong,mid=~(strong|low),bottom50=low,
                peak=peak,offlow=low&~peak,shoulder=~(peak|low))
def inner(u,v):return (u.conj()*v).real.sum(1)
def close(X,Y,M,A,delta):
    e=Y-X;d0=M-Y;d1=A-M
    a=inner(e,e);b=inner(d0,d0);c=inner(d1,d1)
    d=2*inner(e,d0);f=2*inner(e,d1);g=2*inner(d0,d1)
    r0=a+b+d;r1=r0+c+f+g
    q0=inner(M-X,M-X);q1=inner(A-X,A-X)
    assert (abs(r0-q0)+abs(r1-q1)).sum()<2e-10*(a+b+c).sum()+1e-25
    out=dict(x=inner(X,X),noise=a,matched=inner(delta,delta),white=b,head=c,
             xw=d,xh=f,wh=g,MC=q0,A=q1,
             halfhead=inner(M-X+.5*d1,M-X+.5*d1),half=inner(e+.5*(d0+d1),e+.5*(d0+d1)))
    assert abs(out['halfhead']-r0-.25*c-.5*(f+g)).sum()<2e-10*(a+b+c).sum()+1e-25
    assert abs(out['half']-a-.25*(b+c+g)-.5*(d+f)).sum()<2e-10*(a+b+c).sum()+1e-25
    return out
def measure(tag,book,signal,x,cal_noise,bins,additional=()):
    def xf(z):return np.fft.rfft(z,norm='ortho')[...,bins]
    X=xf(x);Y=xf(signal['raw']);M=xf(signal['MC']);delta=xf(cal_noise)
    masks=partitions(X)
    for i in '01':
        A=xf(signal['A'+i])
        z=close(X,Y,M,A,delta)
        for m in additional:
            w=xf(signal[m+i])-X
            z[m]=inner(w,w)
        p={k:{j:float(a[b].sum()) for j,a in z.items()} for k,b in masks.items()}
        for j in z:
            for names in [('top10','mid','bottom50'),('peak','offlow','shoulder')]:
                assert abs(sum(p[k][j] for k in names)-p['all'][j])<=1.e-10*abs(z[j]).sum()+1.e-25
        for k,b in masks.items():
            book['energy'].append(dict(tag,seed=int(i),region=k,bins=int(b.sum()),**p[k]))
        # Signs for individual impacts, before aggregation.
        for a in range(len(Y)):
            s={j:float(q[a].sum()) for j,q in z.items()}
            def effect(n,t):
                if n==0:return 'none'
                return 'wrong' if t>=0 else 'over' if -t<n else 'benefit'
            book['impact'].append(dict(tag,seed=int(i),impact=a,
                white_class=effect(s['white'],s['xw']),head_class=effect(s['head'],s['xh']+s['wh']),**s))
def dynamic(z):
    rms=np.sqrt(np.mean(z**2,axis=-1));v=np.max(abs(z),axis=-1)
    return dict(rows=len(z),sum2=float((z**2).sum()),rms=float(np.sqrt((z**2).mean())),
            rms50=float(np.median(rms)),rms95=float(np.quantile(rms,.95)),peak=float(v.max()),
            peak50=float(np.median(v)),peak95=float(np.quantile(v,.95)),crest50=float(np.median(v/np.maximum(rms,1e-20))))
