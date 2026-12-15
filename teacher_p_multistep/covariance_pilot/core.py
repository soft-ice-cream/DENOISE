"""Paired covariance pilot, run from the research workspace (not the distribution checkout)."""
import os,sys,json,hashlib,time,csv
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy import signal
root=Path.cwd()
repo=Path(os.getenv('P_RELEASE',root/'.github-delivery-v14')).resolve()
base=root/'unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer/extended_benchmark_v2'
old=base/'batch2/run03/positive_confirmation'
out=root/'conv_cp_runs/teacher_p_sensor_covariance_pair_v1/run01'
here=Path(__file__).resolve().parent
sys.path[:0]=[str(repo),str(base/'batch1'),str(base/'batch2')]
def physics():
    import batch1_physics as ph,batch1_reader as rd,batch2_acquisition as ac,batch2_data as data
    return ph,rd,ac,data
def sha(p):
    return hashlib.sha256(p.read_bytes() if isinstance(p,Path) else np.ascontiguousarray(p).tobytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf8'))
def cast(x):return x.tolist() if hasattr(x,'tolist') else str(x)
def save(p,v):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(v,default=cast,allow_nan=False,ensure_ascii=False,indent=1),'utf8')
    tmp.replace(p)
def table(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
def rng(split,use,st=0,i=0,r=0,j=0):
    return np.random.default_rng(np.random.SeedSequence([20261215,split,use,st,i,r,j]))
def rms(x):return np.sqrt(np.mean(abs(np.asarray(x))**2,axis=-1))
def rel(x,y):return rms(x-y)/np.maximum(rms(y),1e-30)
def ft(x):return np.fft.rfft(x,norm='ortho')
def inv(x):return np.fft.irfft(x,norm='ortho')
N=2048
freq=np.fft.rfftfreq(N,1/512)
def norm(g):return g/((2*g.sum(-1)-g[...,0]-g[...,-1])/(2*(g.shape[-1]-1)))[...,None]
def smoothed(f,p,lo=10):
    k=(f>=.5)&(f<=220)
    val=np.convolve(np.pad(np.log(np.maximum(p[k],1e-300)),1,'reflect'),np.ones(3)/3,'valid')
    return np.exp(np.interp(freq.clip(lo,220),f[k],val))
def templates():
    inputs=root/'conv_cp_runs/mechanical_v2_01/data'
    D,L=inputs/'水滴底噪.csv',inputs/'大传感器底噪.csv'
    for p,n,fs,h in [(D,1024,4096,'4343800143d62848032daf7d75636c32514137487a5406b80a3c2c5a2d71f916'),(L,16384,1024,'a3078cd918d6cde5928ef6c96fb3d0991b89b6305eef96d3d2f06817e208a09a')]:
        assert sha(p)==h
        t,x=np.loadtxt(p,skiprows=1,delimiter=',',unpack=True)
        assert len(t)==n and np.isfinite(x).all() and np.diff(t).min()>0 and abs(t-np.arange(n)/fs).max()<.00006
        if p==D:d=x
        else:l=x
    b=freq.clip(10,220)
    f,p=signal.periodogram(d,4096,window='hann')
    k=(f>=12)&(f<=220)
    v=np.convolve(np.pad(np.log(p[k])+.92*np.log(f[k]),2,'reflect'),np.ones(5)/5,'valid')
    dp=b**(-.92)*np.exp(.5*np.interp(b,f[k],v))
    f,p=signal.welch(l[:8192],1024,nperseg=2048,window='hann')
    gs=[np.ones_like(b),b**(-.92),b**(-.85),1/b,dp,smoothed(f,p),smoothed(f,p,.5)]
    ds=dict(zip(['W','D92','L85','PINK','D-PSD','L-PSD','L-LF'],map(norm,gs)))
    fir=signal.firwin(161,238,fs=1024,window=('kaiser',8.6))
    real=[]
    for x in l[8192:].reshape(2,-1):
        y=np.convolve(np.pad(x-x.mean(),80,'reflect'),fir,'valid')[::2]
        real.append((y-y.mean())/np.std(y))
    return ds,np.array(real),fir
def math_checks(ds):
    res={}
    for j,(name,d) in enumerate(ds.items()):
        a=rng(3,5,j).normal(size=(4096,N))
        x=inv(ft(a)*np.sqrt(d))
        z=abs(ft(x))**2
        mult=np.r_[1.,np.full(1023,2.),1.]
        cuts=[0,10,40,100,160,220,257]
        stats=[]
        for lo,hi in zip(cuts,cuts[1:]):
            w=mult*((freq>=lo)&(freq<hi))
            delta=np.mean(z@w)-w@d
            stats.append(delta/np.sqrt(2*(w@(d*d))/4096))
        ac=np.fft.irfft(z.mean(0))
        delta=abs(ac-np.fft.irfft(d)).max()
        assert max(map(abs,stats))<5 and delta<.02
        test=np.stack([np.ones(N),(-1.)**np.arange(N),np.cos(2*np.pi*27*np.arange(N)/N),np.eye(1,N)[0],a[0]])
        er=max(rel(inv(ft(test)),test).max(),abs((abs(ft(test))**2@mult)/np.sum(test**2,axis=1)-1).max())
        g=d[::16];g=norm(g)
        I=np.eye(128)
        B=inv(ft(I)*np.sqrt(g));C=inv(ft(I)*g);S=inv(ft(I)*np.sqrt(g.max()-g))
        pos=np.arange(128)[:,None]
        dense=np.cos(2*np.pi*(pos-pos.T)[:,:,None]*np.arange(65)/128)@(g*np.r_[1,np.full(63,2),1])/128
        er=max(er,abs(B@B.T-dense).max(),abs(inv(ft(B)/np.sqrt(g))-I).max(),abs(C+S@S.T-g.max()*I).max())
        assert er<1e-10
        res[name]=dict(band_z=stats,ac_max=delta,operator_max=er,min_sd=np.sqrt(d.min()),max_sd=np.sqrt(d.max()),energy_fraction=(mult*((freq>=10)&(freq<=220)))@d/N)
    return res

# A single trajectory. Inputs d are spectral variances divided by scalar variance.
def trajectory(y,sd,d,eps,arm,D,log=None):
    s0=sd*np.sqrt(d.max(-1,keepdims=True)) if arm in ('C','R') else sd
    r=sd*np.sqrt(d)
    Y=ft(y)
    if arm in ('C','R'):z=y+inv(ft(eps[0])*np.sqrt(np.maximum(0,s0*s0-r*r)))
    elif arm=='W':z=inv(Y/np.sqrt(d))
    else:z=y
    ss=np.linspace(s0,.015,4)
    for step,s in enumerate(ss):
        pred=D(z,s)
        if log is not None:
            power=abs(ft(pred-y))**2
            log.append(np.stack([np.mean(power[:,(freq>=a)&(freq<b)],1) for a,b in [(0,10),(10,100),(100,160),(160,221)]]+[np.mean(r<=s,1)],1))
        if step==3:
            if arm=='W':return inv(ft(pred)*np.sqrt(d))
            if arm=='C':return inv(np.where(r>=s,ft(pred),Y+(r/s)**2*ft(pred-z)))
            return pred
        t=ss[step+1]
        if arm=='C':
            b=np.where(t>=r,s,np.minimum(s,r))
            tau=.5*t*np.sqrt(np.maximum(0,1-(t/b)**2))
            v=np.where(r<s,Y,ft(z))
            X=ft(pred);u=ft(eps[step+1])
            z=inv(np.where(t>=r,Y+np.sqrt(np.maximum(0,t*t-r*r))*u,
                           X+np.sqrt(t*t-tau*tau)/b*(v-X)+tau*u))
        else:
            tau=.5*t*np.sqrt(1-(t/s)**2)
            z=pred+np.sqrt(t*t-tau*tau)/s*(z-pred)+tau*eps[step+1]
def gaussian(ds):
    result={}
    n=128;t=np.arange(n)[:,None]/512
    a=np.exp(t*(2j*np.pi*np.array([32,77,80])-[4,8,3]))
    X=np.c_[a.real,a.imag];X/=np.linalg.norm(X,axis=0)
    I=np.eye(n);K=X@X.T+.01*I
    for j,name in enumerate(['W','D-PSD','L-PSD']):
        d=norm(ds[name][::16]);S=inv(ft(I)*d)*.01
        T=K+S;opt=np.linalg.solve(T,K).T
        tau=.1*np.sqrt(d.min());L=inv(ft(I)*np.sqrt(.01*np.maximum(0,d-d.min())))
        J=K+tau**2*I
        H=np.linalg.solve(J,L).T
        G=I+H@L
        mat=K@np.linalg.solve(J,I-L@np.linalg.solve(G,H))
        err=np.linalg.norm(mat-opt)/np.linalg.norm(opt)
        assert err<1e-9 and (j==0 or np.linalg.norm(K@S-S@K)>1e-6)
        gen=rng(3,8,j)
        yy=gen.standard_normal((4096,n))@np.linalg.cholesky(T).T
        m=dict(identity_error=err,commutator=np.linalg.norm(K@S-S@K))
        cache={}
        def D(z,s):
            key=float(s[0,0])
            if key not in cache:cache[key]=np.linalg.solve(K+key**2*I,K)
            return z@cache[key]
        for arm in ('P4','W','R','C'):
            def run(y,e):return trajectory(y,np.array([[.1]]),d[None],e,arm,D)
            units=np.eye(5*n).reshape(5,n,5*n).transpose(0,2,1)
            op=run(units[0],units[1:])
            A=op[:n].T-opt
            bias=np.trace(A@T@A.T)/n;var=np.sum(op[n:]**2)/4/n
            pred=sum(run(yy,gen.normal(size=(4,len(yy),n))) for _ in range(4))/4
            risk=rms(pred-yy@opt.T)**2
            assert abs(risk.mean()-bias-var)<5*risk.std()/64+1e-10
            m[arm]=dict(bias=bias,variance=var,mc=risk.mean(),se=risk.std()/64)
        w=gen.normal(size=(4,n));Y=yy[:1]
        h=.5/(1+np.linalg.norm(L,2)**2/tau**2)/np.array([1,1,2,2])[:,None]
        draws=[]
        for it in range(64):
            z=Y-w@L
            draws.append(z@np.linalg.solve(J,K))
            w+=h*((Y-w@L)@H.T-w)+np.sqrt(2*h)*gen.normal(size=w.shape)
        m['short_chain_rel']=rel(np.mean(draws[32:],axis=(0,1)),Y[0]@opt.T)
        result[name]=m
    return result

if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    ds,real,fir=templates()
    f,h=signal.freqz(fir,fs=1024,worN=8192)
    result=dict(generation=math_checks(ds),gaussian=gaussian(ds),fir220=abs(h[np.argmin(abs(f-220))]),stop_max=abs(h[f>=256]).max())
    print(result)
    np.savez(out/'SPECTRAL_TEMPLATES.npz',**ds)
    save(out/'MATH.json',result)
