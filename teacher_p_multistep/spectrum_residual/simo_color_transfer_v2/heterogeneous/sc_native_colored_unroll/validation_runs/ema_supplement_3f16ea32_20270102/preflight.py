from control import *
import baselines as b
import numpy as np
from scipy.special import hyp1f1
def err(a,v):return float(abs(a-v).max()/max(abs(v).max(),1e-300))
def process(m,y,s):return np.stack([b.apply(m,a,p)[0] for a,p in zip(y,s,strict=True)])
def proof():
    passed('G0_model')
    import threadpoolctl as tp
    libs=tp.threadpool_info()
    need(all(a['num_threads']==1 for a in libs),'BLAS')
    rng=np.random.default_rng(298021)
    t=np.arange(b.N)
    y=np.array([np.zeros(b.N),t==0,t==2047,np.cos(.431*t)*np.exp(-t/511),
                (np.cos(.3*t)+np.cos(.307*t))*np.exp(-t/700),rng.normal(size=b.N)])
    s=np.exp(rng.normal(size=(len(y),1025))*.5-2)
    rec={}
    for L in (62,512):
        sig=np.vstack([y,np.ones(b.N),(-1.)**t])
        a=err(b.synth(b.analysis(sig,L),L),sig)
        need(a<1.e-11,L,a)
        rec[str(L)]=a
    w=np.ones(1025)
    for a in (w,w*np.linspace(.2,1,1025),w*(np.arange(1025)==81),w*(np.arange(1025)%1024==0)):
        d=b.projection(a,512)
        z=err(d,b.projection(a,512,True)) if a is w else abs(d-b.projection(a,512,True)).max()/a.max()
        need(z<1e-10,'map',z)
        rec.setdefault('map',[]).append(z)
    d,g,e=b.noise(w.tobytes(),512,100)
    need(abs(d-(b.grid(512)[3]**2).mean(1,keepdims=True)).max()<1.e-12,'white')
    scalar=sum(b.moments(v,d,e,512) for v in b.probes(w))/64
    rec['d2_scalar']=err(scalar,g)
    need(rec['d2_scalar']<1.e-10,'D2')
    x=b.probes(w,4096,298023)
    p,q=np.zeros_like(d),np.zeros_like(d)
    for chunk in np.split(x,64):
        p+=(abs(b.analysis(chunk,512))**2).sum(0)/4096
        q+=b.moments(chunk,d,e,512).sum(0)/4096
    for n,u,v in [('D1',d,p),('D2',g,q)]:
        dif=[float(u[j].sum()/v[j].sum()-1) for j in (0,slice(1,-1),-1)]
        rec[n]=dif
        rec['bin_'+n]=np.percentile(abs(u/v-1),[50,95,100])
        save(R/'G0_numeric'/'projection.json',rec)
        need(max(map(abs,dif))<.05,n,dif)
    xi,rho=np.meshgrid(*[[0,1e-4,.1,1,10,100]]*2)
    def alt(z,r):return np.sqrt(np.pi*z/(1+z))/2*hyp1f1(-.5,1,-r*z/(1+z))
    need(abs(b.amp(xi,rho,1)-alt(xi,rho)).max()<1e-10,'amplitude')
    r=np.array([.5,4.,2.])
    trace=[]
    est=b.second(np.sqrt(r[:,None]).astype(complex),np.ones((3,1)),1e-12,trace)
    for i in range(3):
        init=0 if not i else .98*prev**2+.02*(r[i]-1)
        prev=alt(init,r[i])
        f=.98*prev**2+.02*(r[min(2,i+1)]-1)
        need(np.allclose(np.ravel(trace[i]),[init,prev,f],rtol=0,atol=1e-10) and abs(est[i,0]-alt(f,r[i]))<1e-10,i)
    limits={}
    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(1) as pool:
        for m in b.METHODS:
            z=process(m,y,s)
            rev=pool.submit(process,m,y[::-1],s[::-1])
            v=y.copy()
            v[2:]*=-8
            need(np.array_equal(z,rev.result()[::-1]) and np.array_equal(z[:2],process(m,v,s)[:2]),m,'independence')
            isolated=y.copy()
            isolated[:-1]=0
            need(np.array_equal(z[-1],process(m,isolated,s)[-1]) and np.array_equal(z[-1],process(m,y[-1:],s[-1:])[0]),m,'isolation')
            odd=abs(process(m,-y,s)+z).max()
            limits[m]=dict(odd=odd,neighbor=0,isolated=0,permutation_parallel=0,single=0)
            need(odd==0 if m==b.METHODS[0] else odd<1.e-8,m,odd)
            for k in (-3.7,.001,1000.):
                dif=max(abs(a-v).max()/max(abs(r).max(),1e-300) for a,v,r in zip(process(m,y*k,s*k*k)/k,z,y))
                limits[m][str(k)]=dif
                need(dif<(1.e-6 if m==b.METHODS[0] else 1.e-5),m,dif)
            for u,p0 in [(y[1,:-1],s[0]),(y[1],-s[0]),(y[1],s[0]*np.nan)]:
                try:b.apply(m,u,p0)
                except ValueError:continue
                raise ValueError('input guard')
    need(np.array_equal(process(b.METHODS[0],y,s*0),y),'zero')
    for fn in (b.dwt,b.hankel):
        need(max(err(fn(row,True)[0],row) for row in y)<1e-10,'identity')
    need(b.retained(np.array([1,.05,np.nextafter(.05,0)]))==2,'rank tie')
    return dict(projection=rec,limits=limits,blas=[(a['prefix'],a['version'],a['num_threads']) for a in libs],pLSCF=0,LSFD=0)
if __name__=='__main__':gate('G0_numeric',proof)
