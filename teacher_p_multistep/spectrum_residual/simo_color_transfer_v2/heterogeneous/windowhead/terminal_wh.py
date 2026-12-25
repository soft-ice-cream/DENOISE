"""Causal FOH and matched periodic FOH with explicitly closed initial state."""
from bench_wh import *
from scipy.signal import lfilter,resample
from scipy.optimize import brentq

def change(G,t):
    m,v,B,Q,old=G
    r=t*v.real+1j*v.imag
    z=-r.real/abs(r)
    peak=norm(B,axis=(1,2))/(2*z*np.sqrt(1-z*z))
    db=20*np.log10(peak[:len(old)]/peak[:len(old)].max())
    states=[dict(q,z=z[j],fn=abs(r[j])/(2*np.pi),speed=np.exp(r[j].real*.25),db=db[j],
                    weak=int(-30<=db[j]<=-15)) for j,q in enumerate(old)]
    return m,r,B,Q,states

def response(F,G,periodic):
    m,v,B,Q,ls=G
    E,b0,b1=p.factors(v,p.fs)
    X=np.zeros((*F.shape[:2],3,p.n))
    if periodic:P=np.zeros_like(X)
    n=np.arange(p.n)
    check=[];dist=[]
    for j,w in enumerate(v):
        e=E[j];r=w*w/(w-w.conjugate())
        q=lfilter([b1[j],b0[j]],[1.,-e],F,axis=-1)
        X+=B[j][:,None,:,None]*(F+2*np.real(r*q))[:,:,None,:]
        if periodic:
            # q[0] = b1*F[0] from zero prehistory, prior force also zero.
            # For periodic forcing the extra q[0] is E*qperiodic[-1] + b0*F[-1].
            end=e*q[...,-1]+b0[j]*F[...,-1]
            d=end/(1-e**p.n)
            qq=q+d[...,None]*(e**n)
            P+=B[j][:,None,:,None]*(F+2*np.real(r*qq))[:,:,None,:]
            closure=qq[...,0]-(e*qq[...,-1]+b0[j]*F[...,-1]+b1[j]*F[...,0])
            check.append(norm(closure)/max(1e-28,norm(qq[...,0]),norm(qq[...,-1])))
            dist.append(abs(1-e**p.n))
    x=resample(X,2048,axis=-1)
    if periodic:return x,resample(P,2048,axis=-1),max(check),min(dist)
    return x

def tail(x):
    return np.median(np.sum(x[...,-205:]**2,-1)/np.sum(x*x,-1))

def seek(F,G,targets):
    cache={}
    def logtail(t):
        if t not in cache:cache[t]=np.log(tail(response(F[:,:2],change(G,np.exp(t)),False)))
        return cache[t]
    lo,hi=np.log(.012),np.log(min(20,.11*np.min(abs(G[1].imag/G[1].real))))
    grid=np.linspace(lo,hi,10)
    vals=np.array([logtail(k) for k in grid])
    for target in targets:
        delta=vals-np.log(target)
        pairs=np.flatnonzero(delta[:-1]*delta[1:]<=0)
        if len(pairs):
            j=min(pairs,key=lambda q:abs(.5*(grid[q]+grid[q+1])))
            t=brentq(lambda x:logtail(x)-np.log(target),grid[j],grid[j+1],xtol=.0005)
        else:t=grid[np.argmin(abs(delta))]
        yield target,np.exp(t),len(pairs),len(cache)
def coupled(x,z):
    xb=controlled(x,p.bins,False)
    a=np.fft.rfft(xb);b=np.fft.rfft(z)
    ratio=norm(a[...,p.bins],axis=(-2,-1))/norm(b[...,p.bins],axis=(-2,-1))
    mask=np.ones(1025,bool);mask[p.bins]=False
    b[...,mask]=a[...,mask]
    pb=np.fft.irfft(b,n=2048)
    b[...,p.bins]*=ratio[...,None,None]
    pe=np.fft.irfft(b,n=2048)
    check=norm(tx(pb-z,p.bins))/norm(tx(z,p.bins))
    equal=np.max(abs(np.sum(xb**2,(-2,-1))/np.sum(pe**2,(-2,-1))-1))
    outgap=norm(np.fft.rfft(pe-pb)[...,mask])/norm(a)
    assert max(check,equal,outgap)<1e-11
    return xb,pb,pe,ratio,equal,outgap
def run(part):
    study=Study(part,False)
    i=int(part[1:])
    case,F,fd,_=ippt(i)
    for cell in range(8):
        base=p.structure(i,cell)
        uid=8*i+cell
        for target,scale,brackets,evals in seek(F,base,[.0001,.001,.005,.01,.03]):
            G=change(base,scale)
            X,fd0,H,ch=p.response(F,G)
            x,z,closure,gap=response(F,G,True)
            assert np.array_equal(fd0,fd)
            check=norm(x-X)/norm(X)
            ref=H[:,None]*tx(fd,p.bins)[:,:,None]
            steady=norm(tx(z,p.bins)-ref)/norm(ref)
            assert max(check,steady,closure)<1e-8,(check,steady,closure)
            xb,pb,pe,ratio,equal,outgap=coupled(x,z)
            truth,R=actual(G)
            desc=dict(dataset='boundary',uid=uid,batch='T',case=case,cell=cell,tail=round(target*10000))
            study.history.append(dict(desc,scale=scale,tgt=target,observed=tail(x[:,:2]),
                tail25=np.median(np.sum(x[:,:2,...,-512:]**2,-1)/np.sum(x[:,:2]**2,-1)),
                minz=min(q['z'] for q in truth),maxz=max(q['z'] for q in truth),
                weak=sum(q['weak'] for q in truth),brackets=brackets,evals=evals,closure=closure,one_minus=gap,
                initial=check,periodic=steady,energy_check=equal,outgap=outgap,gain=ratio.mean(),min_gain=ratio.min(),
                max_gain=ratio.max(),shift=norm(z-x)/norm(x),**ch))
            for arm,u in [('F',x),('P',z),('FB',xb),('PB',pb),('PE',pe)]:
                study.calc(dict(desc,domain=arm),u,fd,17200+uid,277121,truth,R,control=None if arm=='F' else x,
                           head=arm=='F',split=False)
            study.progress((cell,target))
    assert len(study.inputs)==3200 and len(study.history)==40
    study.close(case=case,force=digest(fd))
