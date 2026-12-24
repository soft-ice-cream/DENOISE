"""Paired covariance-aware finite differences for a single decision per impact."""
from adapter import *
import reader as rd
def metric(F,bins):
    assert np.all((bins>0)&(bins<N//2)) and (abs(F)>0).all()
    v=np.zeros(N//2+1)
    v[bins]=2*(abs(F).max()/abs(F))**2
    return v
def simweight():
    info=rd.setup(*mech.acquisition()[7:9])
    I=np.flatnonzero(info['mask'])
    return metric(info['spectrum'][I],I)
def weights(ids,s,d,Ms):
    # All tensors here and in inner() refer to original measurement units.
    return [m/np.sum(m*(s[ii,None]**2)*d[ii]) for ii,m in zip(ids,Ms,strict=True)]
def inner(ids,G,X,Y):
    a=(fft(X).conj()*fft(Y)).real
    return np.array([np.dot(w,a[ii].sum(0)) for ii,w in zip(ids,G,strict=True)])
def risk_path(y,ids,M,sd,shape,call,probes,step=.02,add=False):
    G=weights(ids,sd,shape,M)
    P,B,R=call(y);D=R-B
    def dot(x,z):return inner(ids,G,x,z)
    A=dot(D,D);fit=dot(B-y,D)
    direction=[]
    for v in probes:
        _,bh,rh=call(y+step*v)
        _,bl,rl=call(y-step*v)
        direction.append(dot(v,(rh-bh)-(rl-bl))/(2*step))
    trace=np.stack(direction)
    def est(q):
        B=fit+q.mean(0)
        soft=np.clip(-B/np.maximum(A,1e-15),0,1)
        return np.where(A<1e-15,0,soft),A+2*B
    t,Rdiff=est(trace)
    u,_=est(trace[:len(trace)//2]);w,_=est(trace[len(trace)//2:])
    hard=(Rdiff<0).astype(float)*(A>=1e-15)
    def combine(c):
        v=B.copy()
        for i,ii in enumerate(ids):v[ii]+=D[ii]*c[i]
        return v
    outs=dict(U=P,BS=B,WB=R,S=combine(t),H=combine(hard))
    log=[dict(A=a,fit=b,div=c,estimated=r,alpha=t0,hard=t1,half1=u1,half2=u2,
            div_se=ds,**{f'dir{k}':p for k,p in enumerate(col)}) for a,b,c,r,t0,t1,u1,u2,ds,col in
           zip(A,fit,trace.mean(0),Rdiff,t,hard,u,w,trace.std(0,ddof=1)/np.sqrt(len(trace)),trace.T,strict=True)]
    return outs,log
def validate(log,ids,mats,s,d,x,waves):
    G=weights(ids,s,np.broadcast_to(d,(len(x),1025)),mats)
    assert len(log)==len(ids)
    for k,v in waves.items():
        err=inner(ids,G,v-x,v-x)
        for r,t in zip(log,err):r['loss_'+k]=float(t)
    for r in log:
        r['actual']=r['loss_WB']-r['loss_BS']
        r['sign_equal']=int((r['actual']<0)==(r['estimated']<0))
        r['adaptive']=r['loss_S']-r['loss_BS']
        r['half_gap']=abs(r['half1']-r['half2'])
@torch.inference_mode()
def estimate(net,bs,y,s,d,ids,Ms,seed,force=None,scale=None,count=4,h=.02,also=False):
    if scale is None:z,a,u,_=units(y,s)
    else:a=np.full(len(s),scale,dtype=float);u=s/a;z=y/u[:,None]
    shape=np.broadcast_to(d,(len(s),1025))
    assert np.allclose(avg(shape),1.) and np.all(shape>0)
    assert sorted(np.concatenate(ids))==list(range(len(y))) and all(len(ii)>1 for ii in ids)
    T=align(force)[0] if force is not None else None
    def transform(v):return v if T is None else inv(fft(v)*T)
    def back(v):return v if T is None else inv(fft(v)*T.conj())
    def pilot(v):
        z=transform(v/u[:,None])
        p=net.predict(z,a)
        b=bs(z,p,a,shape)
        if np.all(shape==1.):assert np.array_equal(b,p)
        b=back(b.astype('f4')).astype(float)
        # Pilot is returned to the measurement clock before the spatial refit.
        P=back(p)
        w=groups(v/u[:,None],b,a,shape,ids)
        return tuple(q.astype('f4').astype(float)*u[:,None] for q in (P,b,w))
    zn=np.random.default_rng(seed)
    probes=[s[:,None]*filt(zn.standard_normal(y.shape),np.sqrt(shape)) for _ in range(count)]
    out,log=risk_path(y,ids,Ms,s,shape,pilot,probes,step=h)
    if also:out['WU']=groups(y,out['U'],s,shape,ids)
    assert all(np.isfinite(v).all() for v in out.values())
    return out,log,(2*count+1)*len(y)
