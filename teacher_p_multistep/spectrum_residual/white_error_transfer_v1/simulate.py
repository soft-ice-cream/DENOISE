"""Analytic white-to-coloured error transport. Frozen models; doses are specified in q units."""
from pathlib import Path
from collections import Counter
import sys,time
import numpy as np
from scipy.special import logsumexp
import torch
import train as tr
import experiment as ex
from white_score_calibration_v1 import common as c
from low_frequency_calibration_v1 import lowband as lb
from white_score_calibration_v1.common import filt,Oracle,N,m
here=Path(__file__).resolve().parent
out=here/'artifacts'
def sq(a):return np.mean(a*a,-1)
def ip(u,v):return np.mean(u*v,-1)
def confirm_tilt():
    rng=np.random.default_rng(271800)
    B=[rng.normal(size=(i,24))*.2 for i in (1,3,6)]
    K=np.geomspace(.05,.36,13)
    t=min(K);b=rng.normal(size=24);y=rng.normal(size=(6,24))
    # Exponential tilting of p_t. Alternative explicit prior has shifted means and changed mixture weights.
    C=np.array([a.T@a for a in B])
    u=(C+t*np.eye(24))@b
    lw=.5*u@b
    errs={}
    for key,k in [('white',np.full_like(K,t)),('colour',K)]:
        z=y+filt(b,k-t)
        estimate=Oracle(B,k)(z)+t*b
        S=C+filt(np.eye(24),k)
        v=np.linalg.solve(S,(y[:,None]-u).transpose(1,2,0)).transpose(2,0,1)
        logits=lw-.5*(np.linalg.slogdet(S)[1]+((y[:,None]-u)*v).sum(-1))
        resp=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
        direct=(resp[:,:,None]*(u+np.einsum('kij,nkj->nki',C,v))).sum(1)
        errs[key]=float(abs(estimate-direct).max())
    assert max(errs.values())<1e-10
    return errs
def directions(B,k,t):
    rng=np.random.default_rng(271802);f=m.freq
    norm=lambda x:x/np.linalg.norm(x)
    _,_,V=np.linalg.svd(B,full_matrices=False)
    axis=V[0]
    A=filt(B,k-t)
    # Keep the original constraint, but also eliminate actual K-weighted sufficient statistics.
    A0=A.copy()
    A=np.vstack([A0/k.max(),filt(B,1-t/k)])
    _,s,V=np.linalg.svd(A,full_matrices=False)
    Q=V[s>1.e-13*s[0]]
    w=rng.normal(size=N);u=norm(w-(w@Q.T)@Q)
    assert np.linalg.norm(A@u)<1.e-10
    _,s0,V0=np.linalg.svd(A0,full_matrices=False)
    Q0=V0[s0>1.e-13*s0[0]]
    return norm(w-(w@Q0.T)@Q0),dict(low=norm(filt(w,(f>0)&(f<10))),high=norm(filt(w,(f>=160)&(f<=220))),axis=axis,null=u)
def fast(op):
    # Same likelihood factors as common.Oracle, packed for BLAS.
    u,v,_=zip(*op.parts)
    nc=np.array([len(a) for a in u])
    U=np.vstack(u);V=np.vstack(v)
    j=np.repeat(np.arange(len(nc)),nc)
    s=np.cumsum(nc)-nc
    logdet=np.array([q[2] for q in op.parts])
    def fn(y):
        z=y@U.T
        l=.5*np.add.reduceat(z*z,s,1)-logdet
        p=np.exp(l-logsumexp(l,axis=1,keepdims=True))
        return (z*p[:,j])@V
    return fn
def draw(ps,B,rep):
    rng=np.random.default_rng([271801,1,rep])
    waves=[];truth=[]
    for i,b in enumerate(B):
        z=rng.normal(size=len(b));waves.append(z@b)
        p=ps[i//2];fd=np.array(p['fd_hz']);alpha=np.array(p['alpha'])*(1+.08*(i%2))
        load=np.sqrt(.9)*z[0]+np.sqrt(.1)*z[1:]
        poles=-alpha+2j*np.pi*fd
        rx=(np.array(p['residue'])@np.array([1,1j]))*load
        iso=m.mech.isolated_peaks(dict(pole=poles,fd=fd,rx=rx))
        truth.append(dict(id=str(rep)+'-'+str(i),template=p['id'],stratum=p['stratum'],fd_hz=fd,
            alpha=alpha,isolated_h_peak=iso,hidden_index=None,loading=load,impulse=1.))
    return np.array(waves),truth
def heads(y,p1,sd,k,meta):
    base=m.base/'train_v2/artifacts/fit'
    rec=m.read(base/'OK.json')
    file=base/'weights_0512.pt'
    cksha=m.sha(file)
    assert cksha==rec['checkpoints'][-1]['sha256'] and rec['teacher']==c.SHA
    assert rec['gate']==ex.gamma
    ck=torch.load(file,weights_only=True,map_location='cpu')
    assert ck['step']==512 and ck['seen']==6144
    meta.update(heads=cksha,head_seeds=rec['seeds'])
    d=np.tile(k/sd**2,(len(y),1))
    args=[torch.tensor(v,dtype=torch.float32) for v in [y,p1,np.full(len(y),sd),d,ex.gate(d)]]
    ans={}
    for tag in ['AS','BS']:
        for j in range(3):
            arm=tag+str(j)
            h=tr.Head().eval();h.load_state_dict(ck['heads'][arm])
            assert tr.weight_hash(h)==rec['checkpoints'][-1]['hashes'][arm]
            ans[arm]=h(*args).numpy().astype(float)
    return ans
def assess(waves,truth,x,y,k,exact):
    from reader import setup,conform,detect,score_modes
    info=setup(*m.mech.acquisition()[7:9]);mask=info['mask']
    true_s=filt(exact-y,1/k)
    true_q=filt(exact-y,1/np.sqrt(k))
    rec=[]
    for tag,pred in waves.items():
        d=pred-exact;err=pred-x
        assert np.isfinite(pred).all()
        v=dict(distance=sq(d),mse=sq(err),cross=2*ip(d,exact-x),
             score=sq(filt(d,1/k)),score0=sq(true_s),q=sq(filt(d,1/np.sqrt(k))),q0=sq(true_q))
        v.update({q:b for q,b in lb.energy(d,d).items() if q in ['cal','low','body','top']})
        assert abs(v['distance']+sq(exact-x)+v['cross']-v['mse']).max()<1e-10
        for i,p in enumerate(truth):
            H=conform(pred[i],info);T=conform(x[i],info)
            modes=detect(H,info)[0]
            r,_,_,_=score_modes(p,modes,mask,'full',m.cut)
            a=np.linalg.norm((H-T)[mask]);s=np.linalg.norm(T[mask])
            rec.append(dict(i=i,arm=tag,**{name:q[i] for name,q in v.items()},
                frf=a/s,frf_abs=a,frf_norm=s,f1=2*r['hits']/(r['reported']+r['n_eligible']),
                **{z:r[z] for z in ['hits','weak_hit','strong_hit','weak_eligible','strong_eligible','near_pairs','near_pairs_both','extras']}))
    return rec
def simulate(n,rep,dst):
    tic=time.time()
    net,k,meta=c.init(n)
    confirm_tilt()
    ps,B,rel=c.template_bank()
    co,sha=lb.frozen()
    assert sha=='65f6656add8e9c057c3939141ab47f004ffb2dd1aa0edd57229b37e09ccefc49'
    assert meta['sd']==co['scales'][n]['sd']
    alpha=co['scales'][n]['alpha']
    t=k.min();J=1-t/k;s=np.sqrt(t);sd=meta['sigma']
    x,truth=draw(ps,B,rep)
    assert x.shape==(32,N)
    m.save(dst/'truth.json',truth)
    old=np.load(c.chk(c.out/n/'mix.npz'))['x']
    assert np.allclose(old,c.generate(B),rtol=1e-9,atol=1e-11)
    assert not {tr.digest(q) for q in x}&{tr.digest(q) for q in old}
    def rng(i):return np.random.default_rng([271801,i,rep])
    y=x+filt(rng(2).standard_normal(x.shape),np.sqrt(k))
    A=np.vstack(B)/np.sqrt(len(B))
    unit=np.full_like(k,t)
    color=Oracle(B,k);exact,resp,_=color(y,True)
    white=Oracle(B,unit);O=fast(white)
    G=fast(Oracle([A],unit));linear=fast(Oracle([A],k))(y)
    check=float(abs(O(y)-white(y)).max());assert check<1e-9,check
    assert np.linalg.norm(linear@A.T-filt(y-linear,1/k)@A.T@(A@A.T))<1e-6*max(1.,np.linalg.norm(linear@A.T))
    bill=Counter()
    def P(z,std=s,tag='white'):
        bill[tag]+=len(z)
        return net.predict(z,std).astype(float)
    center=P(y,sd,'center')
    waves=dict(raw=y,oracle=exact,P1=center,LMMSE=linear)
    waves.update(heads(y,center,sd,k,meta))
    # Exact IID auxiliary draws. Keep identical latent draws for paired readouts.
    gen=rng(4);many=np.tile(y,(96,1));z=many+filt(color.draw(many,gen)-many,J)+s*filt(gen.standard_normal(many.shape),np.sqrt(J))
    def avg(a):return a.reshape(96,32,N).mean(0)
    waves['iidO']=avg(O(z))
    pred=np.vstack([P(u,tag='iid') for u in np.split(z,24)])
    waves['iidP']=avg(pred);waves['iidC']=avg(pred-alpha*lb.low(z))
    del z,pred,many
    # Independent white marginal measurements.
    u=x+s*rng(5).standard_normal(x.shape)
    wo=O(u);wp=P(u,tag='marginal')
    chk=dict(den=sq((wo-u)/s),ambiguous=resp.max(1),x=sq(x))
    for a,v in [('OO',wo),('P25',.75*wo+.25*wp),('P50',(wp+wo)/2),('P75',.75*wp+.25*wo),('PP',wp),('CC',wp-alpha*lb.low(u)),('GG',G(u))]:
        chk[a]=sq((v-wo)/s)
    m.table(dst/'white.csv',[dict(i=i,**{k0:q[i] for k0,q in chk.items()}) for i in range(32)])
    old_axis,axes=directions(A,k,t)
    def null_err(v):
        return float(max(abs(color(y+filt(v*sg*magnitude*np.sqrt(N)/s,k-t))-exact).max()
                        for sg in (-1,1) for magnitude in [.01,.03,.05,.10,.20,.40]))
    olderr=null_err(old_axis);newerr=null_err(axes['null'])
    print('Background control, old and corrected',olderr,newerr,flush=True)
    assert newerr<1e-8
    # Same random stream, readouts and starting state for all conditional recursions.
    rate=np.exp(-.5)
    def run(fn,also=None):
        rg=rng(3)
        def noise():return filt(rg.standard_normal((4*32,N)),np.sqrt(J))
        z=np.tile(y+filt(center-y,J),(4,1))+s*noise()
        obs=np.tile(y,(4,1));total=np.zeros_like(z);other=np.zeros_like(z)
        for j in range(48):
            val=fn(z)
            if j>=24:
                total+=val/24
                if also is not None:other+=also(z)/24
            if j<47:
                z=rate*z+(1-rate)*(obs+filt(val-obs,J))+np.sqrt(t*(1-rate*rate))*noise()
        assert np.isfinite(total).all()
        return [q.reshape(4,32,N).mean(0) for q in [total,other]]
    waves['OO'],waves['OP']=run(O,P)
    waves['PP'],waves['PO']=run(P,O)
    waves['CC']=run(lambda z:P(z)-alpha*lb.low(z))[0]
    waves['GG']=run(G)[0]
    for a in [.25,.5,.75]:
        waves['P'+str(int(100*a))]=run(lambda z:(1-a)*O(z)+a*P(z))[0]
    print('network and conditional simulation',n,rep,dict(bill),round(time.time()-tic,2),flush=True)
    # Constant bias b in white score tilts the white density. Exact coloured output is D_K(y+Rb)+tb.
    stress=[];nulltest=0.
    for axis,v in axes.items():
        for a in [.01,.03,.05,.10,.20,.40]:
            for sign in [-1,1]:
                b=sign*a*np.sqrt(N)*v/s
                assert abs(sq(s*b)-a*a)<1e-12
                shift=exact+t*b
                tilt=color(y+filt(b,k-t))+t*b
                if axis=='null':nulltest=max(nulltest,float(abs(tilt-shift).max()))
                for rule,value in [('exact',tilt),('chain',run(lambda z:O(z)+t*b)[0] if a in [.05,.2] else None)]:
                    if value is None:continue
                    dist=value-exact;miss=tilt-exact;sam=value-tilt
                    vals=dict(distance=sq(dist),shift=sq(miss),solver=sq(sam),cross=2*ip(miss,sam),score=sq(filt(dist,1/k)),
                             mseraw=sq(value-x),fixed=sq(shift-exact),noise=sq(filt(exact-y,1/k)),
                             relative_change=sq(value-(waves['OO'] if rule=='chain' else exact)))
                    assert abs(vals['distance']-vals['shift']-vals['solver']-vals['cross']).max()<1e-9
                    for i in range(32):
                        stress.append(dict(i=i,axis=axis,a=a,sign=sign,rule=rule,**{name:q[i] for name,q in vals.items()}))
    assert nulltest<1e-8,nulltest
    m.table(dst/'bias.csv',stress)
    m.table(dst/'metrics.csv',assess(waves,truth,x,y,k,exact))
    dec=[]
    for end,ref in [('PP','iidP'),('CC','iidC'),('GG','LMMSE')]:
        d=waves[end]-exact;f=waves[ref]-exact;h=d-f
        a=waves['OO']-exact;b=waves['PO']-waves['OO'];cc=waves['OP']-waves['OO']
        inter=waves['PP']-waves['PO']-waves['OP']+waves['OO']
        v=dict(total=sq(d),reference=sq(f),change=sq(h),cross=2*ip(f,h))
        if end=='PP':
            v.update(drift=sq(b),readout=sq(cc),interaction=sq(inter),solver=sq(a))
            for label,u0,u1 in [('sd',a,b),('sr',a,cc),('si',a,inter),('dr',b,cc),('di',b,inter),('ri',cc,inter)]:
                v['cross_'+label]=2*ip(u0,u1)
            assert abs(sum(v[z] for z in list(v)[4:])-v['total']).max()<1e-9
        for i in range(32):dec.append(dict(i=i,method=end,**{k0:w[i] for k0,w in v.items()}))
    m.table(dst/'terms.csv',dec)
    np.savez_compressed(dst/'waves.npz',x=x,k=k,post=resp,**waves)
    np.savez_compressed(dst/'white.npz',u=u,wo=wo,wp=wp,old_axis=old_axis,**axes)
    assert tr.weight_hash(net)==c.SHA and all(p.grad is None for p in net.parameters())
    cls=[Path(__file__),here/'PROTOCOL.md',Path(c.__file__),Path(lb.__file__),Path(tr.__file__),Path(m.mech.__file__),Path(m.rd.__file__),Path(m.arc.__file__),Path(ex.__file__)]
    m.done(dst,**meta,protocol=m.sha(here/'PROTOCOL.md'),calls=dict(bill),spectrum=n,rep=rep,geometries=16,
           files_used={str(q.relative_to(m.base)):m.sha(q) for q in cls},frozen=sha,alpha=alpha,
           packed=check,null_error=nulltest,old_null_error=olderr,tests=c.testmath(),tilt=confirm_tilt(),superposition=rel,updates=0,
           elapsed=time.time()-tic)
    print('done',n,rep,round(time.time()-tic,2))
if __name__=='__main__':
    tag=sys.argv[1]
    with torch.inference_mode():simulate(tag[0],int(tag[1]),out/tag)
