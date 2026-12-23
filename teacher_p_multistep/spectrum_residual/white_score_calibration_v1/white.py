"""White marginal diagnostics on previously unseen parents and a separate analytic law."""
from common import *
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from white_transfer_v1.transfer import rat
tag=sys.argv[1]
dest=out/tag
mod,k,meta=init(tag)
sd=meta['sd']
calls=Counter()
# Real Fourier dimension per band. DC, Nyquist occur once.
dof=np.array([2048,79,80,1602,287])
seed=271503
def value(panel,x,ps):
    rng=np.random.default_rng(seed)
    eps=rng.standard_normal((2,)+x.shape)
    e=np.stack([eps[0],-eps[0],eps[1],-eps[1]]).reshape(-1,N)
    clean=np.tile(x,(4,1))
    y=clean+sd*e
    pred=mod.predict_stages(y,sd)
    assert list(pred)==stages
    calls['white_'+panel]+=len(y)
    save=dict(x=x,noise=eps,y=y,**pred)
    outrows=[]
    if panel=='mix':
        oracle=Oracle(bank,np.full(1025,sd**2))
        d,w,logz=oracle(y,True)
        save.update(oracle=d,responsibility=w)
        true=(d-y)/sd
        pred['oracle']=d
    for name,arr in pred.items():
        arr=arr.astype(float)
        q=(arr-y)/sd
        err=(arr-clean)/sd
        u=y/sd
        stats=dict(loss=band(err,err),correction=band(q,q),input=band(u,u),
                   c_input=band(err,u),c_corr=band(err,q),c_cross=band(u,q),dc=err.mean(1)[:,None]*np.ones((1,5)))
        if panel=='mix':
            stats.update(exact_error=band(q-true,q-true),truth=band(true,true),qdot=band(q,true),
                         irreducible=band(true+e,true+e),cross=2*band(q-true,true+e))
            assert np.allclose(stats['loss'],stats['exact_error']+stats['irreducible']+stats['cross'])
        for key,v in stats.items():
            stats[key]=(v if key=='dc' else v*N/dof).reshape(4,len(x),-1).mean(0)
        for i,p in enumerate(ps):
            for j,b in enumerate(bands):
                outrows.append(dict(panel=panel,sd=sd,stage=name,id=p['id'],st=p['stratum'],band=b,
                    **{key:v[i,j] for key,v in stats.items()}))
    np.savez_compressed(dest/(panel+'.npz'),**save)
    return outrows,y[:len(x)]
def derivatives(y,ps):
    rows=[]
    rng=np.random.default_rng(271504)
    for start in range(0,len(y),8):
        u=y[start:start+8]
        b=len(u)
        xx=torch.tensor(u,dtype=torch.float32,requires_grad=True)
        vals=mod(xx,torch.full((b,),float(sd),dtype=torch.float32))
        calls['jac_input']+=b
        v=rng.standard_normal(u.shape)
        v/=np.sqrt(dot(v,v))[:,None]
        h=np.maximum(np.sqrt(dot(u,u)),sd)[:,None]*1e-3
        hi=mod.predict_stages(u+h*v,sd);lo=mod.predict_stages(u-h*v,sd)
        calls['center_difference']+=2*b
        base=rng.standard_normal((b,4,N))
        g=np.fft.rfft(base)
        for j,(l,r) in enumerate([(0,40),(40,80),(80,881),(881,1025)]):
            g[:,j,:l]=0;g[:,j,r:]=0
        fs=np.fft.irfft(g)
        for name,val in zip(stages,vals,strict=True):
            a=torch.zeros_like(val,requires_grad=True)
            jt=torch.autograd.grad(val,xx,a,create_graph=True,retain_graph=True)[0]
            def jac(vec,tr=False):
                p,q=(val,xx) if tr else (jt,a)
                calls['vjp' if tr else 'jvp']+=len(vec)
                return torch.autograd.grad(p,q,torch.as_tensor(vec,dtype=torch.float32),retain_graph=True)[0].detach().numpy().astype(float)
            f=jac(v);t=jac(v,True)
            fd=(hi[name].astype(float)-lo[name])/(2*h)
            # 8-dimensional restriction selected without clean labels. Explicit Rayleigh witnesses.
            directions=np.concatenate([fs,v[:,None],f[:,None],t[:,None],(val.detach().numpy()-u)[:,None]],1)
            Q=np.linalg.qr(directions.transpose(0,2,1))[0]
            U=np.stack([jac(q) for q in Q.transpose(2,0,1)],axis=2)
            R=Q.transpose(0,2,1)@U
            eig,vec=np.linalg.eigh((R+R.transpose(0,2,1))*.5)
            w=(Q@vec[:,:,:1]).squeeze(-1)*np.sqrt(N)
            # Numerical confirmation along minimum-curvature direction.
            step=h*.25
            plus=mod.predict_stages(u+step*w,sd)[name].astype(float)
            minus=mod.predict_stages(u-step*w,sd)[name].astype(float)
            calls['rayleigh_fd']+=2*b
            check=dot(w,(plus-minus)/(2*step))
            for j in range(b):
                p=ps[start+j]
                rows.append(dict(id=p['id'],st=p['stratum'],sd=sd,stage=name,asym=rat(f-t,f)[j],fd=rat(fd-f,f)[j],
                    min_ritz=eig[j,0],rayleigh_fd=check[j],negative=int(eig[j,0]<-1e-4 and check[j]<-1e-4),
                    discrepancy=abs(eig[j,0]-check[j]),**{'ray_'+k:R[j,i,i] for i,k in enumerate(bands[1:])}))
    return rows
checks=testmath()
clean,ps=m.mech.panel(271505,16)
assert not {p['geometry'] for p in ps}&{r['geometry'] for r in m.check()}
m.save(dest/'parents.json',ps)
rows,y=value('continuous',clean.astype(float),ps)
print('white control',tag,sd,flush=True)
with sdpa_kernel(SDPBackend.MATH):jr=derivatives(y,ps)
m.table(dest/'jacobian.csv',jr)
pbank,bank,err=template_bank()
m.save(dest/'geometries.json',pbank)
sim=generate(bank)
labels=[dict(id='g%02d'%i,stratum=pbank[i//4]['stratum']) for i in range(64)]
extra,_=value('mix',sim,labels)
m.table(dest/'white.csv',rows+extra)
finish(dest,mod,meta,calls,seed=seed,geometry=271505,mixture=271506,loadings=271507,check=checks,superposition=err)
print('Finished',tag,calls,checks,err)
