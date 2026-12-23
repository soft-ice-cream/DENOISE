"""Five-dB paired transfer with no changes to weights, acquisition or modal reader."""
from crio import *
from methods import *
import torch,train,time
@torch.inference_mode()
def run(tag):
    t0=time.monotonic()
    net=init()
    d=out/tag;bs,bs_sha=bs_load()
    x,ps,ix,s,ref,k,hashes=load_shard(tag)
    valid=noise_domain(s)
    slices=[slice(i,j) for i,j in zip(ix,ix[1:])]
    bill=0
    def D(z,sd):
        nonlocal bill
        bill+=int(noise_domain(sd).sum())
        return np.vstack([net.predict(z[i:i+32],sd[i:i+32]) for i in range(0,len(z),32)])
    keys=[(p['stratum'],p['draw'],c) for p in ps for c in p['nodes']]
    arm={};meta={};routes=[];files={}
    for no,n in enumerate('DL',1):
        z=np.array([np.random.default_rng([272204,no,0,*key]).standard_normal(2048) for key in keys])
        base=x+z*s[:,None]
        assert np.max(abs(ref[n+'0raw']-base))<1e-12
        assert abs(np.max([abs(np.sqrt(np.mean(x[j]**2))*10**(-.25)-s[j.start]) for j in slices]))<1.e-12
        shape=train.shapes()[no]
        assert np.allclose(k[n]/avg(k[n]),shape,atol=1.e-7,rtol=1.e-6)
        y=x+s[:,None]*filt(z,np.sqrt(shape))
        p1=D(y,s)
        ans=dict(raw=y,P1=p1,Wiener=wiener(y,s,shape),BS=bs(y,p1,s,shape),Whiten=whiten(y,s,shape,D))
        v,track=ce(y,s,shape,D,p1=p1)
        ans.update(v)
        ans['P4C'],route=p4c(y,s,shape,D,valid,p1,[273001,no,int(tag[1:])])
        for name,a in ans.items():
            assert np.isfinite(a).all() and a.shape==y.shape
            if name not in ('raw','Wiener'):
                a=a.astype('<f4')
                a[~valid]=y[~valid].astype('<f4')
            arm[(n,name)]=a
            files[n+'_'+name]=sha_bytes(a)
        for i,(p,j) in enumerate(zip(ps,slices)):
            assert len(set(route[j]))==1
            routes.append(dict(id=p['id'],st=p['stratum'],spectrum=n,sigma=s[j.start],active=int(valid[j.start]),
                P4route=route[j.start],in_BS_sigma=int(.02<=s[j.start]<=.14),
                white_db=20*np.log10(np.linalg.norm(x[j])/np.linalg.norm(z[j]*s[j,None])),
                **{'ce'+str(l+1):q for l,q in enumerate(np.sqrt(np.mean(track[j],0)))}))
        meta[n]=dict(min=shape.min(),max=shape.max(),trace=avg(shape),
            shape_digest=sha_bytes(shape),old_delta=float(abs(base-ref[n+'0raw']).max()))
        print(tag,n,meta[n],bill,time.monotonic()-t0,flush=True)
    data=[(p,dict(clean=x[j],sd=s[j.start],active=valid[j.start],waves={k:v[j] for k,v in arm.items()}))
          for p,j in zip(ps,slices)]
    tab(d/'routes.csv',routes)
    # Retain compact examples and hashes for all predictions. No duplicated full historical arrays.
    ii=np.r_[0:2,8:10,16:18,24:26]
    pick=np.concatenate([np.arange(ix[i],ix[i+1]) for i in ii])
    np.savez_compressed(d/'examples.npz',ids=[ps[i]['id'] for i in ii],offsets=np.r_[0,np.cumsum(np.diff(ix)[ii])],
        clean=x[pick],sigma=s[pick],**{a+'_'+b:y[pick] for (a,b),y in arm.items()})
    save(d/'digests.json',files)
    rec=assess_all(d,data)
    assert len(rec)==32*2*9 and train.weight_hash(net)==TEACHER and all(p.grad is None for p in net.parameters())
    write_ok(d,source=source('protocol.md','dev.py'),reference=hashes,nfe=bill,teacher=TEACHER,bs=bs_sha,
             updates=0,checks=joint.sanity(),records=len(rec),parents=len(ps),spectra=meta,wall=time.monotonic()-t0)
if __name__=='__main__':run(sys.argv[1])
