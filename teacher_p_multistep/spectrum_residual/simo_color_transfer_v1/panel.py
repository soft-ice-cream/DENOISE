"""Independent low-SNR validation. All branches are evaluated on joint FRFs."""
from crio import *
from views import new_panel,units,pack,check_ids,save_source
from methods import filt,avg,ce,wiener,bs_load
from assemble import load_head
from calibrator import ARMS,torch,train
import time
N=2048
def fingerprints():
    q=verify(out/'training')
    for k,v in q['fit'].items():assert sha(out/k/'OK.json')==v
    return q
def trained(x,p,w,s,d,ix,heads):
    def as_tensor(q):return torch.as_tensor(q,dtype=torch.float32)
    mask=np.arange(3)[None,:]<np.diff(ix)[:,None]
    # mask protects a missing third sensor; these arrays never mix parents.
    assert d.shape==(len(x),1025)
    inp,pp,ww,dd=[as_tensor(pack(u,ix)) for u in [x,p,w,d]]
    sel=torch.as_tensor(mask)
    dd[~sel]=1.
    assert (s==np.repeat(s[ix[:-1]],np.diff(ix))).all()
    sd=as_tensor(s[ix[:-1]])
    return {arm:m(inp,ww if arm=='J0' else pp,sd,dd,sel)[sel].numpy() for arm,m in heads.items()}
def predict_many(net,y,s,shape,ix,heads,bs,doce=True,extra=None):
    """The only inference arguments are waveforms, SD, noise spectra, grouping, models."""
    assert shape.shape==(len(y),1025) and np.all(shape>0) and np.allclose(avg(shape),1)
    z,a,u,active=units(y,s)
    counts={'nfe':0}
    def D(v,t):
        counts['nfe']+=len(v)
        return net.predict(v,t)
    p=D(z,a)
    base=p.astype(float)*u[:,None]
    nominal=base.copy();nominal[~active]=y[~active].astype('f4')
    ans=dict(raw=y,P1=nominal,U=base)
    w=wiener(z,a,shape)
    tmp=dict(BS=bs(z,p,a,shape),Wiener=w)
    if doce:tmp.update(ce(z,a,shape,D,(4,),p)[0])
    tmp.update(trained(z,p,w,a,shape,ix,heads))
    if extra is not None:tmp.update(extra(D,z,p,a,shape,w,ix))
    ans.update({k:v.astype('f4').astype(float)*u[:,None] for k,v in tmp.items()})
    if np.all(shape==1):
        for k in ['BS',*heads]:
            if k!='J0':assert np.array_equal(ans[k],base)
        if doce:assert np.allclose(ans['CE4'],base,atol=5e-6,rtol=1e-5)
    assert all(np.isfinite(v).all() and v.shape==y.shape for v in ans.values())
    return ans,counts['nfe']
def innovation(ps,sd,seed):
    return np.vstack([np.random.default_rng([seed,p['stratum'],p['draw'],sd]).standard_normal((len(p['nodes']),N))
                            for p in ps])
def amplitudes(x,ix,level):
    a=np.array([np.sqrt(np.mean(x[i:j]**2))*10**(-level/20) for i,j in zip(ix,ix[1:])])
    return np.repeat(a,np.diff(ix))
def scorepack(ps,x,s,ix,waves,level):
    _,_,_,active=units(x,s)
    return [(p,dict(clean=x[i:j],sd=s[i],active=active[i],waves={k:v[i:j] for k,v in waves.items()},rep=level))
        for p,i,j in zip(ps,ix,ix[1:])]
def log_rec(d,data):
    rec=assess_all(d,data)
    assert all(np.isfinite([r['frf'],r['shape_f1'],r['mse']]).all() for r in rec)
    return rec
@torch.inference_mode()
def run(tag):
    d=out/tag;net=init();q=int(tag[1:]);meta=fingerprints()
    heads={k:load_head(k)[0] for k in ARMS};bs,bsh=bs_load()
    x,ps,ix=new_panel(q*8,(q+1)*8,273102)
    assert len(ps)==32
    check_ids(ps,read(out/'training'/'parents.json'))
    data=[];bill=0;hashes={}
    for db in (0,5):
        s=amplitudes(x,ix,db)
        z=innovation(ps,db,273112)
        u={}
        for n,shape in zip('DL',train.shapes()[1:]):
            y=x+s[:,None]*filt(z,np.sqrt(shape))
            v,nfe=predict_many(net,y,s,np.broadcast_to(shape,(len(y),1025)),ix,heads,bs)
            bill+=nfe
            u.update({(n,k):a for k,a in v.items()})
        data+=scorepack(ps,x,s,ix,u,db)
        hashes[str(db)]={n+'_'+k:sha_bytes(y) for (n,k),y in u.items()}
        print(tag,db,bill,flush=True)
    save(d/'parents.json',ps);save(d/'digests.json',hashes)
    rec=log_rec(d,data)
    assert len(rec)==len(ps)*4*11
    assert train.weight_hash(net)==TEACHER and bill==len(x)*16
    write_ok(d,source=save_source('panel.py','calibrator.py','assemble.py'),seed=273112,split=273102,
        teacher=TEACHER,nfe=bill,bs=bsh,updates=0,records=len(rec),fit=meta['fit'])
if __name__=='__main__':run(sys.argv[1])
