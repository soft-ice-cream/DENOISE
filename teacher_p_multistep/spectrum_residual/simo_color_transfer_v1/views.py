"""Low-SNR paired training views for the frozen teacher. Full multi-channel records only."""
from crio import *
from methods import avg,filt,wiener
from physical import physical
import torch,train
N=2048
def history():
    old=[p for i in range(16) for p in read(archive/'artifacts'/f'S{i:02d}'/'parents.json')]
    single=read(root.parent/'run01/train_parents.json')
    return old+single
def check_ids(ps,old):
    unique(ps,old)
    h={p.get('first_hash',p['clean']) for p in old}
    assert not {p['first_hash'] for p in ps}&h
def new_panel(n0,n1,split,tiers=(1,2,3,4)):
    pairs=[physical(st,i,split) for st in tiers for i in range(n0,n1)]
    X,ps=zip(*pairs)
    ps=list(ps);check_ids(ps,history())
    ix=np.cumsum([0]+[len(x) for x in X])
    return np.vstack(X).astype(float),ps,ix

def units(y,s):
    valid=noise_domain(s)
    u=np.where(valid,1.,s/.1)
    return y/u[:,None],s/u,u,valid

def view(p,v):
    a=[273111,273101,p['stratum'],p['draw']]
    order=np.random.default_rng([*a,9]).permutation([0.,5.])
    rng=np.random.default_rng([*a,v])
    db=order[v] if v<2 else rng.uniform(-3.,7.)
    W,D,L=train.shapes()
    if v==0:d=D
    if v==1:d=L
    if v==2:
        f=np.arange(1025)/4
        b=rng.dirichlet(np.ones(3))@np.stack([W,D,L])
        a=rng.uniform(-.75,1.05)*np.log(np.clip(f,10,220)/80)
        for _ in range(2):
            a+=rng.uniform(-1.1,1.1)*np.exp(-.5*((f-rng.uniform(10,220))/rng.uniform(6,34))**2)
        d=np.clip(b*np.exp(a),.05,15.)
        d=d/avg(d)
    if v==3:d=rng.dirichlet(np.ones(3))@np.stack([W,D,L])
    assert abs(avg(d)-1)<1.e-10 and min(d)>0
    return d,db,rng.standard_normal((len(p['nodes']),N))

def pack(x,ix):
    a=np.zeros((len(ix)-1,3,x.shape[-1]),dtype=np.float32)
    for i,(l,r) in enumerate(zip(ix,ix[1:])):a[i,:r-l]=x[l:r]
    return a

def save_source(*names):
    return source('phaseB.md','physical.py','views.py',*names)

@torch.inference_mode()
def run(tag):
    d=out/tag;net=init()
    q=int(tag[1:])
    x,ps,ix=new_panel(32*q,32*(q+1),273101)
    info=[];bill=0
    assert len(ps)==128 and ix[-1]==352
    save(d/'parents.json',ps)
    for v in range(4):
        ds=[];noise=[];sigs=[];snrs=[]
        for i,p in enumerate(ps):
            l,r=ix[i:i+2];a,db,xi=view(p,v)
            s=np.sqrt(np.mean(x[l:r]**2))*10**(-db/20)
            ds.append(a);noise.append(s*filt(xi,np.sqrt(a)));sigs.append(s);snrs.append(db)
        full=np.vstack(noise)
        counts=np.diff(ix);sig=np.repeat(sigs,counts)
        raw=x+full
        y,s,u,active=units(raw,sig)
        pred=net.predict(y,s)
        dmat=np.repeat(ds,counts,axis=0)
        w=wiener(y,s,dmat)
        assert np.isfinite(pred).all()
        bill+=len(y)
        for i,p in enumerate(ps):
            l,r=ix[i:i+2]
            info.append(dict(id=p['id'],tier=p['stratum'],view=v,sd=sig[l],factor=u[l],nominal=snrs[i],
                db=20*np.log10(np.linalg.norm(x[l:r])/np.linalg.norm(full[l:r])),
                active=int(active[l]),spectrum=sha_bytes(ds[i]),obs=sha_bytes(y[l:r]),teacher=sha_bytes(pred[l:r])))
        np.savez(d/f'view{v}.npz',x=pack(x/u[:,None],ix),s=s[ix[:-1]].astype('f4'),y=pack(y,ix),p=pack(pred,ix),
                 w=pack(w,ix),d=np.array(ds,dtype='f4'),mask=np.arange(3)[None,:]<counts[:,None])
        print(tag,v,bill,flush=True)
    tab(d/'views.csv',info)
    assert train.weight_hash(net)==TEACHER and all(q.grad is None for q in net.parameters())
    write_ok(d,source=save_source(),teacher=TEACHER,nfe=bill,updates=0,split=273101,parents=len(ps),seed=273111)
if __name__=='__main__':run(sys.argv[1])
