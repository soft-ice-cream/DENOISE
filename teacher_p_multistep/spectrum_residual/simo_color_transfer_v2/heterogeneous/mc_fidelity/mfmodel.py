"""One estimator per impact. Force and poles enter only the auxiliary training loss or the evaluator."""
from mfdata import *
import mfops as op
from frozen_audit_v1 import experiment as ex
import marginal_noise as mn
from probe_wh import roll
from adapter import models,verify_net
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
LEVEL=.03
def cpu():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
def frozen():
    net,heads=models()
    verify_net(net);net.eval();net.requires_grad_(False)
    return net,heads
def init(seed):
    torch.manual_seed(seed)
    return tr.Head()
def project(jobs):
    for _,K in jobs:mn.cov_check(K)
    views=[mn.views(K) for y,K in jobs]
    z=np.vstack([LEVEL*(T@y) for (y,K),w in zip(jobs,views) for T,L,d in w])
    d=np.vstack([d for w in views for T,L,d in w])
    return z,d,views
def input_args(z,c,d):
    s=np.full(len(z),LEVEL)
    return tuple(np.ascontiguousarray(x,'f4') for x in (z,c,s,d,ex.gate(d)))
def launch(head,args):
    # identical length-96 chunking on train and eval, no batch statistics
    return torch.cat([head(*(v[i:i+96] for v in args)) for i in range(0,len(args[0]),96)])
@torch.inference_mode()
def stages(net,z):
    c=[];u=[]
    for i in range(0,len(z),96):
        sub=z[i:i+96]
        a,_,b=net.predict_stages(sub,np.full(len(sub),LEVEL)).values()
        c.append(a);u.append(b)
    return np.vstack(c),np.vstack(u)
def synth(v,L):
    a,b=v.double().reshape(2,2,4,2,4,3,2048)
    return (L@((a-b)*.5)).mean(-3)/LEVEL
def cache_one(i,net,checkop):
    start=time.time();x,F,ref,jobs,meta=train_case(i)
    z,d,views=project(jobs)
    assert len(z)==192
    clean=np.vstack([LEVEL*(T@y) for y,w in zip(x.reshape(8,3,2048),views[:8],strict=True) for T,L,b in w])
    L=np.asarray([[v[1] for v in w] for w in views]).reshape(2,4,2,4,3,3)
    both=np.vstack([z,-z])
    c,_=stages(net,both)
    k=dict(zip(('z','mc','s','d','g'),input_args(both,c,np.vstack([d,d])),strict=True))
    k.update(clean=np.vstack([clean,clean,-clean,-clean]).astype('f4'),L=L,**op.prepare(x,F,ref))
    a=synth(torch.tensor(k['clean']),torch.tensor(L)).numpy()
    assert norm(a-x)/norm(x)<2e-6
    meta.update(cond=k['cond'],cache={name:ps.digest(np.asarray(v)) for name,v in k.items()},nfe=len(both))
    if checkop:
        meta['checks']=[op.controls(x[:,:h],F[:,:h],ref) for h in (1,2)]
    target=TEMP/f'{i:03d}.npz'
    assert not target.exists();np.savez(target,**k)
    meta.update(seconds=time.time()-start,cache_sha=sha(target))
    dump(TEMP/f'{i:03d}.json',meta)
    return meta
def read_cache(i,verify=False):
    fn=TEMP/f'{i:03d}.npz'
    if verify:assert sha(fn)==read(fn.with_suffix('.json'))['cache_sha']
    with np.load(fn,allow_pickle=False) as z:
        return {n:torch.from_numpy(z[n]) for n in z.files}
def losses(model,q):
    v=launch(model,[q[k] for k in ('z','mc','s','d','g')])
    la=((v-q['clean'])/LEVEL).square().mean()
    lm=op.mechanics(synth(v,q['L']),q['t'],q['K'],q['ref'],q['floor'])
    return la,lm
def map_cache(batch):
    cpu();net,_=frozen();out=[]
    for i in batch:
        a=cache_one(i,net,i<CAL_N)
        if i%20<4 or i<4:print('cached',i,round(a['seconds'],3),flush=True)
        out.append(a)
    verify_net(net)
    return out
def make_cache(first,last):
    t=time.time();TEMP.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        meta=sum(pool.map(map_cache,[list(range(i,last,4)) for i in range(first,first+4)]),[])
    meta.sort(key=lambda a:a['index'])
    assert [a['index'] for a in meta]==list(range(first,last))
    print('cache built',len(meta),'seconds',round(time.time()-t,1),flush=True)
    return meta
def calibrate():
    e=np.concatenate([read_cache(i,True)['ref'].abs().square().sum((-1,-2)).numpy() for i in range(CAL_N)])
    c=max(.01*np.median(e),1/40000.)
    book=[]
    for seed in SEEDS:
        m=init(seed);before=tr.weight_hash(m)
        for i in range(CAL_N):
            q=read_cache(i);q['floor']=c
            la,lm=losses(m,q)
            def flat(L):
                return torch.cat([g.detach().double().ravel() for g in torch.autograd.grad(L,tuple(m.parameters()),retain_graph=True)]).numpy()
            ga,gm=flat(la),flat(lm)
            book.append(dict(seed=seed,i=i,init=before,LA=la.item(),Lm=lm.item(),gA=norm(ga),gm=norm(gm),cos=ga@gm/(norm(ga)*norm(gm))))
        assert before==tr.weight_hash(m)
    w=np.sqrt(sum(a['gA']**2 for a in book)/sum(a['gm']**2 for a in book))
    assert np.isfinite(w) and w>0
    return dict(c=c,lam=w,energy_median=np.median(e),details=book,updates=0,params=sum(v.numel() for v in m.parameters()))
@torch.inference_mode()
def infer(net,heads,variants,jobs,white=False):
    z,d,views=project(jobs)
    raw=np.stack([y for y,K in jobs])
    ans=dict(raw=raw,Wjoint=np.stack([mn.joint(y,K) for y,K in jobs]))
    signed=[]
    for sign in (1,-1):
        y=sign*z
        c,u=stages(net,y)
        def old(t):
            return np.vstack([heads(y[i:i+96],t[i:i+96],np.full(len(y[i:i+96]),LEVEL),d[i:i+96]).astype('f4') for i in range(0,len(y),96)])
        pred=dict(MC=c,M=old(u),CC=old(c))
        args=[torch.from_numpy(v) for v in input_args(y,c,d)]
        for k,head in variants.items():pred[k]=launch(head,args).numpy()
        if white:
            assert np.all(d==1) and np.array_equal(u,pred['M'])
            for k in ['CC',*variants]:assert np.array_equal(c,pred[k]),k
        signed.append(pred)
    for k in signed[0]:
        a=.5*(signed[0][k].astype(float)-signed[1][k])
        blocks=a.reshape(len(jobs),-1,2048)
        ans[k]=np.stack([roll(v,w) for v,w in zip(blocks,views,strict=True)])
        assert ans[k].shape==raw.shape and np.isfinite(ans[k]).all()
    if white:
        for k in ['CC',*variants]:assert np.array_equal(ans[k],ans['MC'])
    return ans,len(z)*2
