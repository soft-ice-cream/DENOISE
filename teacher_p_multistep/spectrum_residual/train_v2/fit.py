"""Two training laws, three paired initializations, two equal-capacity heads per arm."""
import os,sys,copy,time
from pathlib import Path
import numpy as np
import torch
import train as t
import modal as m
import experiment as ex
from train import ROOT,Head,weight_hash,digest
folder=Path(__file__).resolve().parent
dest=folder/'artifacts'
seeds=[ROOT+i for i in range(3)]
methods=['AS','AF','BS','BF']
def tensor(a):return torch.as_tensor(a,dtype=torch.float32)
def train_pair(part):
    dst=dest/part
    os.chdir(folder.parents[2])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not (dst/'weights_0512.pt').exists()
    parents=m.check()
    man=m.read(m.ref/'training_manifest.json')
    for f,h in man['source'].items():assert m.sha(m.base/f)==h
    assert m.sha(m.base/'templates.json')==man['templates']
    oldlog=m.rows(m.ref/'training.csv')
    torch.manual_seed(ROOT)
    teacher=t.load_model('cpu')
    assert weight_hash(teacher)==man['teacher_sha']
    X=np.load(dst/'verified.npy')
    ps=m.read(m.ref/'train_parents.json')
    assert all(digest(x)==p['clean'] for x,p in zip(X,ps,strict=True))
    assert len(ps)==512 and digest(X)==man['train_clean']
    for k in ['id','geometry','clean']:
        assert not {p[k] for p in ps}.intersection({p[k] for p in parents})
    assert [p['id'] for p in ps]==[p['id'] for p in m.read(m.ref/'train_parents.json')]
    models={};init={}
    for i,seed in enumerate(seeds):
        torch.manual_seed(seed)
        proto=Head()
        init[i]=weight_hash(proto)
        for method in methods:models[method+str(i)]=copy.deepcopy(proto)
    assert len(set(init.values()))==3
    opt={k:torch.optim.AdamW(h.parameters(),lr=.002,betas=(.9,.99),weight_decay=0.) for k,h in models.items()}
    sample,amp,shape,noise=[np.random.default_rng([ROOT,30,i]) for i in range(4)]
    repl=np.random.default_rng([ROOT,110])
    ids=np.concatenate([sample.permutation(len(X)) for _ in range(12)]).reshape(512,12)
    rows=[];saved=[];changes=[];t0=time.time()
    S=t.shapes()
    for step,ind in enumerate(ids,1):
        x=X[ind]
        s=np.exp(amp.uniform(np.log(.02),np.log(.14),12)).astype('f4')
        weights=np.vstack((np.tile(np.eye(3)[1:,:],(3,1)),shape.dirichlet(np.ones(3),6)))
        shape.shuffle(weights)
        e=noise.standard_normal(x.shape)
        da=weights@S
        db=da.copy()
        loc=np.sort(repl.choice(np.flatnonzero(weights[:,0]>0),3,replace=False))
        beta=repl.uniform(.5,1.5,(3,1))
        db[loc]=ex.norm(ex.B[None,:]**beta)
        assert abs(ex.avg(db)-1).max()<1e-12 and np.min(db)>0
        ya=(x+s[:,None]*t.color(e,da)).astype('f4')
        yb=(x+s[:,None]*t.color(e,db)).astype('f4')
        assert digest(ya)==oldlog[step-1]['batch_sha'],step
        assert np.array_equal(np.flatnonzero(np.any(ya!=yb,axis=1)),loc)
        pa=teacher.predict(ya,s)
        pb=pa.copy()
        pb[loc]=teacher.predict(yb[loc],s[loc])
        ga,gb=ex.gate(da),ex.gate(db)
        rec=dict(step=step,A=digest(ya),B=digest(yb),sigma=digest(s),eps=digest(e),idx='|'.join(map(str,ind)),
                 original_P1=digest(pa),expanded_P1=digest(pb))
        for j in range(12):
            changes.append(dict(step=step,slot=j,parent=ps[ind[j]]['id'],sigma=s[j],beta=(beta[np.flatnonzero(loc==j)[0],0] if j in loc else ''),
              wa=weights[j,0],d=weights[j,1],l=weights[j,2],gA=ga[j],gB=gb[j],trace_per_dim=ex.avg(db[j])))
        for arm,y,p,d,g in [('A',ya,pa,da,ga),('B',yb,pb,db,gb)]:
            yt,pt,st,dt,gt,xt=map(tensor,(y,p,s,d,g,x))
            rec[arm+'_p1_loss']=float(np.mean(((p-x)/s[:,None])**2))
            for k,h in models.items():
                if k[0]!=arm:continue
                opt[k].zero_grad(set_to_none=True)
                pred=h(yt,pt,st,dt if k[1]=='S' else torch.ones_like(dt),gt)
                if step==1:assert torch.equal(pred,pt) and weight_hash(h)==init[int(k[2])]
                loss=(((pred-xt)/st[:,None])**2).mean()
                assert torch.isfinite(loss)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
                opt[k].step()
                rec[k]=float(loss.detach());rec[k+'_grad']=float(norm)
        rows.append(rec)
        if step%32==0:print(step,round(time.time()-t0,1),rec['AS0'],rec['BS0'],flush=True)
        if step in (256,512):
            f=dst/f'weights_{step:04d}.pt'
            state=dict(step=step,seeds=seeds,seen=step*12,teacher=man['teacher_sha'],gate=float(ex.gamma),
               heads={k:h.state_dict() for k,h in models.items()},optim={k:v.state_dict() for k,v in opt.items()},
               rng=[r.bit_generator.state for r in [sample,amp,shape,noise,repl]],torch_rng=torch.get_rng_state(),order=ids.tolist())
            torch.save(state,f)
            ck=torch.load(f,map_location='cpu',weights_only=True)
            for k,h in models.items():
                r=Head()
                r.load_state_dict(ck['heads'][k])
                assert weight_hash(r)==weight_hash(h) and torch.equal(r(yt,pt,st,torch.ones_like(dt),torch.zeros_like(gt)),pt)
                assert all(torch.isfinite(v).all() for v in r.parameters())
                for u in ck['optim'][k]['state'].values():
                    assert u['step'].item()==step and all(torch.isfinite(v).all() for v in u.values())
            saved.append(dict(path=f.name,sha256=m.sha(f),step=step,seen=step*12,hashes={k:weight_hash(h) for k,h in models.items()}))
            m.table(dst/'training.csv',rows);m.table(dst/'design.csv',changes)
    assert weight_hash(teacher)==man['teacher_sha'] and all(z.grad is None for z in teacher.parameters())
    m.done(dst,teacher=man['teacher_sha'],teacher_assets=man['teacher_assets'],teacher_nfe=7680,gate=float(ex.gamma),
          parameters=sum(p.numel() for p in h.parameters()),seeds=seeds,init=init,checkpoints=saved,source={p.name:m.sha(p) for p in [
           folder/'fit.py',folder/'prepare.py',folder/'PROTOCOL.md',m.here/'experiment.py',m.base/'train.py',m.base/'mechanical.py',m.base/'templates.json',
           m.ref/'training.csv',m.ref/'train_parents.json',m.src/'test_parents.json']},
          data_seed=ROOT,clean=digest(X),old_batches_equal=len(rows),replaced=1536,torch=torch.__version__,numpy=np.__version__)
if __name__=='__main__':train_pair(sys.argv[1])
