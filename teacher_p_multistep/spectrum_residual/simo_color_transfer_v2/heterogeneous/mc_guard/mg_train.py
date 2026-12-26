"""One fallback on a documented P0 point failure, with a paired stream on CPU."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import time
from collections import Counter
import torch
from mftrain import identical,finite
import qe_core as q
from mg_head import Calibrated
from mg_io import *

SCHEDULE_SEED=296011
LABELS=('0','0','5','5','10','20','30','Probe30')
def schedule():
    perm=np.random.default_rng(SCHEDULE_SEED).permutation(256).tolist()
    plan=[(i,LABELS[(j+ep*4)%8]) for ep in (0,1) for j,i in enumerate(perm)]
    assert len(set(plan))==512 and set(perm)==set(range(256))
    assert Counter(t for i,t in plan)=={'0':128,'5':128,'10':64,'20':64,'30':64,'Probe30':64}
    return plan

def setup_worker():
    global NET,SRC
    NET,SRC=q.models()
    q.modelcheck(NET,SRC)

@torch.inference_mode()
def prepare(item):
    i,label=item
    x,_,_,J,meta=q.mm.train_case(i)
    assert 80400<=meta['group']<80432 and meta['uid']==80400*8+i
    assert len(J)==16 and x.shape==(4,2,3,2048)
    yref=np.vstack([x.reshape(8,3,2048)]*2)
    probe=label=='Probe30'
    db=30 if probe else int(label)
    a=10.**((meta['db']-db)/20.)
    jobs=[(t if probe else t+(y-t)*a,K*a*a) for t,(y,K) in zip(yref,J,strict=True)]
    z,d,views=q.mm.project(jobs)
    target=np.vstack([.03*(T@t) for t,w in zip(yref,views,strict=True) for T,L,b in w])
    assert z.shape==target.shape==(192,2048)
    if probe:assert np.array_equal(z,target)
    both=np.vstack([z,-z])
    c=q.odd_teacher(NET,both)
    args=q.mm.input_args(both,c,np.vstack([d,d]))
    k=dict(zip(('z','mc','s','d','g'),args,strict=True))
    k['clean']=np.vstack([target,-target]).astype('f4')
    # Inverse check independent of the network. One sample for each sign/replicate.
    for j in (0,8,15):
        recon=q.roll(target[12*j:12*j+12],views[j])
        assert np.linalg.norm(recon-yref[j])<1.e-6*np.linalg.norm(yref[j])
    q.modelcheck(NET,SRC)
    info=dict(index=i,cell=meta['cell'],force_group=meta['group'],uid=meta['uid'],label=label,
        original_db=meta['db'],scale=a,inputs=q.ps.digest(np.stack([v for v,K in jobs])),
        spectrum=q.ps.digest(np.stack([K for y,K in jobs])),raw=q.ps.digest(x),
        **{n:q.ps.digest(v) for n,v in k.items()})
    return k,info

def optim(m):return torch.optim.AdamW(m.parameters(),lr=3.e-4,betas=(.9,.99),weight_decay=0.)
def update(m,opt,pack):
    opt.zero_grad(set_to_none=True)
    v=q.mm.launch(m,[pack[n] for n in ('z','mc','s','d','g')])
    err=(v-pack['clean'])/.03
    loss=err.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(mse=loss.item(),gradient=grad.item(),clipped=int(grad.item()>1.),lr=opt.param_groups[0]['lr'])

def snapshot(dest,idx,m,opt,step,plan,source,stream):
    n='Tune'+str(idx)
    name=n+f'/weights_{step:04d}.pt'
    f=dest/name;f.parent.mkdir(exist_ok=True)
    assert not f.exists() and len(stream)==step
    event=dict(arm=n,seed=q.SEEDS[idx],step=step,seen=384*step,source_step=512,source=source,
        teacher=q.ps.teacher,model_hash=q.tr.weight_hash(m),parameters=sum(p.numel() for p in m.parameters()),
        inputs_sha256=hashlib.sha256(json.dumps(stream,sort_keys=True,default=lambda a:a.tolist()).encode()).hexdigest())
    assert event['parameters']==5707
    z=dict(event,state=m.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
        schedule_seed=SCHEDULE_SEED,schedule=plan,next_index=step)
    finite(z)
    torch.save(z,f)
    r=torch.load(f,weights_only=True,map_location='cpu')
    identical(r,z)
    with torch.random.fork_rng(devices=[]):
        fresh=Calibrated()
        fresh.load_state_dict(r['state'],strict=True)
        newopt=optim(fresh);newopt.load_state_dict(r['optimizer'])
        assert q.tr.weight_hash(fresh)==event['model_hash']
        identical(newopt.state_dict(),opt.state_dict())
        for st in newopt.state.values():assert int(st['step'])==step
        torch.set_rng_state(r['torch_rng'])
        assert torch.equal(torch.get_rng_state(),z['torch_rng'])
        assert schedule()==r['schedule']
    return dict(event,path=name,sha256=sha(f),reload_verified=True)

def main(task):
    dest=OUT/task
    checkprev();q.verify();verify_stage('mgcontrol')
    assert verify_stage('mgstats')['needs_head_trial'] and read(OUT/'mgstats/gates.json')['needs_head_trial']
    q.mm.cpu();torch.set_num_interop_threads(1)
    plan=schedule()
    heads=[];opts=[];sources=[]
    for i,seed in enumerate(q.SEEDS):
        a='A'+str(i);path=q.PT/'mftrain'/a/'weights_0512.pt'
        r=torch.load(path,weights_only=True,map_location='cpu')
        assert r['seed']==seed and r['step']==512 and r['teacher']==q.ps.teacher
        torch.manual_seed(seed)
        m=Calibrated()
        m.load_state_dict(r['state'],strict=True)
        assert q.tr.weight_hash(m)==r['model_hash']
        heads.append(m.train());opts.append(optim(m));sources.append(sha(path))
    first=time.monotonic()
    stream=[];losses=[];events=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('spawn'),initializer=setup_worker) as pool:
        for start in range(0,512,8):
            for arr,info in pool.map(prepare,plan[start:start+8]):
                step=len(stream)+1
                assert (info['index'],info['label'])==plan[step-1]
                stream.append(dict(step=step,**info))
                pack={n:torch.from_numpy(v) for n,v in arr.items()}
                for i,(m,opt) in enumerate(zip(heads,opts,strict=True)):
                    losses.append(dict(arm='Tune'+str(i),seed=q.SEEDS[i],step=step,index=info['index'],
                        label=info['label'],physical_sha256=info['inputs'],**update(m,opt,pack)))
                    if step in (256,512):
                        evt=snapshot(dest,i,m,opt,step,plan,sources[i],stream)
                        events.append(evt)
                        print('reloaded',evt,flush=True)
                if step==1 or step%32==0:print('step',step,'seconds',round(time.monotonic()-first,1),flush=True)
    x=write(dest,'stream',stream,False)
    t=write(dest,'trace',losses,False)
    assert x.uid.nunique()==256 and x.force_group.nunique()==32 and x.groupby('index').raw.nunique().eq(1).all()
    assert x.groupby('index').inputs.nunique().eq(2).all()
    assert t.groupby('step').physical_sha256.nunique().eq(1).all() and len(events)==4
    write(dest,'checkpoints',events,False)
    write(dest,'loss_by_cell',t.assign(epoch=1+(t.step-1)//256).groupby(['arm','epoch','label'],as_index=False)[['gradient','clipped','mse']].mean(),False)
    seal(dest,['TUNE_PROTOCOL.md','mg_head.py','mg_train.py'],gates=sha(OUT/'mgstats/OK.json'),updates=1024,
         teacher=q.ps.teacher,teacher_updates=0,training_size=256,nfe=512*384,order_seed=SCHEDULE_SEED,events=events)
if __name__=='__main__':main(sys.argv[1])
