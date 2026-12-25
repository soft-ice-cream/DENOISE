"""Fixed 2x2 pilot. Cache generation has no optimizer, checkpoint replay performs no updates."""
from mfmodel import *
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import pandas as pd
def finite(state):
    if torch.is_tensor(state):assert torch.isfinite(state).all()
    if isinstance(state,dict):
        for v in state.values():finite(v)
    if isinstance(state,(list,tuple)):
        for v in state:finite(v)
def identical(a,b):
    if torch.is_tensor(a):
        assert torch.equal(a,b)
    elif isinstance(a,(list,tuple)):
        for x,y in zip(a,b,strict=True):identical(x,y)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:identical(a[k],b[k])
    else:assert a==b
def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.99),weight_decay=0.)
def order_for(seed):
    rng=np.random.default_rng([294005,seed])
    return np.concatenate([rng.permutation(256) for i in range(2)]).tolist()
def restore(path):
    k=torch.load(path,map_location='cpu',weights_only=True)
    finite(k)
    assert k['step'] in (256,512) and k['seen']==k['step']*384
    assert k['teacher']==ps.teacher and k['order']==order_for(k['seed'])
    m=tr.Head();m.load_state_dict(k['state'],strict=True)
    assert k['model_hash']==tr.weight_hash(m)
    opt=optimizer(m);opt.load_state_dict(k['optimizer'])
    identical(opt.state_dict(),k['optimizer'])
    assert len(opt.state)==len(list(m.parameters())) and {int(t['step']) for t in opt.state.values()}=={k['step']}
    return m,k
def train_one(a):
    cpu();torch.set_num_interop_threads(1)
    arm,idx,dest,cal,cache_id=a
    torch.use_deterministic_algorithms(True)
    start=time.time();seed=SEEDS[idx]
    tag=arm+str(idx);out=dest/tag;out.mkdir()
    seq=order_for(seed)
    m=init(seed);m.train();initial=tr.weight_hash(m)
    assert {q['init'] for q in cal['details'] if q['seed']==seed}=={initial}
    opt=optimizer(m);lam=cal['lam'] if arm=='B' else 0.
    results=[];events=[]
    for step,i in enumerate(seq,1):
        q=read_cache(i);q['floor']=cal['c']
        opt.zero_grad(set_to_none=True)
        la,lm=losses(m,q)
        loss=la+lam*lm if lam else la
        loss.backward()
        assert all(v.grad is not None for v in m.parameters())
        g=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
        opt.step()
        row=dict(arm=arm,seed=seed,step=step,parent_index=i,seen=384*step,
             cache=cache_id[i],LA=la.item(),Lm=lm.item(),loss=loss.item(),grad=g,clipped=int(g>1),lr=opt.param_groups[0]['lr'])
        assert np.isfinite([row[k] for k in ('LA','Lm','loss','grad')]).all()
        results.append(row)
        if step%64==0:print(tag,step,'LA Lm',row['LA'],row['Lm'],'elapsed',round(time.time()-start,1),flush=True)
        if step in (256,512):
            name=out/f'weights_{step:04d}.pt'
            saved=dict(arm=arm,seed=seed,step=step,c=cal['c'],lam=lam,seen=step*384,teacher=ps.teacher,
                initial=initial,model_hash=tr.weight_hash(m),state=m.state_dict(),optimizer=opt.state_dict(),order=seq,
                torch_rng=torch.get_rng_state(),cache_manifest=sha(dest/'cache.json'),calibration=sha(ROOT/'mfpre/calibration.json'))
            assert not name.exists()
            torch.save(saved,name)
            audit,k=restore(name);identical(saved,k)
            torch.set_rng_state(k['torch_rng'])
            events.append(dict(file=name.relative_to(dest).as_posix(),seed=seed,arm=arm,step=step,seen=step*384,sha256=sha(name),
                initial=initial,weights=tr.weight_hash(audit),resume_verified=True))
    pd.DataFrame(results).to_csv(out/'updates.csv',index=False)
    return dict(arm=arm,seed=seed,events=events,clip_rate=float(np.mean([a['clipped'] for a in results])),
        seconds=time.time()-start,first=[results[0][k] for k in ('LA','Lm')])
def main():
    dest=ROOT/sys.argv[1];t=time.time()
    pre=ROOT/'mfpre';ref=check(pre);cal=read(pre/'calibration.json')
    assert ref['updates']==0 and ref['c']==cal['c'] and ref['lam']==cal['lam']
    meta=read(pre/'sources.json')
    for r in meta:
        j=r['index'];assert sha(TEMP/f'{j:03d}.npz')==r['cache_sha'] and read(TEMP/f'{j:03d}.json')==r
    assert len(meta)==CAL_N
    meta+=make_cache(CAL_N,256)
    assert len(set(a['clean'] for a in meta))==256 and len(set(a['force'] for a in meta))==32
    assert len({b['noise'] for a in meta for b in a['inputs']})==4096
    assert sum(a['db']==5 for a in meta)==128
    for a in meta:
        z=read_cache(a['index'],True)
        assert all(torch.isfinite(q).all() for q in z.values())
        assert float(z['g'].min())>0
    dump(dest/'cache.json',meta)
    hashes=[v['cache_sha'] for v in meta]
    print('no updates yet, verified',len(hashes),'parents',time.time()-t,flush=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        results=list(pool.map(train_one,[(u,i,dest,cal,hashes) for u,i in product('AB',range(2))]))
    for j in range(2):
        a,b=[pd.read_csv(dest/(u+str(j))/'updates.csv') for u in 'AB']
        assert a[['step','seed','cache','parent_index']].equals(b[['step','seed','cache','parent_index']])
        assert results[j]['first']==results[j+2]['first']
    events=sum([a['events'] for a in results],[])
    assert len(set(e['weights'] for e in events))==8
    pd.DataFrame(events).to_csv(dest/'checkpoints.csv',index=False)
    seal(dest,BASE_FILES+['mftrain.py'],pre=sha(pre/'OK.json'),updates=2048,parents=256,
          teacher_forwards=sum(a['nfe'] for a in meta[CAL_N:]),cache_forwards=sum(a['nfe'] for a in meta),
          seconds=time.time()-t,results=results,steps_per_arm=512,partial_restores=0,training_selection=False)
    print('training verified',check(dest)['updates'],time.time()-t)
if __name__=='__main__':main()
