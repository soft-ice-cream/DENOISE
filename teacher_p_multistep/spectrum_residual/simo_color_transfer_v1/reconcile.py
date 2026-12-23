"""Recheck the published archives without depending on ephemeral Actions cache."""
from assemble import *
import io
def main():
    d=out/'training'
    path=out/'provenance'
    ps=read(path/'parents.json')
    check_ids(ps,history())
    obs=rows(path/'views.csv')
    assert len(ps)==1024 and len(obs)==len({t['obs'] for t in obs})==4096
    assert {p['id'] for p in ps}=={r['id'] for r in obs}
    assert {p['id'] for p in ps}=={r['id'] for r in obs if r['view']=='3'}
    sources=read(path/'train_archives.json');fitted=read(path/'fit_archives.json')
    inputs={};saved={};seeds=set();summary=[];base=None;nfe=0
    for t,a in sources.items():
        h=path/(t+'_manifest.json')
        assert sha(h)==a['manifest']
        info=read(h)
        assert info['source']==save_source() and info['teacher']==TEACHER
        assert info['nfe']==1408 and info['seed']==273111 and info['split']==273101
        assert all(f'view{j}.npz' in info['files'] for j in range(4))
        inputs[t]=a['manifest']
        nfe+=info['nfe']
    assert len(inputs)==8 and nfe==11264
    logs=rows(path/'checkpoints.csv')
    assert len(logs)==10
    for arm in ARMS:
        h=out/arm/'OK.json'
        saved[arm]=sha(h)
        assert saved[arm]==fitted[arm]['manifest']
        trace=rows(out/arm/'training.csv')
        ids=[(int(o['step']),o['indices'],o['batch'],o['lr']) for o in trace]
        if base is None:base=ids
        assert ids==base and len(trace)==1024
        for step in (512,1024):
            net,info=load_head(arm,step)
            pick,=[r for r in logs if r['arm']==arm and int(r['step'])==step]
            pt=root/pick['file']
            assert info['shards']==inputs and sha(pt)==pick['sha256'] and pick['model']==train.weight_hash(net)
            obj=torch.load(pt,map_location='cpu',weights_only=True)
            assert obj['seed']==273114 and obj['order_seed']==273115 and obj['step']==step
            assert obj['shards']==inputs and obj['order'].shape==(1024,16)
            assert sha_bytes(obj['order'].numpy())==info['order_sha']
            assert all(sha_bytes(ix.numpy())==r[1] for ix,r in zip(obj['order'],ids))
            assert all(t.isfinite().all() for t in obj['model'].values())
            assert len(obj['optimizer']['state'])==len(list(net.parameters()))
            for v in obj['optimizer']['state'].values():
                assert v['step']==step and all(bool(torch.isfinite(t).all()) for t in v.values())
            if arm!='R':seeds.add(info['init'])
        mean=lambda name:float(np.mean([float(s[name]) for s in trace[-128:]]))
        summary.append(dict(arm=arm,base=mean('base'),loss=mean('loss'),normalized_mse=mean('nm'),
               grad_norm=mean('grad'),clip_fraction=np.mean([float(t['grad'])>1 for t in trace])))
    assert len(seeds)==1
    for k in ('checkpoints.csv','views.csv','parents.json'):shutil.copyfile(path/k,d/k)
    tab(d/'training_summary.csv',summary)
    print(summary,flush=True)
    write_ok(d,teacher=TEACHER,nfe=nfe,fit=saved,shards=inputs,total_updates=5120,white_updates=0,checked_batches=1024,
        same_initial=list(seeds),code=sha(root/'reconcile.py'),spec=sha(root/'FIT.md'),
        archives={k:sha(path/k) for k in ('fit_archives.json','train_archives.json')})
if __name__=='__main__':main()
