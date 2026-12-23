"""Fixed development panel, Stage A inputs and both unaltered readers. No teacher calls."""
from fit import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
groups={
 'old':[('D','fix'),('L','fix'),('W','fix'),('M','fix')],
 'high':[('HF',s) for s in ['fix','0','5']],
 'more':[('HF','10'),('HF','15'),('REAL','fix')],
 'side':[(z,'fix') for z in ('COMB','PINK','LF')]}
def score(task):
    p,arr=task
    return m.one((p,arr,False))[::2]
@torch.inference_mode()
def evaluate(part):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parent=m.check()
    ids=[p['id'] for p in parent]
    f=dest/'fit'
    meta=m.read(f/'OK.json')
    assert meta['seeds']==seeds and meta['gate']==ex.gamma and meta['old_batches_equal']==512
    for q,h in meta['files'].items():assert m.sha(f/q)==h
    ckfile=f/'weights_0512.pt'
    wh=m.sha(ckfile)
    assert wh==meta['checkpoints'][-1]['sha256']
    ck=torch.load(ckfile,map_location='cpu',weights_only=True)
    assert ck['step']==512 and ck['seen']==6144
    models={}
    for k,v in ck['heads'].items():
        h=Head().eval()
        h.load_state_dict(v);models[k]=h
        assert weight_hash(h)==meta['checkpoints'][-1]['hashes'][k]
    assert len(models)==12
    clean=np.load(m.src/'waves_D_0.npz')['clean']
    assert digest(clean)==m.read(m.src/'manifest.json')['clean']
    dst=dest/part
    rep=int(part[-1])
    cases=groups[part[:-1]]
    log=[];hashes={};fits=0;checked=0;tick=time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for n,l in cases:
            home=m.out/(('ID' if n in ['D','L','M','W'] else n)+str(rep))
            old=m.read(home/'OK.json')
            file=home/(n+'_'+l+'.npz')
            for p in [file,home/'metrics.csv']:
                assert m.sha(p)==old['files'][p.name]
                hashes[home.name+'/'+p.name]=m.sha(p)
            hist={(r['id'],r['reader']):r for r in m.rows(home/'metrics.csv') if
                r['noise']==n and r['level']==l and r['method']=='P1'}
            assert len(hist)==256
            z=np.load(file);y,p1,s,d=[z[k] for k in ['raw','P1','sigma','d']]
            assert np.allclose(d,ex.lib[n],rtol=1e-12,atol=1e-12)
            ds=np.tile(d,(64,1))
            g=ex.gate(ds)
            valid=(s>=ex.SIGMA_MIN)&(s<=ex.SIGMA_MAX)
            yt,pt,st,dt,gt=map(tensor,(y,p1,s,ds,g))
            preds={}
            for k,h in models.items():
                v=h(yt,pt,st,dt if k[1]=='S' else torch.ones_like(dt),gt).numpy()
                v[~valid]=y[~valid]
                assert np.isfinite(v).all()
                if n=='W':assert np.array_equal(v,p1)
                preds[k]=v
            np.savez_compressed(dst/file.name,ids=np.array(ids),**preds)
            jobs=[(p,dict(clean=clean[j],P1=p1[j],**{k:v[j] for k,v in preds.items()})) for j,p in enumerate(parent)]
            for j,(rr,count) in enumerate(pool.map(score,jobs)):
                fits+=count
                pid=ids[j]
                for r in ['R00','R11']:
                    oldrow=hist[pid,r]
                    for fld in ['mse','frf','hits','extras','f1','near_pairs_both','weak_hit']:
                        assert abs(rr['P1'][r][fld]-float(oldrow[fld]))<1e-10,(n,l,j,fld)
                    checked+=1
                    for k in models:
                        log.append(dict(id=pid,st=parent[j]['stratum'],rep=rep,reader=r,noise=n,level=l,
                          method=k[:2],init=int(k[2]),seed=seeds[int(k[2])],sigma=s[j],g=g[j],
                          route=oldrow['route'],**rr[k][r]))
            print(part,file.name,'nfits',fits,'seconds',round(time.time()-tick,1),flush=True)
    assert len(log)==len(cases)*64*12*2
    m.table(dst/'metrics.csv',log)
    m.done(dst,weights=wh,inputs=hashes,teacher_nfe=0,head_nfe=len(log)//2,reader_check=checked,
           nfits=fits,rows=len(log),cases=cases,code=m.sha(folder/'evaluate.py'))
if __name__=='__main__':evaluate(sys.argv[1])
