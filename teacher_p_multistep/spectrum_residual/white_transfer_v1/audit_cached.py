"""Post-run QC using cached samples only. No teacher evaluations or new estimators."""
import sys,numpy as np
from pathlib import Path
import modal as m
from transfer import filt,rat
root=Path(__file__).resolve().parent/'artifacts';dst=root/sys.argv[1]
p=m.check()
def checked(f):
    assert m.sha(f)==m.read(f.parent/'OK.json')['files'][f.name]
    return np.load(f)
train=m.base/'train_v2'/'artifacts'/'fit'/'verified.npy'
assert m.sha(train)==m.read(root/'vD0'/'OK.json')['train']
X=np.load(train).astype(float)
clean=np.load(m.src/'waves_D_0.npz')['clean'].astype(float)
u,s,v=np.linalg.svd(X,full_matrices=False)
rank=int((s>s.max()*max(X.shape)*np.finfo(float).eps).sum())
v=v[:rank]
floor=(((clean-(clean@v.T)@v)**2).mean(1))
qc=dict(rank=rank,projection_floor_mean=floor.mean(),projection_floor_median=np.median(floor),
        projection_floor_max=floor.max(),clean_power=np.mean(clean**2),linear=[],white=[])
for n in ['W','D','L','HF','COMB']:
    for rep in '01':
        tag=n+rep;dst0=root/('v'+tag)
        ref=m.out/(('ID' if n in ['W','D','L'] else n)+rep)
        z=checked(ref/(n+'_fix.npz'))
        a=checked(root/tag/'outputs.npz')
        lin=checked(dst0/'linear.npz')['LMMSE']
        y=z['raw'].astype(float)
        if n=='W':
            assert np.array_equal(a['J'],a['Langevin'])
            dif=(z['P1'].astype(float)-a['J'])
            mes={(q['id'],q['model']):q for q in m.rows(dst0/'metrics.csv') if q['reader']=='R00'}
            mismatch=[q['id'] for q in p if mes[q['id'],'J']['f1']!=mes[q['id'],'P1']['f1']]
            qc['white'].append(dict(tag=tag,cached_max=abs(dif).max(),cached_rms=np.sqrt((dif**2).mean()),reader_changes=mismatch))
        if rep=='0':
            rt=np.sqrt(z['d'])*float(z['sigma'][0])
            U,S,V=np.linalg.svd(filt(X,1/rt),full_matrices=False)
            whole=filt(((filt(y,1/rt)@V.T)*(S**2/(len(X)+S**2)))@V,rt)
            err=rat(whole-lin,lin)
            assert err.max()<1e-6
        losses=np.mean((clean-lin)**2,1)
        assert np.all(losses>=floor-1e-9)
        qc['linear'].append(dict(tag=tag,svd_max_relative=err.max() if rep=='0' else None,
              mse_mean=losses.mean(),mse_median=np.median(losses),top4_share=sum(np.sort(losses)[-4:])/sum(losses)))
summary=root/'summary'
for file,digest in m.read(summary/'OK.json')['files'].items():assert m.sha(summary/file)==digest
qc['matched']=[q for q in m.rows(summary/'pairs.csv') if q['noise']=='DL' and q['metric'] in ['weak_hit','near_pairs_both','hits','recall'] and q['reference']=='P1' and q['reader']=='R00']
m.save(dst/'qc.json',qc)
m.done(dst,ok=True,nfe=0)
print('Finished QC')
