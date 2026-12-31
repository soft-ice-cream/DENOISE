"""Local group workers. Intermediate metrics only, outside Git."""
import sys,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import eth_ref_check as ref
from eth_score import panel
from eth_models import Models

CACHE=Path(os.environ['ETH_WORK']).resolve()
assert not CACHE.is_relative_to(ref.ROOT)
MODELS=None

def preflight():
    inv=ref.read(ref.RES/'invariants_eth.json')
    assert inv['passed'] and all(z['passed'] for z in inv['seeds'].values())
    for f in ('eth_invariants.py','eth_models.py','results/ref_modal_audit.json'):
        assert ref.sha(ref.OUT/f)==inv['sha256'][Path(f).name]

def task(job):
    global MODELS
    stage,i=job
    then=time.perf_counter()
    if MODELS is None:MODELS=Models()
    ref.CALLS.clear()
    MODELS.count.clear()
    x,q,tail,_=ref.group(i)
    rows=[];tele=[];noise=[]
    with (ref.RES/'hit_segmentation.csv').open() as stream:
        events=[r for r in ref.csv.DictReader(stream) if int(r['test'])==i]
    for offset in range(len(x)-7):
        raw=x[offset:offset+8]
        if stage=='native':
            s=np.broadcast_to(ref.ambient(q),(8,6,1025))
            v,g=panel(MODELS,i,stage,raw,s,raw)
            rows.extend(dict(r,offset=offset,db=0,spectrum='native') for r in v)
            if offset==0:
                for m in range(8):
                    for c,letter in enumerate('ABCDEF'):
                        tele.append(dict(test=i,event=m+1,channel=letter,drive=(c%2==(i-1)%2),
                            snr=float(events[m]['snr_obs_db_'+letter]),gamma=g[m,c],
                            quiet=np.std(q[c]),tail=tail[m,c]))
        else:
            from eth_noise import expose
            for sp in ('W','Mx','HetColor'):
                for db in (5,10):
                    if offset and (db!=5 or sp!='HetColor'):continue
                    obs,s,log=expose(raw,i,offset,sp,db)
                    v,g=panel(MODELS,i,stage,obs,s,raw)
                    rows.extend(dict(r,offset=offset,db=db,spectrum=sp) for r in v)
                    noise.append(log)
    result=dict(rows=rows,tele=tele,noise=noise,counts=MODELS.count+ref.CALLS,
                code={name:ref.sha(ref.OUT/name) for name in ['eth_run.py','eth_score.py',
                'eth_models.py','eth_ref_check.py']+(['eth_noise.py'] if stage=='stress' else [])})
    ref.save(CACHE/f'{stage}_{i}.json',result)
    print(stage,i,len(rows),round(time.perf_counter()-then,1),flush=True)

if __name__=='__main__':
    preflight()
    stage=sys.argv[1]
    assert stage in ('native','stress')
    CACHE.mkdir(exist_ok=True,parents=True)
    if stage=='stress':
        assert all((CACHE/f'native_{i}.json').is_file() for i in range(1,33))
        assert all((ref.RES/n).is_file() for n in ('eth_native.csv','eth_native_gamma.json'))
    jobs=[(stage,i) for i in range(1,33) if not (CACHE/f'{stage}_{i}.json').exists()]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(task,jobs))
