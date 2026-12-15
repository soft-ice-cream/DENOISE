"""Development-only audit. Re-read cached time traces to match original FFT dtype exactly."""
from pathlib import Path
import sys,os,json,hashlib
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import out,sha,read,save,np,freq,base
from score import rd,ac,info_for
root=out.parent/'chain_audit'/'run01'
parents=read(out/'parents.json')
hashes=read(out/'CACHE_SHA.json')
arc=rd.old.arc
original=arc.stable_chains
def capture(roots,name):
    ch=original(roots,name)
    capture.trace=(roots,ch)
    return ch

def fit(h,info,truth):
    capture.trace=None
    fit=ac.detect(h,info)
    poles=fit['poles']
    m,linked,goals,use=rd.score_modes(truth,poles,info['mask'],'full',rd.HISTORICAL_CUT)
    return dict(f1=2*m['hits']/(m['reported']+m['n_eligible']),linked=linked,goals=goals,use=use,
        hits=m['hits'],extras=m['extras'],weak=m['weak_hit'],strong=m['strong_hit'],poles=poles)
def shard(file):
    arc.stable_chains=capture
    dest=root/'local'/file.with_suffix('.json').name
    assert sha(file)==hashes[file.name]
    z=dict(np.load(file))
    hist=read(file.with_suffix('.json'))
    frf=dict(np.load(out/'FRF'/file.name))
    results=[]
    for j,record in enumerate(z['meta']):
        m=json.loads(record)
        assert m['db']=='10' and m['spec'] in ('D-PSD','L-PSD') and m['st']<5
        pid=m['pid'];parent=parents[pid];truth=parent['conditions']['nominal']
        info=info_for(parent['impulse']);mask=info['mask']
        assert np.array_equal(mask,frf['valid'][j])
        H={arm:rd.conform(z[arm][j],info) for arm in ('P4','C','clean')}
        discrepancy=max(np.linalg.norm(H[k]-frf[k][j])/np.linalg.norm(frf[k][j]) for k in H)
        assert discrepancy<1e-6
        res=dict(pid=pid,spec=m['spec'],rep=m['rep'],route=m['C_route'],frf_diff=discrepancy,
                 hybrid=[],traces={},band_energies={},nfits=0)
        bands=np.where(freq<100,1,np.where(freq<160,2,4))
        for arm in ('P4','C'):
            res['band_energies'][arm]=[np.sum(abs(H[arm][mask&(bands==b)]-H['clean'][mask&(bands==b)])**2)/np.sum(abs(H['clean'][mask])**2) for b in (1,2,4)]
        same=np.array_equal(H['P4'],H['C'])
        for code in range(8):
            if code and same:
                ans=res['hybrid'][0]
            else:
                h=np.where((bands&code)>0,H['C'],H['P4'])
                ans=fit(h,info,truth);res['nfits']+=1
            if code in (0,7):
                arm='P4' if code==0 else 'C'
                ref=next(v for v in hist if v['pid']==pid and v['rep']==m['rep'] and v['arm']==arm)
                assert ref['raw_sha']==m['raw_sha'] and abs(ref['f1']-ans['f1'])<1.e-12
                assert [list(i) for i in ans['linked']]==ref['linked'] and ans['use']==ref['reported_ids']
                assert len(ans['poles'])==len(ref['poles'])
                for a,b in zip(ans['poles'],ref['poles']):
                    assert max(abs(a[k]-b[k]) for k in a)<1.e-9
                roots,chains=capture.trace
                assert len(chains)==len(ans['poles'])
                res['traces'][arm]=[roots,chains]
            res['hybrid'].append(ans)
        results.append(res)
    save(dest,results)
    return [file.name,sha(file),sha(file.with_suffix('.json')),sha(out/'FRF'/file.name),sha(dest)]
if __name__=='__main__':
    (root/'local').mkdir(exist_ok=True,parents=True)
    files=sorted((out/'waves').glob('0[12]_*-PSD_10_*.npz'));assert len(files)==8
    print('Replaying',len(files),'shards',flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        digests=list(pool.map(shard,files))
    src=[Path(m.__file__) for m in (rd,ac,rd.old,arc)]+[out/k for k in ['FLIPS.csv','PAIRED_HITS.csv','parents.json','CACHE_SHA.json','PRIMARY.csv']]
    save(root/'INPUTS.json',dict(sources={f.name:sha(f) for f in src},shards=digests,cut=rd.HISTORICAL_CUT))
    print('Matched archived endpoints.')
