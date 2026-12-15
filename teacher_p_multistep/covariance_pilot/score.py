from core import *
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
ph,rd,ac,data=physics()
@lru_cache(None)
def info_for(imp):
    force=ac.force_options(4.,imp)['true']
    return ac.prepare(force['main'],force['pre'],4.,N,0.)
def score(parent,clean,waves,key):
    truth=parent['conditions']['nominal']
    info=info_for(parent['impulse'])
    mask=info['mask']
    assert info['reason']=='ok'
    h0=rd.conform(clean,info)
    fd=np.array(truth['fd_hz'])
    window=abs(freq[None]-fd[:,None])<=3
    off=mask&~window.any(axis=0)&(freq>=160)
    results=[];cache={}
    for arm,x in waves.items():
        sig=sha(x)
        if sig in cache:
            results.append(dict(cache[sig],arm=arm));continue
        h=rd.conform(x,info)
        fit=ac.detect(h,info)
        m,linked,goals,use=rd.score_modes(truth,fit['poles'],mask,'full',rd.HISTORICAL_CUT)
        assert m['n_eligible']>0 and fit['status']=='ok'
        e=x.astype(float)-clean
        H=h-h0
        summary=dict(**key,arm=arm,**m,f1=2*m['hits']/(m['reported']+m['n_eligible']),recall=m['hits']/m['n_eligible'],
            frf=rel(h[mask],h0[mask]),frf_abs=np.linalg.norm(H[mask]),mse=rms(e)**2,wave_rel=rms(e)/rms(clean),snr_out=20*np.log10(rms(clean)/rms(e)) if np.any(e) else None,
            early=rms(e[:64])**2,mid=rms(e[64:-64])**2,tail=rms(e[-64:])**2,
            hf_off=rms(H[off]) if off.any() else None,mask_lines=int(mask.sum()),truth_ids=goals,reported_ids=use,linked=linked,poles=fit['poles'])
        for lo,hi in [(0,10),(10,100),(100,160),(160,221),(10,221)]:
            k=(freq>=lo)&(freq<hi)
            summary[f'wave_{lo}_{hi}']=rms(ft(e)[k])**2
            k=k&mask
            if k.any():summary[f'frf_{lo}_{hi}']=rel(h[k],h0[k])
        summary['local']={}
        for i in goals:
            k=mask&window[i]
            summary['local'][str(i)]=[rel(h[k],h0[k]),abs(h[k]).max()/abs(h0[k]).max(),bool((window[:,k].sum(0)>1).any())]
        cache[sig]=summary
        results.append(summary)
    return results
def replay():
    parents={p['id']:p for p in read(old/'STRUCTURES.json')}
    records=read(old/'RECORDS.json')
    clean=np.load(old/'TRUTH.npz')['clean']
    rows=[]
    for path in sorted(out.glob('replay_*.npz')):
        pack=dict(np.load(path))
        for k,i in enumerate(pack['ids']):
            r=records[i]
            p=parents[r['parent']]
            rows.extend(score(p,clean[i],{a:pack[a][k] for a in ['raw','P1','P4']},dict(id=r['id'],snr=r['snr'],spec=r['condition'].split('_')[0])))
    key={(r['id'],r['arm']):r for r in rows}
    errors=[]
    with (old/'scores/PARENT_CONDITION_METHOD.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            q=key.get((r['id'],{'raw':'raw','latest':'P1'}.get(r['arm'])))
            if q and r['scope']=='full' and r['policy']=='historical':
                errors.append([abs(q['frf']-float(r['frf_relative_l2'])),abs(q['hits']-int(r['hits'])),abs(q['extras']-int(r['extras']))])
    print('replay',len(rows),len(errors),np.max(errors,axis=0))
    save(out/'REPLAY.json',dict(errors=errors,rows=rows))
    assert len(rows)==360 and len(errors)==240 and np.max(errors)<1e-5
    save(out/'REPLAY_PASS.json',dict(cut=rd.HISTORICAL_CUT))
def shard(path):
    target=path.with_suffix('.json')
    if target.exists():return
    a=dict(np.load(path))
    rows=[]
    for i,line in enumerate(a['meta']):
        meta=json.loads(line);parent=parents[meta['pid']]
        row=score(parent,a['clean'][i],{arm:a[arm][i] for arm in a['arms']},meta)
        rows.extend(row)
    save(target,rows)
def init():
    global parents
    parents=read(out/'parents.json')
if __name__=='__main__':
    if sys.argv[1]=='replay':replay()
    else:
        with ProcessPoolExecutor(max_workers=9,initializer=init) as ex:
            while True:
                paths=sorted(p for p in (out/'waves').glob('*.npz') if not p.with_suffix('.json').exists())
                if paths:
                    print('scoring',len(paths),time.ctime())
                    list(ex.map(shard,paths))
                elif (out/'GPU_DONE.json').exists() or (out/'GPU_ERROR.json').exists() or sys.argv[1]=='once':break
                else:time.sleep(25)
