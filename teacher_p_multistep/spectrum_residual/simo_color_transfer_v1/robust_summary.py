"""Paired robustness and negative controls. No operation on model state."""
from crio import *
from choose import pool
from compare import paired,COLUMNS
def collect():
    d=out/'robustness'
    verify(out/'selection')
    candidate=read(out/'selection'/'chosen.json')['candidate']
    v0=verify(out/'training');old=read(out/'training'/'parents.json')
    for path in [out/f'V{i:02d}' for i in range(8)]+[out/f'C{i:02d}' for i in range(16)]:
        old+=read(path/'parents.json')
    COLUMNS.append('nullwin')
    methods=['raw','P1','U','BS','Wiener','CE4',candidate]
    ps=[];inputs=[];logs=[];skip=[];checks={};nfe=0
    for i in range(8):
        t=f'X{i:02d}';p=out/t
        q=verify(p)
        assert q['source']==source('phaseB.md','physical.py','views.py','stress.md','stress.py','panel.py','confirm.py','calibrator.py','assemble.py')
        assert q['teacher']==TEACHER and q['fit']==v0['fit'] and q['selection']==sha(out/'selection'/'OK.json') and q['chosen']==candidate
        nfe+=q['nfe'];checks[t]=sha(p/'OK.json')
        ps+=read(p/'parents.json');inputs+=rows(p/'inputs.csv');logs+=rows(p/'records.csv')
        skip+=read(p/'skipped.json')
    unique(ps,old)
    assert not {t['first_hash'] for t in ps}&{t['first_hash'] for t in old}
    ids={r['id']:r for r in ps}
    assert len(ids)+len(skip)==256 and len({o['id'] for o in ps if o['stratum']==5})+len(skip)==128
    pairs=pool(logs,methods)
    pos=[r for r in pairs if int(r['st'])!=5]
    null=[r for r in pairs if int(r['st'])==5]
    assert len(pos)==1280 and len(null)==3*(128-len(skip))
    for r in null:r['st']=ids[r['id']]['order']
    got={(r['id'],r['case']):r for r in inputs}
    assert len(got)==len(pos)+len(null)
    assert all(got[r['id'],r['true_spectrum']]['hash_response']==r['hash_response'] for r in inputs)
    base={(r['id'],r['noise']):r for r in pos}
    summary=[];rob=[];results=[];setting=[];alarms=[]
    names=['W','W8','D','D1','D8','L','L1','L8','COMB','Lcorr']
    groups={n:[r for r in pos if r['noise']==n] for n in names}
    assert all(len(g)==128 for g in groups.values())
    for n in ('','1','8'):
        groups['pair'+n]=groups['D'+n]+groups['L'+n]
    groups.update({'null_'+n:[r for r in null if r['noise']==n] for n in 'WDL'})
    groups['null_DL']=[r for r in null if r['noise']!='W']
    for key,group in groups.items():
        sub=[got[r['id'],r['noise']] for r in group]
        setting.append(dict(setting=key,events=len(sub),parents=len(set(r['id'] for r in sub)),
            **{a:float(np.mean([float(r[a]) for r in sub])) for a in ['gate','rms_db','abs_sd_fraction','supplied_active']}))
        stat,_=paired(key,group,methods,'U',273119,10000)
        results+=stat
        for m in methods:
            metrics={e['metric']:e['value'] for e in stat if e['method']==m}
            summary.append(dict(setting=key,method=m,median_snr=np.median([float(v[m]['snr']) for v in group]),
                           **{a:metrics.get(a) for a in ('shape_f1','weak','strong','pairs','extras','frf','nmse','complete','nullwin')}))
            if key.startswith('null_'):
                fl=[r for r in group if int(r[m]['nullwin'])]
                alarms.append(dict(setting=key,method=m,windows=len(group),false_windows=len(fl),
                              affected_parents=len({r['id'] for r in fl}),total_parents=len(set(r['id'] for r in group)),
                              false_fraction=len(fl)/len(group),total_excess=sum(int(r[m]['extras']) for r in group)))
        if key in ('D1','D8','L1','L8','W8','pair1','pair8','Lcorr','COMB'):
            dual=[]
            for r in group:
                ref='L' if key=='Lcorr' else ('D' if key=='COMB' else r['noise'][0])
                expected=base[r['id'],ref]
                dual.append(dict(r,**{'exact_'+m:expected[m] for m in methods}))
                if key not in ('Lcorr','COMB'):assert r['raw']['nmse']==expected['raw']['nmse']
            alt,_=paired(key,dual,methods+['exact_'+m for m in methods],{m:'exact_'+m for m in methods},273119,10000)
            rob.extend([e for e in alt if e['method'] in methods])
    tab(d/'summary.csv',summary);tab(d/'inputs.csv',setting)
    tab(d/'contrasts.csv',results);tab(d/'sensitivity.csv',rob);tab(d/'removed.csv',alarms)
    save(d/'omitted.json',skip)
    write_ok(d,selection=sha(out/'selection'/'OK.json'),inputs=checks,code=sha(root/'robust_summary.py'),
         choice=candidate,nfe=nfe,updates=0,positive=128,negative=128-len(skip),records=len(logs),seed=273119)
if __name__=='__main__':collect()
