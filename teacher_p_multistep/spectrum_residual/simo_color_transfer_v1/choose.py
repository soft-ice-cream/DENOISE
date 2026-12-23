"""Decision made on the new development split only. No test data needed."""
from crio import *
from compare import paired,defaultdict
def pool(records,methods):
    v=defaultdict(dict)
    for r in records:
        key=(r['id'],int(r['rep']),r['spectrum'])
        assert r['method'] in methods and r['method'] not in v[key]
        v[key][r['method']]=r
    assert all(set(row)==set(methods) for row in v.values())
    return [dict(id=u[0],db=u[1],noise=u[2],st=w['raw']['st'],active=int(w['raw']['active']),**w) for u,w in sorted(v.items())]
def summarize():
    d=out/'selection'
    sets=[];logs=[];h={};nfe=0
    fit=verify(out/'training')['fit']
    for i in range(8):
        tag=f'V{i:02d}';u=out/tag
        v=verify(u);h[tag]=sha(u/'OK.json')
        assert v['teacher']==TEACHER and v['fit']==fit and v['split']==273102
        assert v['source']==source('phaseB.md','physical.py','views.py','panel.py','calibrator.py','assemble.py')
        sets+=read(u/'parents.json')
        logs+=rows(u/'records.csv')
        nfe+=v['nfe']
    unique(sets,read(out/'training'/'parents.json'))
    assert len(sets)==256
    arms=['raw','P1','U','Wiener','CE4','BS','R','S','J','JW','J0']
    pairs=pool(logs,arms)
    assert len(pairs)==1024
    select=dict(all=pairs,active=[r for r in pairs if r['active']])
    for db in [0,5]:select[str(db)+'dB']=[r for r in pairs if r['db']==db]
    for n in 'DL':select[n]=[r for r in pairs if r['noise']==n]
    for st in range(1,5):select['tier'+str(st)]=[r for r in pairs if int(r['st'])==st]
    panel=[]
    for g,a in select.items():
        v,par=paired(g,a,arms,'BS',273116,10000)
        panel+=v
        if par:tab(d/'parents.csv',par)
    tab(d/'statistics.csv',panel)
    pooled={k:{r['metric']:r['value'] for r in panel if r['group']=='all' and r['method']==k} for k in arms}
    tab(d/'focus.csv',[r for r in panel if r['metric'] in ('shape_f1','weak','strong','pairs','extras','frf','snr','nmse','complete','f1')])
    selected=['R','S','J','JW']
    base=pooled['U']
    guard={k:dict(frf=pooled[k]['frf']<base['frf'],weak=pooled[k]['weak']>=base['weak'],extras=pooled[k]['extras']<=base['extras']+.02) for k in selected}
    keep=[k for k in selected if all(guard[k].values())]
    picked=max(keep or selected,key=lambda a:pooled[a]['shape_f1'])
    summary=dict(candidate=picked,eligible=bool(keep),incumbent='BS',guard=guard,
       pooled=pooled,split=273102,selection_protocol=sha(root/'phaseB.md'),frozen=fit[picked])
    save(d/'chosen.json',summary)
    print(picked,guard,flush=True)
    write_ok(d,inputs=h,fit=fit,nfe=nfe,updates=0,parents=256,seed=273116,
             code={n:sha(root/n) for n in ('compare.py','choose.py')})
if __name__=='__main__':summarize()
