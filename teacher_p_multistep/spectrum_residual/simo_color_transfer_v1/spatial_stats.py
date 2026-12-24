"""Read-only comparisons with BS. Development choice fixed before confirmation."""
from crio import *
from compare import paired
from choose import pool

def main(label):
    dev=label=='spatial_dev'
    assert dev or label=='spatial_test'
    y=out/label
    pick=read(out/'selection'/'chosen.json')
    assert pick['candidate']=='J' and not pick['eligible']
    names=['Mean','Ray','Span']
    if not dev:
        m=verify(out/'spatial_dev')
        winner=read(out/'spatial_dev'/'frozen.json')['winner']
        assert winner in names
    methods=['raw','U','BS','J']+(names+['Perp'] if dev else [winner])
    seen=read(out/'training'/'parents.json')
    for prefix,n in [('V',8),('C',16),('X',8)]+([] if dev else [('Y',8)]):
        for q in range(n):seen+=read(out/f'{prefix}{q:02d}'/'parents.json')
    logs=[];diag=[];ps=[];hs={};calls=0
    for i in range(8 if dev else 16):
        tag=('Y' if dev else 'Z')+str(i).zfill(2)
        path=out/tag
        ok=verify(path)
        assert ok['teacher']==TEACHER and ok['white_invariant'] and ok['updates']==0
        assert ok['split']==(273106 if dev else 273107) and ok['seed']==(273126 if dev else 273127)
        assert ok['fit']==read(out/'training'/'OK.json')['fit']
        assert ok['source']==source('phaseB.md','physical.py','views.py','panel.py','calibrator.py','assemble.py','confirm.py','spatial.py','spatial.md','spatial_stats.py')
        if not dev:assert ok['chosen']==winner and ok['development']==sha(out/'spatial_dev'/'OK.json')
        hs[tag]=sha(path/'OK.json');calls+=ok['nfe']
        logs+=rows(path/'records.csv');diag+=rows(path/'parts.csv');ps+=read(path/'parents.json')
    unique(ps,seen)
    assert not set(t['first_hash'] for t in ps)&set(t['first_hash'] for t in seen)
    white=pool([r for r in logs if r['spectrum']=='W'],['raw','U'])
    col=pool([r for r in logs if r['spectrum']!='W'],methods)
    assert len(white)*2==len(col)==len(diag)==4*len(ps)
    assert len(ps)==(256 if dev else 512)
    g={'all':col,'active':[r for r in col if r['active']]}
    g.update({n:[r for r in col if r['noise']==n] for n in 'DL'})
    g.update({str(db)+'dB':[r for r in col if r['db']==db] for db in [0,5]})
    g.update({'tier'+str(i):[r for r in col if int(r['st'])==i] for i in range(1,5)})
    tabdata=[]
    seed=273136 if dev else 273137
    for k,ls in g.items():
        r,p=paired(k,ls,methods,'BS',seed,10000);tabdata+=r
        if k=='all':tab(y/'parents.csv',p)
    tabdata+=paired('white',white,['raw','U'],'raw',seed,10000)[0]
    tab(y/'statistics.csv',tabdata)
    tab(y/'focus.csv',[r for r in tabdata if r['metric'] in ('f1','shape_f1','weak','strong','pairs','frf','nmse','extras','snr')])
    cuts={k:{a['metric']:a['value'] for a in tabdata if a['method']==k and a['group']=='all'} for k in methods}
    bs=cuts['BS']
    guard={k:dict(joint=cuts[k]['shape_f1']>bs['shape_f1'],weak=cuts[k]['weak']>=bs['weak'],
                 frf=cuts[k]['frf']<bs['frf'],extras=cuts[k]['extras']<=.02+min(bs['extras'],cuts['U']['extras'])) for k in (names if dev else [winner])}
    eligible=[k for k in guard if all(guard[k].values())]
    if dev:winner=max(eligible,key=lambda k:cuts[k]['shape_f1'],default=None)
    row=next((r for r in tabdata if r['group']=='all' and r['method']==winner and r['metric']=='shape_f1'),None)
    closed=max(float(t['error']) for t in diag)
    assert closed<1e-11
    av=[]
    for k in [0,1,2,3,4]:
        part=[r for r in diag if not k or int(r['st'])==k]
        av.append(dict(tier=k,n=len(part),**{a:np.mean([float(r[a]) for r in part])
                               for a in ['radial','phase','orthogonal','total','e_radial','e_phase','e_orthogonal']}))
    assert abs(av[0]['total']-(cuts['J']['nmse']-bs['nmse']))<1e-12
    tab(y/'energy.csv',av)
    result=dict(eligible=eligible,winner=winner,guard=guard,contrast=row,max_error=closed,
       advance=bool(not dev and eligible and row['lo']>0),seed=seed,parents=len(ps),source=sha(root/'spatial.md'))
    save(y/'frozen.json',result)
    print(result)
    write_ok(y,inputs=hs,updates=0,seed=seed,nfe=calls,source=sha(root/'spatial_stats.py'))
if __name__=='__main__':main(sys.argv[1])
