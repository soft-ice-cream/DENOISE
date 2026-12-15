"""Verify all historical sources and package only non-waveform tables."""
from statistics_pair import *
import zipfile
def main():
    for f in selected():
        assert sha(f)==read(out/'CACHE_SHA.json')[f.name]
    src=read(run/'SOURCES.json')
    paths=[Path(mod.__file__) for mod in (rd,ac,old,arc)]+[audit/'INPUTS.json',plan,here/'cache.py']
    for name,h in src.items():
        f=next((t for t in paths if t.name==name),out/name)
        assert sha(f)==h,name
    assert sha(run/'REPORT_LISTS.jsonl')==read(run/'BLIND_SEAL.json')['hash']
    assert sha(here/'blind.py')==read(run/'BLIND_SEAL.json')['code']
    stats=read(run/'PAIRED.json')
    m=rows('MATCHES.csv')
    assert len(m)==35072
    ix=[r for r in m if r['reader']=='R11' and r['arm'] in ('C','P4')]
    comparisons=[]
    def summarize_case(label,items):
        g=group(items,['pid','arm'])
        parents=sorted({t['pid'] for t in items})
        strata=defaultdict(list);x=[]
        for i,p in enumerate(parents):
            a=g[p,'C'];b=g[p,'P4']
            assert len(a)==len(b)>0
            strata[int(a[0]['n_physical'])>=7 if label=='neg' else a[0]['st']].append(i)
            x.append([np.mean([float(t[k]) for t in a])-np.mean([float(t[k]) for t in b]) for k in ['f1','recall','extras','other_loss']])
        gen=np.random.default_rng(2026121511)
        arr=np.array(x)
        ids=np.column_stack([gen.choice(v,(10000,len(v))) for v in strata.values()])
        for j,k in enumerate(['f1','recall','extras','other_loss']):
            q=arr[:,j];low,high=np.percentile(q[ids].mean(1),[2.5,97.5])
            comparisons.append(dict(panel=label,n=len(q),metric=k,delta=q.mean(),low=low,high=high,positive=sum(q>1e-12),tie=sum(abs(q)<=1e-12),negative=sum(q< -1e-12)))
            if label=='main':assert np.allclose([q.mean(),low,high],[stats['main']['C/R11 - P4/R11']['metrics'][k]['delta'],*stats['main']['C/R11 - P4/R11']['metrics'][k]['ci']],rtol=0,atol=1e-12)
    for (g,),batch in group(ix,['group']).items():summarize_case(g,batch)
    for field in ['spec','st','four']:
        for (k,),batch in group([r for r in ix if r['group']=='main'],[field]).items():summarize_case('main_'+field+'_'+k,batch)
    save_table('PRESSURE_PAIRED.csv',comparisons)
    print([(a['panel'],*[round(100*a[t],2) for t in ('delta','low','high')]) for a in comparisons if a['metric']=='f1'])
    assert len(list((run/'FIGURES').glob('*.png')))==21
    for f in run.glob('*.json'):json.loads(f.read_text('utf8'),parse_constant=lambda x:1/0)
    t=run/'TABLES.zip'
    with zipfile.ZipFile(t,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for n in ['BY_PARENT','FALSE_BUDGET','PARENT_CONTRASTS','REPORT_TRANSITIONS','SPLIT_BY_MODE','MATCHES']:
            f=run/(n+'.csv');z.writestr(zipfile.ZipInfo(f.name),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
    with zipfile.ZipFile(t) as z:assert z.testzip() is None
    meta={str(f.relative_to(here)).replace('\\','/'):sha(f) for f in [*here.glob('*.py'),*run.iterdir(),*(run/'FIGURES').glob('*.png')] if f.is_file() and f.name!='LOCAL_SHA256.json'}
    save(run/'LOCAL_SHA256.json',meta)
    print(len(src),'source hashes verified;',len(meta),'local outputs;',t.stat().st_size,'bytes')
if __name__=='__main__':main()
