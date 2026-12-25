"""Final read-only cross-check of the archived training bytes, all panel results and terminal tables."""
import csv, hashlib, json, os, gzip
from pathlib import Path
A=Path(os.environ['A'])
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def tab(f):
    with (gzip.open(f,'rt') if f.suffix=='.gz' else f.open()) as stream:
        return list(csv.DictReader(stream))
def main():
    paths=['mfpre','mfcheck','mftrain','mfcompare','mfstats','mfexplain','mfmatch','SL','SR','F','T','DEV']+['Q'+str(i) for i in range(6)]
    data=A/'artifacts'
    runs={};proof={};bygroup={};active=set()
    for k in paths:
        path=data/k;info=read(path/'OK.json')
        assert set(i.relative_to(path).as_posix() for i in path.rglob('*') if i.is_file())==set(info['files'])|{'OK.json','console.log'},k
        for f,h in info['files'].items():assert sha(path/f)==h,(k,f)
        for f,h in info['code'].items():assert sha(A/f)==h,(k,f)
        h,num,s=(path/'source.txt').read_text().split()
        assert h==s==info['head'] and runs.get(num,h)==h
        runs[num]=h
        proof[k]=dict(sha256=sha(path/'OK.json'),run=num,updates=info['updates'],nfe=info.get('nfe',info.get('teacher_forwards',0)))
        if k=='mfexplain':assert info['stats']==proof['mfstats']['sha256']
        if k=='mfmatch':assert info['source']==proof['mfexplain']['sha256']
        if k in paths[7:]:
            assert info['train']==sha(data/'mftrain/OK.json')
            assert read(data/'mfstats/OK.json')['inputs'][k]==sha(path/'OK.json')
            bygroup[k]=dict(rows=info['scores'],white=info['white'],units=info['parents'])
    assert len(runs)==8
    assert sum(i['updates'] for i in proof.values())==2048
    assert sum(i['rows'] for i in bygroup.values())==47400
    assert sum(i['white'] for i in bygroup.values())==3584
    assert read(data/'mfstats/checks.json')['training']==sha(data/'mftrain/OK.json')
    ck=tab(data/'mftrain/checkpoints.csv')
    assert len(ck)==8
    for row in ck:
        path=data/'mftrain'/row['file']
        assert sha(path)==row['sha256'] and row['resume_verified']=='True'
        active.add((row['arm'],int(row['seed']),int(row['step'])))
    assert active=={(k,s,i) for k in ('A','B') for s in (294101,294102) for i in (256,512)}
    exact=tab(data/'mfcompare/replay_delta.csv')
    assert sum(int(r['n']) for r in exact)==9576 and all(r['different_counts']==r['different_f1']=='0' for r in exact)
    assert all(r['n']==r['eq']=='24' for r in tab(data/'mfcompare/wrapper_summary.csv'))
    weak=tab(data/'mfmatch/weak_joined.csv')
    assert len(weak)==420 and sum(int(r['A']) for r in weak)==243 and sum(int(r['B']) for r in weak)==184
    assert sum(r['A_status']=='joint' and r['B_status']=='short' for r in weak)==69
    assert sum(i['nfe'] for i in proof.values())==98304+192+530688+1152
    # Recreate 5 dB colored F1 directly from counts without any analysis imports.
    from collections import defaultdict
    import statistics
    total=defaultdict(list)
    for k in bygroup:
        path=data/k
        for j in range(4):
            for r in tab(path/f'scores{j}.csv.gz'):
                if float(r['db'])!=5 or r['spectrum']=='W':continue
                m=r['method'];v=2*int(r['J'])/(int(r['P'])+int(r['R']))
                assert abs(v-float(r['f1']))<1e-10
                total[r['panel'],m].append(v)
                if m[0] in 'AB' and m[1] in '01':
                    total[r['panel'],m[0]+m[2:]].append(v)
    dif=[]
    for row in tab(data/'mfstats/headline.csv'):
        if float(row['db'])==5:
            dif.append(abs(statistics.fmean(total[row['panel'],row['method']])-float(row['f1'])))
    assert max(dif)<1e-9 and len(dif)==95
    paths=sorted(f for f in A.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name!='MANIFEST.json')
    files={p.relative_to(A).as_posix():sha(p) for p in paths}
    basis=Path('.github/workflows')
    wf={p.name:sha(p) for p in sorted(basis.glob('audit-spectrum-simoc2-mf*.yml'))}
    assert len(wf)==9
    archive=dict(base='eaed119052f6eb384256d9957d413b4cd2c48308',snapshot=os.environ['GITHUB_SHA'],verification=os.environ['GITHUB_RUN_ID'],
             scope=A.as_posix()+'/',runs=runs,groups=bygroup,proof=proof,sha256=files,workflows=wf,bytes=sum(p.stat().st_size for p in paths),
             checkpoints=ck,max_f1_gap=max(dif),f1_cells=len(dif),updates=2048,signed_teacher_rows=sum(i['nfe'] for i in proof.values()))
    print('archive verified',len(files),archive['bytes'],'bytes',archive['signed_teacher_rows'],'signed teacher rows',max(dif))
    if (A/'MANIFEST.json').exists():
        previous=read(A/'MANIFEST.json')
        for key in archive:
            if key not in ['verification','snapshot']:assert archive[key]==previous[key],key
        print('no publication, identical to the sealed scope')
        return
    (A/'MANIFEST.json').write_text(json.dumps(archive,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
