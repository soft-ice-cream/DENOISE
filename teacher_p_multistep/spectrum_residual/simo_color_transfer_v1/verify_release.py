"""Independent standard-library audit of archived outputs. No inference or dependencies."""
from pathlib import Path
import csv,json,hashlib,math
ROOT=Path(__file__).resolve().parent
A=ROOT/'artifacts'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rs(p):
    with (A/p).open() as f:return list(csv.DictReader(f))
def js(p):return json.loads((A/p).read_text())
def check():
    cache={}
    def checked(tag):
        if tag in cache:return cache[tag]
        folder=A/tag
        v=js(tag+'/OK.json')
        assert v['files']
        for name,h in v['files'].items():assert sha(folder/name)==h,(tag,name)
        cache[tag]=v
        return v
    train=checked('training')
    assert train['total_updates']==5120 and train['white_updates']==0
    weights=rs('training/checkpoints.csv')
    assert {(w['arm'],int(w['step'])) for w in weights}=={(k,t) for k in ('R','S','J','J0','JW') for t in (512,1024)}
    for w in weights:
        assert sha(ROOT/w['file'])==w['sha256']
        assert train['fit'][w['arm']]==sha(A/w['arm']/'OK.json')
    ids=rs('training/views.csv')
    assert len(ids)==4096 and len(set(t['obs'] for t in ids))==4096
    groups={'selection':('V',8),'confirmation':('C',16),'robustness':('X',8),
            'spatial_dev':('Y',8),'matched':('M',8)}
    past=js('training/parents.json')
    calls={}
    for name,(letter,n) in groups.items():
        main=checked(name)
        assert len(main['inputs'])==n and main['updates']==0
        total=0
        for i in range(n):
            tag=letter+str(i).zfill(2)
            z=checked(tag)
            assert z['teacher']==train['teacher'] and z['updates']==0
            assert main['inputs'][tag]==sha(A/tag/'OK.json')
            assert z['fit']==train['fit']
            record_count=z['records'] if letter!='X' else 7*(10*z['positive']+3*z['null'])
            assert len(rs(tag+'/records.csv'))==record_count
            if letter!='M':past+=js(tag+'/parents.json')
            else:
                assert set(z['archived'])=={'C'+str(j).zfill(2) for j in [2*i,2*i+1]}
                for p,h in z['archived'].items():assert sha(A/p/'OK.json')==h
                if i in (0,2,3):
                    meta=js(tag+'/recovery.json')
                    assert meta['replay']==sha(A/'replay'/'OK.json') and meta['recovery']==sha(ROOT/'matched_recovery.py')
            total+=z['nfe']
        assert n>0 and total==main['nfe']
        calls[name]=total
    for name in ['lab','band','checks','figures','replay']:
        m=checked(name)
        assert m['updates']==0
        calls[name]=m['nfe']
    for field in ('id','geometry','clean','first_hash'):
        assert len({r[field] for r in past})==len(past)==2304
    assert sorted(set(r['spectrum'] for r in rs('lab/summary.csv')))==list('DLW')
    for id in ('lab','band'):
        records=rs(id+'/trials.csv')
        assert len(records)==1728
        assert set(r['ref'] for r in records)=={'same','other'}
        for t in rs(id+'/summary.csv'):
            if t['group']!='both':continue
            part=[r for r in records if (r['arm'],r['spectrum'],r['snr'],r['ref'])==(t['method'],t['spectrum'],t['db'],t['ref'])]
            assert len(part)==24
            f1=2*sum(int(a['joint']) for a in part)/sum(int(a['n'])+int(a['reported']) for a in part)
            assert abs(f1-float(t['joint_f1']))<1e-12
    tags=['C'+str(i).zfill(2) for i in range(16)]
    exact={}
    for tag in tags:
        ok=[]
        for cpu in ['native','generic']:
            row,=[v for v in js('replay/'+cpu+'.json')['shards'] if v['tag']==tag]
            if row['geometry_misses']==0 and row['clean_misses']==0 and row['raw_matches']==6:ok.append(cpu)
        assert len(ok)==1
        exact[tag]=ok[0]
    assert not js('selection/chosen.json')['eligible'] and js('spatial_dev/frozen.json')['winner'] is None
    assert js('figures/audit.json')['max_disagreement']<1e-10
    assert len(rs('figures/examples.csv'))==84
    for r in rs('figures/examples.csv'):assert (A/'figures'/r['filename']).read_bytes()[:4]==b'\x89PNG'
    assert calls['matched']==25344 and sum(calls.values())==109920
    derivatives={}
    for group in ['confirmation','matched']:
        estimates=rs(group+'/focus.csv')
        for m in ('raw','U','BS','J','CE4','Wiener'):
            entries={r['metric']:float(r['value']) for r in estimates if r['group']=='all' and r['method']==m}
            assert len(entries)>=9 and all(math.isfinite(v) for v in entries.values())
            derivatives[group+'/'+m]=entries
    data=dict(verified_checksums=sum(len(v['files']) for v in cache.values()),directories=len(cache),
        checkpoints=len(weights),parents=len(past),nfe=calls,total_nfe=sum(calls.values()),updates=0,
        reconstructed_from=exact,hashes={k:sha(A/k/'OK.json') for k in cache},metrics=derivatives,script=sha(Path(__file__)))
    print(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1))
if __name__=='__main__':check()
