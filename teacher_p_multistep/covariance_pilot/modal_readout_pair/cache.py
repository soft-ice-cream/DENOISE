"""Read-only SK2 replay and shared root cache. Run from the original research workspace."""
import time, os, sys, json, hashlib, math, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from core import np,sha,save,read,table,out,freq,ft,rel,rms
from score import rd,ac,info_for
arc=rd.old.arc
old=rd.old
cut=rd.HISTORICAL_CUT
run=here/'run01'
work=run/'local'
audit=here.parent/'chain_audit/run01'
plan=here.parent/'NEXT_MODAL_AND_SCORE_PROTOCOL.md'
def write(p,x):
    t=p.with_suffix('.part')
    t.write_text(json.dumps(x,ensure_ascii=False,default=lambda a:a.tolist(),allow_nan=False,separators=(',',':')),'utf8')
    t.replace(p)
def files():
    return sorted((out/'waves').glob('*.npz'),key=lambda f:(priority(f),f.name))
def no(f):return int(f.name[:2])
def priority(f):return 0 if no(f) in (1,2,28,29) else 1
def selected():
    return [f for f in files() if no(f) in [0,1,2,7,8,13,14,19,20,25,26,27,28,29]]
def arms(f):
    return ['raw','P1','P4','C','clean']+(['R','perm','est'] if no(f) in [1,2] else [])
def hist(f):
    return {(r['pid'],r['rep'],r['arm']):r for r in read(f.with_suffix('.json'))}
def uid(x,info):
    return hashlib.sha256(x.tobytes()+str(x.dtype).encode()+info['spectrum'].tobytes()+info['mask'].tobytes()).hexdigest()
def key(m):return (m['pid'],m['rep'],m['arm'])
def check():
    assert not run.exists()
    assert sha(plan)=='4aab08e22569b291575dba484c4b56d8999342ca76625507cbb0109213c38df8'
    verify=read(out/'VERIFY.json');assert verify['status']=='verified'
    orig=read(audit/'INPUTS.json')
    paths=[Path(mod.__file__) for mod in (rd,ac,old,arc)]+[out/k for k in ('FLIPS.csv','PAIRED_HITS.csv','parents.json','CACHE_SHA.json','PRIMARY.csv')]
    assert all(sha(p)==orig['sources'][p.name] for p in paths)
    for n in ('core.py','score.py','run_dev.py','analysis.py'):
        assert sha(here.parent/n)==verify['source'][n]
    m=read(out/'SOURCE_MANIFEST.json')['files']
    for p in [out/'parents.json',out/'clean.npz',out/'SPECTRAL_TEMPLATES.npz',Path(rd.physics.__file__)]:
        assert sha(p)==m[str(p)]
    for n,a,b,c,d in orig['shards']:
        assert [sha(p) for p in (out/'waves'/n,(out/'waves'/n).with_suffix('.json'),out/'FRF'/n,(audit/'local'/n).with_suffix('.json'))]==[a,b,c,d]
    src=paths+[out/n for n in ('VERIFY.json','SOURCE_MANIFEST.json','protocol.json','clean.npz','SPECTRAL_TEMPLATES.npz')]+[audit/'INPUTS.json',plan,Path(__file__)]
    maps=read(out/'CACHE_SHA.json')
    parents=read(out/'parents.json')
    catalog=[];seen=set(); original_clean=dict(np.load(out/'clean.npz'))
    for f in selected():
        assert sha(f)==maps[f.name]
        src.extend([f,f.with_suffix('.json')])
        with np.load(f) as data:
            arr={a:data[a] for a in arms(f)}
            for j,line in enumerate(data['meta']):
                mm=json.loads(line); pid=mm['pid'];p=parents[pid];info=info_for(p['impulse'])
                assert sha(arr['raw'][j])==mm['raw_sha'] and sha(original_clean[pid])==mm['clean_sha']
                assert np.array_equal(original_clean[pid].astype(float),arr['clean'][j])
                assert mm['idx']==110000+1000*p['st']+2*p['draw']+mm['rep']
                for a in arms(f):
                    u=uid(arr[a][j],info)
                    catalog.append(dict(file=f.name,i=j,pid=pid,rep=mm['rep'],spec=mm['spec'],db=mm['db'],st=p['st'],arm=a,uid=u,primary=no(f) in (1,2),negative=p['st']==5,owner=u not in seen))
                    seen.add(u)
    assert len(selected())==50
    work.mkdir(parents=True)
    save(run/'SOURCES.json',{p.name if p.parent!=out/'waves' else 'waves/'+p.name:sha(p) for p in src})
    save(run/'PROTOCOL.json',dict(sha256=sha(plan),baseline='4e77f73349394052431297fd605b96700ba26fe0',versions=['R00','R01','R10','R11'],main='C vs P4 R11',bootstrap=[2026121511,10000],cut=cut,root_limits=[.005,.1,.15],half_window=3,cluster=.5,dedup=[.25,2/3,1.5],neural_calls=0,confirm=False,python=sys.version,numpy=np.__version__))
    write(work/'catalog.json',catalog)
    print('Verified',len(catalog),'rows;',len(seen),'unique wave/force pairs',flush=True)

def grab(roots,name):
    grab.roots=roots
    return original(roots,name)
original=arc.stable_chains
def poles(ch,h,info):
    fn=np.array([r['frequency_Hz'] for r in ch]);z=np.array([r['damping'] for r in ch])
    fd=fn*np.sqrt(1-z*z); alpha=2*np.pi*fn*z
    if not len(fd):return []
    coef,_,_,strength=rd.complex_fit(h[info['mask']],fd,alpha,info)
    st=np.array([old.longest(r['orders']) for r in ch])
    score=st+2/np.pi*np.arctan(strength)
    return [dict(candidate=i,fd=float(f),alpha=float(a),zeta=float(a/np.hypot(a,2*np.pi*f)),orders=int(n),residue_real=float(c.real),residue_imag=float(c.imag),fitted_energy_norm_ratio=float(w),score=float(s)) for i,(f,a,c,n,w,s) in enumerate(zip(fd,alpha,coef,st,strength,score))]
def roots_file(f):return work/('roots_'+f.stem+'.json')
def process(args):
    f,rows=args
    dest=roots_file(f)
    if dest.exists():return read(dest)['stats']
    tic=time.time();arc.stable_chains=grab
    parents=read(out/'parents.json')
    reuse=read((audit/'local'/f.name).with_suffix('.json')) if no(f) in (1,2) else None
    arr=dict(np.load(f));truth=hist(f);result={};reused=0;err=0.;match=[]
    for r in rows:
        if not r['owner']:continue
        info=info_for(parents[r['pid']]['impulse']); x=arr[r['arm']][r['i']]
        h=rd.conform(x,info)
        if reuse and r['arm'] in ('P4','C'):
            roots,c0=reuse[r['i']]['traces'][r['arm']]
            assert original(roots,'sweep')==c0
            reused+=1
        else:
            grab.roots=None
            old.poles(h[info['mask']],info['w'],info['v'],512.,10.,220.)
            roots=grab.roots
            assert roots is not None
        ref=truth[key(r)]
        po=poles(original(roots,'sweep'),h,info)
        assert len(po)==len(ref['poles'])
        for v,w in zip(po,ref['poles']):
            err=max(err,max(abs(v[k]-w[k]) for k in w))
        assert err<1e-9,err
        result[r['uid']]=dict(roots=roots,poles=po)
    st=dict(file=f.name,unique=len(result),reuse=reused,sk2=len(result)-reused,error=err,wall=time.time()-tic)
    write(dest,dict(data=result,stats=st))
    return st
def load_all(fs):
    data={}
    for f in fs:data.update(read(roots_file(f))['data'])
    return data
def replay(fs,cat):
    data=load_all(fs);parents=read(out/'parents.json')
    totals=defaultdict(Counter)
    for f in fs:
        hist0=hist(f)
        for m in cat[f.name]:
            ref=hist0[key(m)];p=parents[m['pid']]
            po=data[m['uid']]['poles']
            for v,w in zip(po,ref['poles'],strict=True):assert max(abs(v[k]-w[k]) for k in w)<1e-9
            metric,pairs,t,u=rd.score_modes(p['conditions']['nominal'],po,info_for(p['impulse'])['mask'],'full',cut)
            assert u==ref['reported_ids'] and [list(a) for a in pairs]==ref['linked'] and t==ref['truth_ids']
            if m['primary']:
                totals[m['arm']].update({k:int(metric[k]) for k in ('n_eligible','hits','extras','weak_hit')})
    for a,v in [('P4',(1216,840,17,248)),('C',(1216,850,26,267))]:assert tuple(totals[a].values())==v
    return totals
def catalog():
    c=defaultdict(list)
    for m in read(work/'catalog.json'):c[m['file']].append(m)
    return c
if __name__=='__main__':
    tic=time.time()
    if '--resume' not in sys.argv:check()
    cat=catalog();stats=[];fs=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for group in (0,1):
            batch=[f for f in selected() if priority(f)==group]
            for st in pool.map(process,[(f,cat[f.name]) for f in batch]):
                stats.append(st);print(st,flush=True)
            fs+=batch
            totals=replay(fs,cat)
            save(run/('REPLAY.json' if group else 'PRIMARY_REPLAY.json'),dict(totals=dict(totals),shards=stats,elapsed=time.time()-tic))
            print('Verified',len(fs),dict(totals),flush=True)
