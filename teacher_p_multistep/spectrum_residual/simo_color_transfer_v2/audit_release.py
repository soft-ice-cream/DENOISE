"""Recompute checks from repository contents without any learned model or re-simulation."""
from crio import *
from collections import Counter,defaultdict
from functools import lru_cache
import re
A=Path(__file__).resolve().parent/'artifacts'
home=A.parent
repo=root.parents[2]
def close(a,b,e=2.e-11):
    assert abs(float(a)-float(b))<=e*max(1,abs(float(a)),abs(float(b))),(a,b)
def tally(d):
    runs=[];inputs=[];src={};total=0
    known='inventory devsummary devlab replay riskstats risklab analytic simstats ippt mhold transportstats transportlab transitions gallery orientlab orientstats ethcheck ethstats gbstats stressstats gbfig'.split()
    extras=[(p,n) for p,n in [('V',8),('A',8),('C',16),('M',6),('T',8),('G',8),('Q',16),('E',3),('X',4)]]
    names=known+[f'{p}{k+(p=="M"):02d}' for p,n in extras for k in range(n)]
    exact={u.name for u in A.iterdir() if (u/'OK.json').exists() and u!=d}
    assert exact==set(names),(exact-set(names),set(names)-exact)
    all_src={}
    @lru_cache(None)
    def filehash(k):return sha(repo/k)
    for name in sorted(names):
        a=A/name;v=verify(a)
        assert v.get('updates',0)==0
        if 'teacher' in v:assert v['teacher']==TEACHER
        if 'bs' in v:assert v['bs']=='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
        s=(a/'source.txt').read_text().strip().split()
        n=v.get('nfe',0)
        # Reconstruct the one development replay not timed in the original metadata.
        # All three checks used the W arm, so CE4 is a no-op and there are no extra diffusion calls.
        if name=='replay':
            channels=sum(len(p['nodes']) for p in read(A/'V00/parents.json'))
            n=(1+5+1)*channels+(3+5+2)*72
        # Consolidated groups report the costs of existing shards.
        if name in ('mhold','riskstats'):n=0
        total+=n
        for label in ('source','code'):
            if not isinstance(v.get(label),dict):continue
            for k,h in v[label].items():
                if '/' in k:
                    assert filehash(k)==h,(name,k)
                    src[k]=h
                elif k in names:assert sha(A/k/'OK.json')==h
        for attr in ('sources',):
            for k,h in v.get(attr,{}).items():
                assert sha(A/k/'OK.json')==h
        hashes={k:h for k,h in v['files'].items()}
        if (a/'frf.json').is_file():
            for k,h in read(a/'frf.json').items():hashes['frf/'+k]=h
        if (a/'stability.json').is_file():
            for k,h in read(a/'stability.json').items():hashes['stability/'+k]=h
        for k,h in hashes.items():
            assert sha(a/k)==h
            inputs.append(dict(directory=name,file=k,sha256=h))
        runs.append(dict(tag=name,files=len(hashes),payload_sha=sha(a/'OK.json'),dispatch=s[0],task=s[1],checkout=s[-1],
          calls=n,updates=0))
        all_src[name]=v
    for name in ('mhold','riskstats'):
        a=all_src[name]
        assert a['nfe']==sum(all_src[k]['nfe'] for k in a['source'])
    for n in ('devsummary','simstats','transportstats','orientstats','gbstats','ethstats','stressstats'):
        assert all_src[n]['bill']==sum(all_src[k]['nfe'] for k in all_src[n]['sources'])
    for n in ('analytic','devlab','risklab','orientlab','ippt','mhold','transportlab','replay'):
        assert all_src[n].get('updates',0)==0
    for n,script in [('gallery','plots.py'),('gbfig','gb_plots.py'),('transitions','transitions.py'),('inventory','source_audit.py'),('mhold','mhold.py')]:
        assert sha(home/script)==all_src[n]['code']
    assert sha(root/'control.py')==all_src['analytic']['reference']
    assert sha(root.parent/'train_v2/artifacts/fit/weights_0512.pt')==all_src['inventory']['bs']
    for k,info in read(repo/'teacher_p/manifest.json')['files'].items():
        assert sha(repo/'teacher_p'/info['file'])==info['sha256']
    tab(d/'files.csv',inputs);tab(d/'bill.csv',runs)
    save(d/'sources.json',src)
    return dict(manifests=len(names),entries=len(inputs),source_files=len(src),logged_completed_sample_equivalents=total,
          includes_derived_replay=True,excludes_aborted=True,teacher=TEACHER,bs=all_src['inventory']['bs'])
def exposure(label,rs,fields):
    track=defaultdict(set);vals=defaultdict(list);out=[]
    for r in rs:
        k=tuple(r[i] for i in fields)
        track[k].add(r['innovation'])
        vals[r.get('design','band'),r['spectrum'],int(r.get('db',r['rep']))].append(r)
    assert all(len(u)==1 for u in track.values())
    for (design,sp,db),q in vals.items():
        if design=='band':assert max(abs(float(r['expected_band'])-db) for r in q)<2.e-8
        t=dict(site=label,design=design,spectrum=sp,target=db,events=len(q))
        for k in ('expected_band','band','full','noise_fraction'):
            a=np.array([float(z[k]) for z in q])
            t[k]=a.mean();t[k+'_q05'],t[k+'_q95']=np.quantile(a,[.05,.95])
        t['power_fraction']=np.mean([float(z.get('signal_fraction',z.get('power_fraction'))) for z in q])
        out.append(t)
    return out
def extension(d):
    extra=[]
    g=A/'gbstats'
    refs=read(g/'OK.json')
    a=rows(g/'paired_parents.csv')
    assert len(a)==768*11 and len({r['id'] for r in a})==768
    ps=read(g/'parents.json')
    for z in ('geometry','clean','first_hash','id'):
        assert len({r[z] for r in ps})==768
        for h in ['devsummary','simstats']:
            assert not {r[z] for r in ps}&{r[z] for r in read(A/h/'parents.json')}
    for b in [k for k in rows(g/'focus.csv') if k['group']=='pooled']:
        p=[v for v in a if v['method']==b['method']]
        assert len(p)==768
        for k in ['frf','extras','shape_f1','f1','snr','nmse','hits','reported']:close(b[k],np.mean([float(v[k]) for v in p]))
        for k in ['weak','strong']:
            close(b[k],sum(float(v[k+'_hit']) for v in p)/sum(float(v[k+'_eligible']) for v in p))
    x=read(g/'decision.json')
    assert x['retain']==all(x['criteria'].values())
    assert x['design']==sha(home/'GB_CONFIRM.md')
    q=read(A/'stressstats/OK.json')
    assert q['parents']==192 and len(q['sources'])==4
    for k in range(4):
        assert sha(A/f'Q{k:02d}'/'parents.json')==sha(A/f'X{k:02d}'/'parents.json')
    vals=rows(A/'ethstats/exposure.csv')
    assert len({r['case'] for r in vals})==16 and {r['channels'] for r in vals}=={'6'}
    for k in read(A/'ethcheck/OK.json')['inputs']:
        assert sha(repo/k)==read(A/'ethcheck/OK.json')['inputs'][k]
    for sp in 'WDL':
        for db in (0,5):
            p=[r for r in vals if r['spectrum']==sp and int(r['db'])==db]
            assert len(p)==16
            r=dict(site='ETH',design='band',spectrum=sp,target=db,events=len(p))
            for col in ('band','full','q_noise','q_signal'):
                name=dict(q_noise='noise_fraction',q_signal='power_fraction').get(col,col)
                v=[float(x[col]) for x in p]
                r[name]=np.mean(v);r[name+'_q05'],r[name+'_q95']=np.quantile(v,[.05,.95])
            r['expected_band']=db;extra.append(r)
    e=rows(A/'ethstats/unperturbed.csv')
    for f in rows(A/'ethcheck/legacy.csv'):
        item=next(u for u in e if u['case']==f['case'])
        for k in ('hit','consistent','refs','extra','selected'):assert item[k]==f[k]
    return extra+exposure('gbconfirm',rows(g/'noise.csv'),['id','rep'])
def field(d):
    rows_all=[];ex=[];base=[];proof=[];perev=[];mt={}
    for g in ('devlab','risklab','transportlab','orientlab','ippt','mhold'):
        f=A/g
        if g=='mhold':
            sub=[A/f'M{i:02d}' for i in range(1,7)]
            assert len({sha(q/'identity.json') for q in sub})==1
            doc=read(sub[0]/'identity.json')
            assert len(set(r['force'] for r in doc['records']))==108
            assert doc['selected']==1134 and doc['archive']=='6153ab27b2805c8852848bf2f52af37e6c6e5c9b094d0ebd13aadb8759aadd0f'
        else:sub=[f]
        bysum=defaultdict(list);bycase=defaultdict(dict)
        if g!='risklab':
            real=rows(f/'unperturbed.csv');h={}
            for a in real:
                assert int(a['channels'])>=2
                h[a['group']]=a['measured']
            assert len(h)==len(real) and len(set(h.values()))==len(h)
            base.append(dict(panel=g,multi_channel_records=len(h),channels=sum(int(r['channels']) for r in real),
              joint=2*sum(int(r['joint']) for r in real)/sum(int(r['same'])+int(r['other']) for r in real),
              freq=2*sum(int(r['freq']) for r in real)/sum(int(r['same'])+int(r['other']) for r in real),
              frf=np.mean([float(r['frf']) for r in real])))
            a=rows(f/'exposure.csv')
            ex+=exposure(g,a,['group','db','rep'])
            for r in a:
                if g=='devlab':
                    mt[r['group'],r['db'],r['rep'],r['spectrum'],r['design']]=r['input']
                if g in ('orientlab','transportlab'):
                    assert mt[r['group'],r['db'],r['rep'],r['spectrum'],r['design']]==r['input']
        for p in sub:
            for r in rows(p/'trials.csv'):
                assert int(r['joint'])<=int(r['hits'])<=min(int(r['reported']),int(r['n']))
                assert int(r['hits'])+int(r['extras'])==int(r['reported'])
                ln=json.loads(r['params'])
                assert len(ln)==int(r['hits']) and sum(q[3]>=.8 for q in ln)==int(r['joint'])
                for name in {r['spectrum'],'color'} if r['spectrum']!='W' else ['W']:
                    for db in ('both',r['snr']):
                        bysum[r['design'],name,db,r['arm'],r['ref']].append(r)
                if r['design']=='band' and r['ref']=='other':
                    b=(r['group'],r['rep'],r['snr'],r['spectrum'])
                    assert r['arm'] not in bycase[b]
                    bycase[b][r['arm']]=r
            if (p/'choices.csv').exists():
                for r in rows(p/'choices.csv'):
                    close(r['actual'],float(r['loss_WB'])-float(r['loss_BS']))
                    assert 0<=float(r['alpha'])<=1
                    if r['design']=='band':rows_all.append(dict(dataset=g,**r))
        cache=rows(f/'summary.csv')
        assert len(cache)==len(bysum)
        for r in cache:
            q=bysum[(r['design'],r['spectrum'],r['db'],r['method'],r['ref'])]
            assert len(q)==int(r['cases'])
            for k in ('joint','hits','n','reported','extras'):
                assert sum(int(p[k]) for p in q)==int(r[k])
            den=int(r['reported'])+int(r['n'])
            if den>0:
                close(2*int(r['joint'])/den,r['joint_f1'])
                close(2*int(r['hits'])/den,r['f1'])
            for k in ('frf','wave_gain'):close(np.mean([float(t[k]) for t in q]),r[k])
            if r['design']=='band' and r['db']=='both' and r['spectrum'] in ('color','W'):
                proof.append(dict(dataset=g,**r))
        if g in ('ippt','mhold'):
            for spectrum in ('W','DL'):
                groups=[q for key,q in bycase.items() if key[3] in spectrum]
                for a,b in [('raw','U'),('U','BS'),('TU','TBS'),('TBS','S'),('Wjoint','S'),
                            ('Wjoint','TWU'),('TWU','TWB'),('Wiener','U'),('raw','S'),('TU','TWU')]:
                    x=[q[a] for q in groups];y=[q[b] for q in groups]
                    def cum(m,key):return sum(int(t[key]) for t in m)
                    assert cum(x,'n')==cum(y,'n')
                    n=cum(y,'n')
                    A0=n+cum(x,'reported');A1=n+cum(y,'reported')
                    J0=cum(x,'joint');J1=cum(y,'joint')
                    f=2*(cum(y,'hits')/A1-cum(x,'hits')/A0);j=2*(J1/A1-J0/A0)
                    perev.append(dict(dataset=g,spectrum=spectrum,ref=a,method=b,events=len(y),
                      joint_diff=j,frequency_only=f,mac_change=j-f,change_in_joint_count=J1-J0,
                      unmatched_change=(cum(y,'extras')-cum(x,'extras'))/len(y),
                      error=np.mean([float(m['frf'])-float(n['frf']) for m,n in zip(y,x)])))
    tab(d/'field.csv',proof);tab(d/'field_change.csv',perev);tab(d/'base.csv',base)
    from riskstats import choices
    tab(d/'field_risk.csv',[dict(dataset=g,**r) for g in ['risklab','ippt','mhold'] for r in choices([t for t in rows_all if t['dataset']==g])])
    return ex
def simcheck(d):
    a=rows(A/'simstats/paired_parents.csv')
    sums=rows(A/'simstats/focus.csv')
    assert len(a)==5120
    assert len({k['id'] for k in a})==512
    for b in [k for k in sums if k['group']=='pooled']:
        p=[v for v in a if v['method']==b['method']]
        assert len(p)==512
        for k in ['frf','extras','shape_f1','f1','snr','nmse','hits','reported']:close(b[k],np.mean([float(v[k]) for v in p]))
        for k in ['weak','strong']:
            close(b[k],sum(float(v[k+'_hit']) for v in p)/sum(float(v[k+'_eligible']) for v in p))
    sim=rows(A/'simstats/noise.csv')
    assert len(sim)==3072 and len({p['observation'] for p in sim})==3072
    for v in rows(A/'analytic/terms.csv'):
        close(sum(float(v[k]) for k in ('conversion','replacement','cross')),v['actual'])
    for k in range(16):
        p=A/f'C{k:02d}';check=rows(p/'records.csv')
        assert len(check)==1920 and all(int(u['reported'])==int(u['extras'])+int(u['hits']) for u in check)
        for u in check:close(2*int(u['mac80'])/(int(u['n_eligible'])+int(u['reported'])),u['shape_f1'])
    return exposure('sim',sim,['id','rep'])
def main(name):
    d=A/name
    r=tally(d)
    tab(d/'noise.csv',simcheck(d)+field(d)+extension(d))
    save(d/'audit.json',r)
    print(r)
    write_ok(d,nfe=0,updates=0,script=sha(Path(__file__)))
if __name__=='__main__':main(sys.argv[1])