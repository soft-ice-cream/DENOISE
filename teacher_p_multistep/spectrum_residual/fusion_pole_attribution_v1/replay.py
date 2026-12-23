"""Replay FF1 on GitHub. Only probe existing functions, never change the root or chain decision."""
from pathlib import Path
import gzip,csv,inspect,sys,math,os
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from frozen_audit_v1 import modal as m
rd=m.rd
arc=m.arc
here=Path(__file__).resolve().parent
src=here.parent/'frequency_fusion_confirmation_v1'
old=src/'artifacts'
out=here/'artifacts'
N=2048
# Observe the roots before the frozen physical filters. R00 uses accepted roots only.
spec=inspect.getsource(arc.poles)
needle='der=np.polyder(den)'
assert spec.count(needle)==1
before=[]
env=dict(vars(arc),before=before)
exec(compile(spec.replace(needle,needle+';before.append((k,rr,der,num,limit))'),'sk_trace','exec'),env)
arc.poles=env['poles']
def gz(path,items):
    with gzip.open(path,'wt',newline='',encoding='utf8',compresslevel=5) as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader();writer.writerows(items)
def getroots(accepted):
    original={m.ident(a):a for a in accepted}
    rows=[];ok=set()
    for k,rr,der,num,limit in before:
        for i in np.flatnonzero((rr.imag>0)&(abs(rr)>0)):
            z=rr[i];s=512*np.log(z)
            fn=abs(s)/(2*np.pi);d=-s.real/abs(s);fd=s.imag/(2*np.pi)
            ident=f'{k}:{i}';q=original.get(ident)
            if q is not None:
                why='ok';ok.add(ident);fd=m.proto(q)[0]
            elif abs(z)>=1:why='unstable'
            elif not 10<=fn<=220:why='band'
            elif not 0<d<1:why='damping'
            elif abs(np.polyval(der,z))<=1e-14:why='derivative'
            else:
                assert abs(np.polyval(num,z)/np.polyval(der,z)/z)<limit
                why='residue'
            rows.append(dict(root=ident,order=k,fd=fd,fn=fn,zeta=d,why=why,
                 real=q['residue_real'] if q else '',imag=q['residue_imag'] if q else ''))
    assert ok==set(original) and len(before)==len(arc.ORDERS)
    return rows
def trajectory(x):
    before.clear();m.grab.roots=[]
    h,info=x
    ps=rd.detect(h,info)[0]
    acc=m.grab.roots
    roots=getroots(acc)
    chains,edges=m.relink(acc,arc.pole_distance)
    assert chains==m.original(acc,'sweep')
    current=[];members={};used=[]
    for j,(c,p) in enumerate(zip(chains,ps,strict=True)):
        assert abs(m.proto(c)[0]-p['fd'])<1e-10
        eligible=bool(rd.eligible([p['fd']],info['mask'],'full')[0])
        keep=eligible and p['score']>=m.cut
        if keep:used.append(j)
        current.append(dict(**p,eligible=int(eligible),keep=int(keep),steps=c['orders'],members=c['member_poles'],margin=p['score']-m.cut))
        for r in c['member_poles'].split(','):members[r]=j
    succ=dict(edges)
    for r in roots:r.update(next=succ.get(r['root'],''),chain=members.get(r['root'],-1))
    return roots,current,used

def runlen(orders):
    best=a=0
    for i in arc.ORDERS:
        a=(a+1 if i in orders else 0);best=max(best,a)
    return best

def grid(rr):
    idx=defaultdict(list)
    for r in rr:idx[r['order']].append(r)
    return idx
def local_edges(rr):
    # Longest possible paths, preserving adjacency. No chain refit or alternative reports.
    idx=grid(rr);ec=Counter();dp={};mx=[0]*7
    masks=(1,3,7,6,5,0,8)
    for order in arc.ORDERS:
        for z in idx.get(order,[]):
            lengths=[1]*len(masks)
            for p in idx.get(order-2,[]):
                f=arc.relative(p['fn'],z['fn'])
                d=arc.relative(p['zeta'],z['zeta'])
                r=arc.relative(complex(p['real'],p['imag']),complex(z['real'],z['imag']))
                flags=int(f>.005)+2*int(d>.10)+4*int(r>.15)+8*int(p['next']!=z['root'])
                ec['edges']+=1
                for key,bit in [('freq',1),('damp',2),('residue',4)]:ec[key]+=int(bool(flags&bit))
                ec['pass']+=int(flags&7==0)
                for i,b in enumerate(masks):
                    if not flags&b:lengths[i]=max(lengths[i],dp[p['root']][i]+1)
            mx=[max(a,b) for a,b in zip(mx,lengths)]
            dp[z['root']]=lengths
    return dict(zip(['f_only','no_residue','full','no_freq','no_damp','continuous','assigned'],mx))|{'edge_'+k:ec[k] for k in ('edges','freq','damp','residue','pass')}

def distinct(a,b):
    return bool(a and b and len(set(a)|set(b))>=2)
def window(t,rows):
    return [z for z in rows if abs(z['fd']-t)<=1.]
def best(rows,key):
    return max([r[key] for r in rows],default=None)
def detail(j,fd,weak,truth,roots,chains,linked):
    t=fd[j];raw=window(t,roots)
    rr=[r for r in raw if r['why']=='ok']
    cc=window(t,chains);valid=[c for c in cc if c['eligible']]
    reported=[c for c in cc if c['keep']]
    touches={r['chain'] for r in rr if r['chain']>=0}
    ed=local_edges(rr)
    assert ed['assigned']<=ed['full']<=ed['continuous']
    if j in linked:stage='hit'
    elif reported:stage='matching'
    elif valid:stage='score'
    elif cc:stage='band'
    elif touches:stage='representative'
    elif not rr:stage='rejected' if raw else 'no_root'
    elif ed['continuous']<3:stage='fragment'
    elif ed['full']<3:stage='stability'
    else:stage='link_competition'
    q=linked.get(j)
    keep_ids={c['candidate'] for c in cc}
    return dict(index=j,fd=t,weak=int(weak[j]),near=int(any(abs(t-fd[k])<=4 and abs(k-j)==1 for k in truth)),
        stage=stage,hit=int(j in linked),matched=q if q is not None else -1,raw=len(raw),root=len(rr),
        rejected='|'.join(sorted({r['why'] for r in raw if r['why']!='ok'})),orders=len(grid(rr)),
        touch=len(touches),chain=len(cc),valid=len(valid),report=len(reported),
        driftin=int(bool(keep_ids-touches)),driftout=int(bool(touches-keep_ids)),
        score=best(valid,'score'),longest=best(valid,'orders'),strength=best(valid,'fitted_energy_norm_ratio'),
        **ed)
def pair(i,fd,roots,chains,linked):
    j=i+1
    a,b=fd[i],fd[j]
    x,y=window(a,roots),window(b,roots)
    rx,ry=grid(x),grid(y)
    def double(left,right,ok):
        return distinct([r['root'] for r in left if not ok or r['why']=='ok'],[r['root'] for r in right if not ok or r['why']=='ok'])
    def seq(ok):return [k for k in arc.ORDERS if double(rx[k],ry[k],ok)]
    v=seq(True)
    c,d=window(a,chains),window(b,chains)
    def ids(seq,action=None):return [p['candidate'] for p in seq if not action or p[action]]
    has=distinct(ids(c),ids(d));ready=distinct(ids(c,'eligible'),ids(d,'eligible'))
    final=distinct(ids(c,'keep'),ids(d,'keep'))
    hit=i in linked and j in linked
    if hit:stage='hit'
    elif final:stage='matching'
    elif ready:stage='score'
    elif has:stage='band'
    elif v:stage='chain'
    elif double(x,y,True):stage='different_orders'
    elif any(r['why']=='ok' for r in x) and any(r['why']=='ok' for r in y):stage='shared_root'
    else:stage='missing_root'
    return dict(index=i,fd=a,second=b,gap=b-a,stage=stage,hit=int(hit),left=int(i in linked),right=int(j in linked),
        raw=len(seq(False)),root=len(v),run=runlen(v),chain=int(has),valid=int(ready),report=int(final),
        common_chain=int(bool(c and d and not has)),chain_no_dual_root=int(has and not v))

def one(job):
    p,w=job
    info=rd.setup(*(k*p['impulse'] for k in m.mech.acquisition()[7:9]))
    valid=info['mask']
    h={k:rd.conform(a.astype(float),info) for k,a in w.items()}
    norm=np.linalg.norm;band_errors={}
    for k,mask in [('CC',m.freq>=21),('P1',m.freq<=19)]:
        sel=mask&valid
        band_errors[k]=float(norm(h['F'][sel]-h[k][sel])/norm(h[k][sel]))
    result={}
    fd=np.array(p['fd_hz'])
    peak=np.array(p['isolated_h_peak']);weak=peak<=.2*peak.max()
    for method in w:
        roots,chains,used=trajectory((h[method],info))
        poles=[chains[z] for z in used]
        st,links,goals,ix=rd.score_modes(p,poles,valid,'full',m.cut)
        assert len(ix)==len(used)
        linked={i:used[j] for i,j in links}
        for c in chains:c['target']=-1
        for j,k in linked.items():chains[k]['target']=j
        modes=[detail(i,fd,weak,goals,roots,chains,linked) for i in goals]
        pairs=[pair(i,fd,roots,chains,linked) for i in goals if i+1 in goals and fd[i+1]-fd[i]<=4]
        assert st['hits']==sum(q['hit'] for q in modes)
        assert st['near_pairs_both']==sum(q['hit'] for q in pairs)
        result[method]=dict(roots=roots,chains=chains,modes=modes,pairs=pairs)
    return result,band_errors

def verify(folder,expected):
    assert m.sha(folder/'OK.json')==expected
    ok=m.read(folder/'OK.json')
    for p,h in ok['files'].items():assert m.sha(folder/p)==h
    return ok
def replay(tier):
    dst=out/tier
    summ=m.read(old/'summary/OK.json')
    assert summ['structures']==512 and summ['observations']==2048
    for f,h in summ['code'].items():assert m.sha(src/f)==h
    trace=[];errors=defaultdict(float);diff=defaultdict(float)
    n=0;nev=0;nrec=0
    with ProcessPoolExecutor(max_workers=2) as pool:
        for tag in ['P'+tier+str(k) for k in range(4)]:
            folder=old/tag;sc=old/('s'+tag)
            h1,h2=summ['hashes'][tag]
            inp=verify(folder,h1);hist=verify(sc,h2)
            assert hist['source']==h1 and hist['reader']==m.cut
            assert inp['teacher']==summ['teacher'] and inp['calibration']==summ['calibration']
            ps=m.read(folder/'parents.json')
            ids=[p['id'] for p in ps]
            assert len(set(ids))==32
            def ident(r):return r['id'],r['noise'],int(r['rep']),r['method']
            records={ident(r):r for r in m.rows(sc/'records.csv')}
            events=defaultdict(list)
            for row in m.rows(sc/'events.csv'):events[ident(row)].append(row)
            rootrows=[]
            for noise in 'DL':
                for rep in [0,1]:
                    with np.load(folder/f'{noise}{rep}.npz') as a:
                        assert a['ids'].tolist()==ids
                        data={k:a[k].astype(float) for k in ('P1','CC','F')}
                    jobs=[(p,{k:y[i] for k,y in data.items()}) for i,p in enumerate(ps)]
                    for p,(z,be) in zip(ps,pool.map(one,jobs),strict=True):
                        for k,v in be.items():errors[k]=max(errors[k],v)
                        assert max(be.values())<1e-10
                        for method,logs in z.items():
                            key=dict(id=p['id'],tier=tier,st=p['stratum'],noise=noise,rep=rep,method=method)
                            pid=ident(key)
                            ref=events[pid];rr=records[pid]
                            use=[c for c in logs['chains'] if c['keep']]
                            assert len(use)==int(rr['reported'])==len(ref)
                            for a,c in zip(ref,use,strict=True):
                                assert int(a['target'])==c['target'] and int(a['orders'])==c['orders']
                                for k in ['fd','alpha','score']:
                                    d=abs(float(a[k])-c[k])
                                    assert d<=1e-7,(pid,k,d)
                                    diff[k]=max(diff[k],d)
                                nev+=1
                            hits={q['index'] for q in logs['modes'] if q['hit']}
                            assert hits=={int(i) for i in rr['matched'].split('|') if i}
                            assert int(rr['near_pairs_both'])==sum(q['hit'] for q in logs['pairs'])
                            assert int(rr['strong_hit'])==sum(q['hit'] for q in logs['modes'] if not q['weak'])
                            nrec+=1
                            rootrows.extend(dict(**key,**row) for row in logs.pop('roots'))
                            trace.append((key,logs))
                    n+=32
            gz(dst/(tag+'.csv.gz'),rootrows)
            print('completed',tag,n,nrec,nev,'reports',dict(diff),flush=True)
    assert n==512 and nrec==1536
    for f in ['modes','pairs','chains']:
        m.table(dst/(f+'.csv'),[dict(**k,**v) for k,t in trace for v in t[f]])
    files=[Path(__file__),here/'PROTOCOL.md',Path(rd.__file__),Path(m.mech.__file__),Path(arc.__file__),Path(m.__file__),
           m.legacy/'blind.py',m.legacy/'cache.py',old/'summary/OK.json']
    m.save(dst/'OK.json',dict(records=nrec,events=nev,observation_count=n,nfe=0,maxdiff=dict(diff),spectral_error=dict(errors),
          inputs={str(p.relative_to(here.parent.parent)):m.sha(p) for p in files},
          files={p.name:m.sha(p) for p in dst.iterdir() if p.name.endswith(('.gz','.csv'))}))

if __name__=='__main__':replay(sys.argv[1])
