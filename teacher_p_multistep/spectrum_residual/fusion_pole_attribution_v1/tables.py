"""Summarize paired losses and gains on archived R00 trajectories, no waveforms refitted."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict,Counter
from frozen_audit_v1 import modal as m
import gzip,csv
here=Path(__file__).resolve().parent
root=here/'artifacts'
out=root/'summary'
keys=('id','tier','noise','rep','index')
makekey=lambda r:tuple(r[k] for k in keys)
def pos(q):return int(q)>0
def region(r,ref):
    lo=float(r['fd'])-1;hi=float(r.get('second',r['fd']))+1
    return 'identical' if (ref=='P1' and hi<=19) or (ref=='CC' and lo>=21) else 'different'
def coarse(stage):
    if stage in ['no_root','rejected','shared_root','different_orders','missing_root']:return 'roots'
    if stage in ['chain','fragment','stability','representative','link_competition']:return 'chains'
    if stage in ['band','score']:return 'screen'
    assert stage in ['matching','hit'];return stage
def read():
    info={'source':{},'checked':{},'maxdiff':{},'band_error':{}}
    ms=defaultdict(dict);ps=defaultdict(dict)
    for t in '1234':
        p=root/t
        z=m.read(p/'OK.json')
        assert z['records']==1536 and z['nfe']==0
        info['source'][t]=m.sha(p/'OK.json')
        for k,v in z['files'].items():assert m.sha(p/k)==v
        for k,v in z['inputs'].items():assert m.sha(here.parent.parent/k)==v
        for key,name in [('maxdiff','maxdiff'),('spectral_error','band_error')]:
            for k,v in z[key].items():info[name][k]=max(info[name].get(k,0.),v)
        cc=m.rows(p/'chains.csv')
        info['checked'][t]=z['events']
        assert sum(pos(c['keep']) for c in cc)==z['events']
        for name,table in [('modes',ms),('pairs',ps)]:
            if name=='pairs' and not (p/'pairs.csv').exists():
                # m.table deliberately omits a file with zero rows. Verify no eligible pair from modes.
                assert 'pairs.csv' not in z['files']
                assert not any(pos(v['near']) for k,entries in ms.items() if k[1]==t for v in entries.values())
                info.setdefault('empty_pairs',[]).append(t)
                continue
            for r in m.rows(p/(name+'.csv')):
                q=makekey(r);assert r['method'] not in table[q]
                table[q][r['method']]=r
                assert (r['stage']=='hit')==pos(r['hit'])
    for k,z in ms.items():assert set(z)=={'P1','CC','F'}
    assert len(ms)==9728 and len(ps)==976 and all(len(v)==3 for v in ps.values())
    return info,ms,ps
def examine(ms,ps):
    result=[]
    for table in [ms,ps]:
        for key,tri in table.items():
            kind='pair' if table is ps else ('weak' if pos(tri['F']['weak']) else 'strong')
            for ref in ('P1','CC'):
                u,v=tri[ref],tri['F']
                a,b=int(u['hit']),int(v['hit'])
                delta=b-a
                direction={-1:'loss',1:'gain',0:'same_hit' if a else 'same_miss'}[delta]
                loser=v if delta<0 else u
                winner=u if delta<0 else v
                stage=loser['stage'] if delta else 'unchanged'
                rec=dict(**dict(zip(keys,key)),ref=ref,kind=kind,fd=v['fd'],second=v.get('second',''),near=v.get('near',''),
                    band=region(v,ref),ref_hit=a,F_hit=b,delta=delta,direction=direction,stage=stage,block=coarse(stage) if delta else 'unchanged',
                    ref_stage=u['stage'],F_stage=v['stage'],ref_orders=u.get('longest',''),F_orders=v.get('longest',''),
                    ref_score=u.get('score',''),F_score=v.get('score',''),ref_roots=u['root'],F_roots=v['root'],
                    ref_chains=u['chain'],F_chains=v['chain'],ref_report=u['report'],F_report=v['report'])
                if kind=='pair':
                    for i,s in enumerate(('left','right')):
                        k=key[:-1]+(str(int(key[-1])+i),)
                        for name,lab in [(ref,'ref'),('F','F')]:
                            e=ms[k][name]
                            rec[s+'_'+lab]=e['stage'];rec[s+'_'+lab+'_weak']=e['weak']
                            assert e['hit']==tri[name][s]
                if delta:
                    for z in ('raw','orders','full','no_residue','no_freq','no_damp','f_only','continuous','assigned','touch','longest','score','strength','common_chain','run','driftout','driftin'):
                        rec['miss_'+z]=loser.get(z,'')
                    rec['found_root']=winner['root']
                result.append(rec)
    return result
def summaries(items):
    by=defaultdict(list)
    for r in items:
        for s in ('all','tier_'+r['tier'],'noise_'+r['noise'],'band_'+r['band']):
            by[r['ref'],r['kind'],s].append(r)
    counts=[];stages=[];weaklinks=[]
    for (ref,kind,s),a in sorted(by.items()):
        b=dict(ref=ref,kind=kind,group=s)
        z=Counter(r['direction'] for r in a)
        counts.append(dict(**b,n=len(a),start=sum(r['ref_hit'] for r in a),end=sum(r['F_hit'] for r in a),
            gain=z['gain'],loss=z['loss'],net=z['gain']-z['loss'],parents=len({r['id'] for r in a}),
            loss_parents=len({r['id'] for r in a if r['delta']==-1}),gain_parents=len({r['id'] for r in a if r['delta']==1})))
        for term in ['block','stage']:
            for level in sorted({r[term] for r in a if r['delta']}):
                ds=[r for r in a if r[term]==level]
                c=Counter(r['direction'] for r in ds)
                stages.append(dict(**b,term=term,level=level,gain=c['gain'],loss=c['loss'],net=c['gain']-c['loss']))
        for direction in ['gain','loss']:
            ds=[r for r in a if r['direction']==direction]
            if not ds:continue
            meta=dict(**b,direction=direction,n=len(ds))
            if kind=='pair':
                tag='F' if direction=='loss' else 'ref'
                causes=Counter();missing=Counter()
                for r in ds:
                    cm=[]
                    for k in ['left','right']:
                        st=r[k+'_'+tag]
                        if st=='hit':continue
                        causes[st]+=1
                        cm.append('weak' if pos(r[k+'_'+tag+'_weak']) else 'strong')
                    missing['_'.join(sorted(cm))]+=1
                weaklinks.append(dict(**meta,shared=sum(pos(r['miss_common_chain']) for r in ds),
                    **{'miss_'+k:v for k,v in missing.items()},**{'member_'+k:v for k,v in causes.items()}))
            else:
                lo=[r for r in ds if r['stage']=='score']
                sl=[int(r['miss_longest']) for r in lo]
                fail=[r for r in ds if r['stage']=='stability']
                c={k:sum(int(r['miss_'+k])>=3 for r in fail) for k in ['no_residue','no_freq','no_damp','f_only']}
                weaklinks.append(dict(**meta,near=sum(pos(r['near']) for r in ds),n_screen=len(lo),
                    short3=sl.count(3),short4=sl.count(4),short5=sl.count(5),
                    stability=len(fail),**c,median_norders=float(np.median([int(r['miss_orders']) for r in ds]))))
    for kind,starts,stop in [('strong',[4751,4630],4693),('weak',[1880,1999],1968),('pair',[425,351],397)]:
        for ref,start in zip(['P1','CC'],starts):
            q=next(d for d in counts if d['kind']==kind and d['ref']==ref and d['group']=='all')
            assert q['start']==start and q['end']==stop
    return counts,stages,weaklinks
def gate_account(rows,ms):
    checks=[];aggregation={}
    for r in rows:
        if r['delta']==0:continue
        a,b=('F',r['ref']) if r['delta']<0 else (r['ref'],'F')
        k=makekey(r)
        for i in range(1+int(r['kind']=='pair')):
            key=k[:-1]+(str(int(k[-1])+i),)
            miss,got=ms[key][a],ms[key][b]
            assert pos(got['hit'])
            if pos(miss['hit']):continue
            f=miss['stage']
            n=miss['longest'];p=got['longest']
            if f=='score':
                assert int(n) in (3,4,5) and float(miss['score'])<m.cut
                f='run'+n
            if f=='stability':
                f='path_'+'_'.join([name for name in ('residue','freq','damp') if int(miss['no_'+name])>=3] or ['multiple'])
            checks.append(dict(id=r['id'],tier=r['tier'],noise=r['noise'],rep=r['rep'],ref=r['ref'],kind=r['kind'],
               unit_index=r['index'],index=key[-1],direction=r['direction'],fd=miss['fd'],weak=miss['weak'],
               missed_method=a,miss_stage=miss['stage'],subtype=f,miss_run=n,hit_best_run=p,
               miss_score=miss['score'],hit_best_score=got['score'],miss_norders=miss['orders'],hit_norders=got['orders']))
    m.table(out/'member_diagnosis.csv',checks)
    for ref in ('P1','CC'):
        for cat in ('pair','weak','strong'):
            for tag in ('all','3','4'):
                a=[r for r in checks if r['kind']==cat and r['ref']==ref and (tag=='all' or r['tier']==tag)]
                aggregation[ref+'/'+cat+'/'+tag]={k:[sum(r['direction']==d and r['subtype']==k for r in a) for d in ('loss','gain')] for k in sorted({r['subtype'] for r in a})}
    m.save(out/'subtypes.json',aggregation)
def stats(items):
    rng=np.random.default_rng(271705)
    ids=sorted({(r['tier'],r['id']) for r in items});assert len(ids)==512
    lookup={k:i for i,k in enumerate(ids)}
    assert Counter(t for t,p in ids)=={k:128 for k in '1234'}
    # Shared multiplicities for each simulated parent across methods, modes and paired endpoints.
    weights=np.hstack([rng.multinomial(128,np.ones(128)/128,10000) for _ in range(4)]).astype(float)
    metrics=['n','delta','roots','chains','screen','matching','gain','loss','ref_roots','F_roots','ref_chains','F_chains','ref_report','F_report','ref_hit','F_hit']
    tbl=[];parents=[]
    for ref in ['P1','CC']:
        for kind in ['strong','pair','weak']:
            val=np.zeros((512,len(metrics)))
            for r in items:
                if r['kind']!=kind or r['ref']!=ref:continue
                i=lookup[r['tier'],r['id']];d=r['delta']
                val[i]+=[1,d]+[d*int(r['block']==b) for b in metrics[2:6]]+[int(d>0),int(d<0)]+[int(pos(r[k])) for k in metrics[8:]]
            assert np.array_equal(val[:,1],val[:,2:6].sum(1))
            for (tier,name),u in zip(ids,val):
                parents.append(dict(ref=ref,kind=kind,tier=tier,id=name,**dict(zip(metrics,u.astype(int)))))
            for t in ['all','1','2','3','4']:
                msk=np.array([t=='all' or tt==t for tt,_ in ids])
                box=val[msk];a=box.sum(0)
                if not a[0]:continue
                sam=weights[:,msk]@box;sam=sam[sam[:,0]>0]
                for j,metric in enumerate(metrics[1:],1):
                    v=100*sam[:,j]/sam[:,0]
                    lo,hi=np.quantile(v,[.025,.975])
                    tbl.append(dict(ref=ref,kind=kind,tier=t,metric=metric,count=int(a[j]),n=int(a[0]),
                        parents=int(np.count_nonzero(box[:,0])),pct=100*a[j]/a[0],lo=lo,hi=hi,draws=len(v)))
    return tbl,parents

def draw(stages,stats):
    colors=['#bb4f34','#0d7775']
    fig,axs=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for ax,(ref,kind) in zip(axs.ravel(),[('P1','strong'),('P1','pair'),('CC','strong'),('CC','pair')]):
        rows={r['level']:r for r in stages if r['ref']==ref and r['kind']==kind and r['group']=='all' and r['term']=='block'}
        y=np.arange(4)
        for s,c,d in zip(('loss','gain'),colors,[-1,1]):
            z=np.array([rows.get(k,{}).get(s,0)*d for k in ['roots','chains','screen','matching']])
            bars=ax.barh(y,z,color=c,label=s.title())
            ax.bar_label(bars,labels=[str(abs(n)) if n else '' for n in z],padding=3)
        ax.set_yticks(y,['Root support','Stable chains','Final screen','Assignment'])
        ax.invert_yaxis();ax.set_title(('Strong modes' if kind=='strong' else 'Close pairs')+'   |   F vs '+ref,loc='left')
        ax.axvline(0,color='#334155',lw=.7);ax.margins(x=.19);ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0)
    axs[0,0].legend(ncols=2,loc='lower right',frameon=False)
    fig.suptitle('Where the missing side stops  /  counts per observation and target',fontsize=15)
    fig.savefig(out/'attribution.png',dpi=155);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,kind in zip(axs,['strong','pair']):
        y=np.arange(5)
        for j,ref in enumerate(['P1','CC']):
            z=[r for r in stats if r['kind']==kind and r['ref']==ref and r['metric']=='delta']
            ys=np.array([0 if r['tier']=='all' else int(r['tier']) for r in z])+(j-.5)*.23
            x=np.array([r['pct'] for r in z])
            ax.errorbar(x,ys,xerr=np.array([(r['pct']-r['lo'],r['hi']-r['pct']) for r in z]).T,fmt='o',ms=4,capsize=3,color=colors[j],label='F vs '+ref)
        ax.axvline(0,color='#334155',lw=.8)
        ax.set_yticks(y,['Pooled','1-2','3-6 separated','3-6 close','7-10'])
        ax.invert_yaxis();ax.set_title('Strong recall' if kind=='strong' else 'Close pair recovery')
        ax.set_xlabel('Difference (percentage points)')
        ax.spines[['right','top']].set_visible(False)
    axs[0].legend(loc='upper left',bbox_to_anchor=(0,-.17),frameon=False,ncols=2)
    fig.suptitle('Paired effect with 95% parent bootstrap intervals')
    fig.savefig(out/'paired.png',dpi=155);plt.close(fig)

def main():
    info,ms,ps=read()
    rows=examine(ms,ps)
    gate_account(rows,ms)
    counts,stages,detail=summaries(rows)
    intervals,parents=stats(rows)
    draw(stages,intervals)
    m.table(out/'comparisons.csv',rows)
    m.table(out/'flips.csv',[r for r in rows if r['delta']])
    for k,z in [('totals',counts),('attribution',stages),('detail',detail),('intervals',intervals),('parents',parents)]:m.table(out/(k+'.csv'),z)
    compact=dict(checks=info,counts=[r for r in counts if r['group']=='all'],
        details=[{k:v for k,v in r.items() if v!=0} for r in detail if r['group']=='all'],
        stages={ref+'/'+kind:{r['level']:[r['loss'],r['gain']] for r in stages if r['kind']==kind and r['ref']==ref and r['term']=='stage' and r['group']=='all'} for ref in ['P1','CC'] for kind in ['strong','pair','weak']},
        fixed=[r for r in counts if r['group']=='band_identical'],
        stats={ref+'/'+kind+'/'+tier:{r['metric']:[r['count'],r['n'],round(float(r['pct']),3),round(float(r['lo']),3),round(float(r['hi']),3)] for r in intervals if r['kind']==kind and r['ref']==ref and r['tier']==tier and (r['metric'] in ('delta','loss','gain') or (tier=='all'))} for ref in ['P1','CC'] for kind in ['strong','pair','weak'] for tier in ['all','1','2','3','4']})
    m.save(out/'digest.json',compact)
    m.done(out,code=m.sha(Path(__file__)),parents=512,methods=3,raw_observations=2048,mode_instances=len(ms),pairs=len(ps),seed=271705,nfe=0)
    print('Verified',len(ms),len(ps),len(rows),sum(info['checked'].values()))
if __name__=='__main__':main()
