"""Paired estimates, parent resampling and single-stream sensitivity."""
from frozen import *
from collections import defaultdict,Counter
import matplotlib.pyplot as plt
dst=out/'summary';dst.mkdir()
parents=m.check();ids=[p['id'] for p in parents]
strata=sorted(set(p['stratum'] for p in parents))
indices=[np.flatnonzero([p['stratum']==z for p in parents]) for z in strata]
assert list(map(len,indices))==[16]*4
weights=np.zeros((10000,64));rng=np.random.default_rng(271450)
for j in indices:weights[:,j]=rng.multinomial(16,np.ones(16)/16,10000)/64
fields=['mse','frf','local','f1','extras','weak_hit','strong_hit','hits','reported','recall','near_pairs_both','complete','any_extra','high_abs']
mc_fields=['mixed_closure','warm_closure','mixed_drift','warm_drift','mixed_rhat','warm_rhat','signal_delta','delta2','cold_gap','pairedwarm_gap']
frequency_stats=defaultdict(lambda:np.zeros(6))
acc=defaultdict(list);mc=defaultdict(list);tr=defaultdict(list);switch=[];checks={};extra_moves=[]
for n in ['D','L','HF','COMB']:
    for rep in ['0','1']:
        tag=n+rep
        d=out/('s'+tag);new=out/('n'+tag)
        meta=m.read(new/'OK.json')
        checks[tag]={k:meta[k] for k in ['NFE','init_defect','cache_max','cache_rms','elapsed']}
        checks[tag]['reader_drift']=m.read(d/'OK.json')['replay_diff']
        for row in m.rows(chk(new/'mc.csv')):
            mc[n,row['id']].append([float(row[k]) for k in mc_fields])
        info=defaultdict(dict)
        for r in m.rows(chk(d/'records.csv')):
            pid=r['id'];lab=r['reader'];name=r['method']
            arr=np.array([float(r[k]) for k in fields])
            assert arr[4]+arr[7]==arr[8] and arr[5]+arr[6]==arr[7]
            if lab=='R00':info[pid][name]=arr
            acc[n,lab,'BS' if name.startswith('BS') else name,pid].append(arr)
        checks[tag]['round_f1_changes']=sum(int(z['original'][3]!=z['mixed'][3]) for z in info.values())
        ops=defaultdict(list)
        for row in m.rows(chk(d/'events.csv')):
            f=float(row['fd']);extra=(row['target']=='-1');method=row['method']
            if extra:ops[row['id'],method].append(f)
            near=int(min(abs(f-z) for z in [50,100,150])<=1)
            low=int(10<=f<20)
            frequency_stats[n,rep,row['id'],method]+=np.array([low*extra,low*(not extra),near*extra,near*(not extra),extra,not extra])
        for pid in ids:
            a=ops[pid,'mixed'];b=ops[pid,'warm'];g=match(a,b)
            assert len(a)==info[pid]['mixed'][4] and len(b)==info[pid]['warm'][4]
            switch.append(dict(noise=n,rep=rep,id=pid,removed=len(a)-len(g),added=len(b)-len(g),same=len(g)))
            for label,xx,used in [('mixed',a,g.keys()),('warm',b,g.values())]:
                for j,f in enumerate(xx):
                    extra_moves.append(dict(noise=n,rep=rep,id=pid,method=label,fd=f,paired_in_other=int(j in used)))
m.table(dst/'switch.csv',switch);m.table(dst/'extras.csv',extra_moves)
sub=[];metrics=[];pairs=[];by_parent=[];diags=[];path_summary=[];hist={}
def summarize(a,b,label,ref):
    d=a-b
    lo,hi=np.quantile(weights@d,[.025,.975],axis=0)
    for j,k in enumerate(fields):
        q=d[:,j]
        pairs.append(dict(noise=n,reader=lab,method=label,reference=ref,metric=k,delta=q.mean(),lo=lo[j],hi=hi[j],
            lower=int((q<0).sum()),equal=int((q==0).sum()),higher=int((q>0).sum())))
methods=['P1','P4C','BS','original','mixed','warm','cold2','warm2']
noises=['DL','D','L','HF','COMB']
for n in noises:
    ns=['D','L'] if n=='DL' else [n]
    cut=[a for a in switch if a['noise'] in ns]
    rowdiag=np.array([r for nn in ns for pid in ids for r in mc[nn,pid]])
    assert rowdiag.shape==(128*len(ns),len(mc_fields))
    ds=dict(zip(mc_fields,np.median(rowdiag,0)))
    ds.update({k:sum(a[k] for a in cut) for k in ['added','removed','same']})
    diags.append(dict(noise=n,**ds))
    for step in [1,6,12,24,36,48]:
        v=[r for nn in ns for rep in '01' for r in m.rows(chk(out/('n'+nn+rep)/'path.csv')) if int(r['step'])==step]
        path_summary.append(dict(noise=n,step=step,**{k:np.mean([float(x[k]) for x in v]) for k in ['state','prediction','low10_20','band']}))
    for lab in ['R00','R11']:
        matrices={}
        for method in methods:
            pool=[]
            for pid in ids:
                r=[v for nn in ns for v in acc[nn,lab,method,pid]]
                assert len(r)==2*len(ns)*(3 if method=='BS' else 1)
                z=np.mean(r,0)
                if lab=='R00':
                    fs=[frequency_stats[nn,rep,pid,k] for nn in ns for rep in '01' for k in (['BS0','BS1','BS2'] if method=='BS' else [method])]
                    assert np.allclose(np.mean(fs,0)[-2:],z[[4,7]])
                    z=np.r_[z,np.mean(fs,0)[:4]]
                pool.append(z)
            data=np.stack(pool)
            assert np.isfinite(data).all()
            matrices[method]=data
            key=dict(noise=n,reader=lab,method=method)
            nm=fields+(['extra10_20','hit10_20','extra_line','hit_line'] if lab=='R00' else [])
            metrics.append(dict(**key,**dict(zip(nm,data.mean(0)))))
            for i,u in enumerate(data):by_parent.append(dict(**key,id=ids[i],st=parents[i]['stratum'],**dict(zip(nm,u))))
            for st,idx in zip(strata,indices):
                sub.append(dict(**key,stratum=st,**dict(zip(nm,data[idx].mean(0)))))
        for alt,ref in [('warm','mixed'),('warm','P1'),('warm','P4C'),('warm','BS'),('warm2','cold2'),('mixed','P1')]:
            summarize(matrices[alt],matrices[ref],alt,ref)
            if lab=='R00':
                delta=matrices[alt][:,len(fields):]-matrices[ref][:,len(fields):]
                ci=np.quantile(weights@delta,[.025,.975],axis=0)
                for j,k in enumerate(nm[len(fields):]):
                    q=delta[:,j]
                    pairs.append(dict(noise=n,method=alt,reference=ref,reader=lab,metric=k,delta=q.mean(),lo=ci[0,j],hi=ci[1,j],
                        lower=int((q<0).sum()),equal=int((q==0).sum()),higher=int((q>0).sum())))
for label,rows in [('main',metrics),('pairs',pairs),('parents',by_parent),('strata',sub),('diagnostics',diags),('path',path_summary)]:
    m.table(dst/(label+'.csv'),rows)
# Separately record gains/losses per true mode and cross-replica agreement.
links=defaultdict(set)
for n in noises[1:]:
    for rep in '01':
        for r in m.rows(chk(out/('s'+n+rep)/'events.csv')):
            if r['method'] in ('P1','mixed','warm') and int(r['target'])>=0:
                links[n,r['id'],rep,r['method']].add(int(r['target']))
flips=[]
for n in noises[1:]:
    for p in parents:
        pid=p['id'];peak=p['isolated_h_peak']
        for j,a in enumerate(peak):
            f=dict(noise=n,id=pid,index=j,fd=p['fd_hz'][j],weak=int(a<=.2*max(peak)))
            for k in ['P1','mixed','warm']:
                for rep in '01':f[k+rep]=int(j in links[n,pid,rep,k])
            flips.append(f)
m.table(dst/'truth_by_replica.csv',flips)
totals=[]
for n in noises:
    for weak in [0,1]:
        rows=[f for f in flips if f['weak']==weak and f['noise'] in (['D','L'] if n=='DL' else [n])]
        data={k:sum(f[k+'0']*f[k+'1'] for f in rows) for k in ['P1','mixed','warm']}
        totals.append(dict(noise=n,weak=weak,**data,
          gained=sum(f['warm'+r]>f['mixed'+r] for f in rows for r in '01'),
          lost=sum(f['mixed'+r]>f['warm'+r] for f in rows for r in '01')))
m.table(dst/'retained.csv',totals)
# Display changes vs the actual paired rerun, never select or interpolate by method.
fig,ax=plt.subplots(1,3,figsize=(12.4,4.2),layout='constrained')
for axis,k,txt,fac in zip(ax,['extras','weak_hit','f1'],['Extra reports / record','Weak hits / record','Modal F1 (pp)'],[1,1,100]):
    for j,n in enumerate(noises):
        r=next(v for v in pairs if v['reader']=='R00' and v['metric']==k and v['noise']==n and v['reference']=='mixed' and v['method']=='warm')
        c='#025e65' if j==0 else '#47779b'
        axis.plot(np.array([r['lo'],r['hi']])*fac,[j,j],c=c,lw=2.8)
        axis.scatter(r['delta']*fac,j,color=c,s=41,zorder=3)
    axis.set_yticks(range(5),['D + L','D','L','HF','COMB']);axis.invert_yaxis()
    axis.set_title(txt);axis.axvline(0,lw=1,c='0.45',ls='--');axis.grid(axis='x',alpha=.17)
    axis.set_xlabel('Lower is better' if k=='extras' else 'Higher is better')
fig.suptitle('All P1 centres minus mixed centres   |   paired 95% intervals, 64 parents')
fig.savefig(dst/'effects.png',dpi=165);plt.close(fig)
fig,ax=plt.subplots(2,1,figsize=(11,6.6),layout='constrained')
raw=m.rows(chk(out/'audit'/'matched_reports.csv'))
for axis,sel,title in [(ax[0],['D','L'],'Sensor spectra (D + L)'),(ax[1],['COMB'],'Comb spectrum')]:
    for label,name,color in [('original','P1','#777777'),('mixed','Mixed centres','#c65420'),('warm','P1 centres','#046570')]:
        if label=='original':
            vals=[float(t['fd']) for t in raw if t['state']=='extra' and t['noise'] in sel and t['method']=='P1']
        else:
            vals=[r['fd'] for r in extra_moves if r['noise'] in sel and r['method']==label]
        axis.hist(vals,bins=np.arange(10,221,5),histtype='step',color=color,label=name,lw=2)
    axis.set_xlim(9,221);axis.set_title(title);axis.set_ylabel('Unmatched reports / 5 Hz')
    axis.legend(frameon=False);axis.grid(axis='y',alpha=.16)
ax[1].set_xlabel('Damped frequency (Hz)')
fig.savefig(dst/'extras.png',dpi=165);plt.close(fig)
m.done(dst,checks=checks,bootstrap=10000,seed=271450,parents=64,rows=len(by_parent),nfe=sum(r['NFE'] for r in checks.values()))
print('Finished',checks)
