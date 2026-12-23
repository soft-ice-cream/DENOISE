"""Aggregate after scoring. Repetitions, initializations, band measurements and draws are not parents."""
from pathlib import Path
import numpy as np,collections,sys
import modal as m
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent/'artifacts'
dst=root/'summary'
dst.mkdir()
pp=m.check()
strata=sorted(set(p['stratum'] for p in pp))
ix=[np.array([i for i,p in enumerate(pp) if p['stratum']==s]) for s in strata]
assert list(map(len,ix))==[16]*4
rng=np.random.default_rng(271430)
weights=np.zeros((10000,64))
for i in ix:weights[:,i]=rng.multinomial(len(i),np.ones(len(i))/len(i),10000)/64
acc=collections.defaultdict(list);diag=[];cost=[];valid=[];controls=[]
fields=['mse','band','frf','local','high_abs','boundary_mse','b0','b1','b2','b3','b4','b5','f1','hits','recall','extras','weak_hit','near_pairs_both','high_hit']
for n in ['D','L','HF','COMB','W']:
    local=[];sens=[]
    for rep in '01':
        f=root/(n+rep);scores=root/('v'+n+rep)
        meta=m.read(f/'OK.json')
        for dr in [f,scores]:
            for k,h in m.read(dr/'OK.json')['files'].items():assert m.sha(dr/k)==h
        if meta['unsupported']:continue
        for row in m.rows(scores/'metrics.csv'):
            lab=row['model'];lab=lab[:2] if lab[:2] in ['AS','BS'] else lab
            acc[n,row['reader'],lab,row['id']].append(np.array([float(row[k]) for k in fields]))
        cost.append(dict(noise=n,rep=rep,lo=meta['std'][0],hi=meta['std'][1],condition=meta['cond'],P1_max=meta['P1_max'],
             J_sec=meta.get('J_with_checks_seconds'),OU_sec=meta.get('chain_seconds'),**meta['bill']))
        if n=='W':
            z=np.load(f/'outputs.npz')
            controls.append(np.max(abs(z['J']-z['Langevin'])))
        else:
            local+=m.rows(f/'diagnostics.csv')
            sens+=m.rows(f/'sensitivity.csv')
    if not any(k[0]==n for k in acc):continue
    valid.append(n)
    if local:
        assert len(local)==128
        stats={}
        for k in local[0]:
            if k=='id':continue
            u=np.array([float(v[k]) for v in local]);assert np.isfinite(u).all()
            stats.update({k+'_median':np.median(u),k+'_max':u.max(),k+'_p90':np.quantile(u,.9)})
            if k=='min_curvature':stats['negative']=int((u<0).sum())
            if k=='resid':stats['large_resid']=int((u>.01).sum())
        for dt in ['0.25','0.5']:
            for k in ['delta','closure','Rhat']:
                stats[k+dt]=np.median([float(q[k]) for q in sens if float(q['h'])==float(dt)])
        diag.append(dict(noise=n,**stats))
assert {'D','L','W'}<=set(valid) and max(controls)==0
m.table(dst/'audit.csv',diag);m.table(dst/'compute.csv',cost)
summary=[];pairs=[];per=[];strows=[]
def combine(n,r):
    data={}
    for method in sorted(set(k[2] for k in acc)):
        rows=[]
        for p in pp:
            values=acc[n,r,method,p['id']]
            assert len(values)==(6 if method in ['AS','BS'] else 2)
            rows.append(np.mean(values,0))
        data[method]=np.array(rows)
    return data
matrix={}
for r in ('R00','R11'):
    for n in valid:matrix[n,r]=combine(n,r)
    matrix['DL',r]={k:(v+matrix['L',r][k])/2 for k,v in matrix['D',r].items()}
for (n,r),data in matrix.items():
    for method,values in data.items():
        keys=dict(noise=n,reader=r,method=method)
        summary.append(dict(**keys,**dict(zip(fields,values.mean(0)))))
        for s,ind in zip(strata,ix):strows.append(dict(**keys,stratum=s,**dict(zip(fields,values[ind].mean(0)))))
        per.extend(dict(**keys,id=p['id'],**dict(zip(fields,row))) for p,row in zip(pp,values))
    for a in ('J','Langevin'):
        for b in ['P1','P4C','BS','Wiener','LMMSE','WhiteHi' if a=='J' else 'WhiteLo']+(['J'] if a=='Langevin' else []):
            av=data[a];bv=data[b];d=av-bv
            boot=weights@d
            for j,k in enumerate(fields):
                x=d[:,j];l,u=np.quantile(boot[:,j],[.025,.975])
                pairs.append(dict(noise=n,reader=r,method=a,reference=b,metric=k,delta=x.mean(),lo=l,hi=u,
                   relative_delta=x.mean()/bv[:,j].mean() if bv[:,j].mean()!=0 else '',less=int((x<0).sum()),equal=int((x==0).sum()),greater=int((x>0).sum())))
for k,v in [('main',summary),('pairs',pairs),('by_parent',per),('by_stratum',strows)]:m.table(dst/(k+'.csv'),v)
# Differences and CIs, same signs across methods. No averaging across noise laws.
fig,axes=plt.subplots(1,3,figsize=(13,4.9),layout='constrained')
grp=[k for k in ['DL','D','L','HF','COMB'] if (k,'R00') in matrix]
for ax,(field,title,factor) in zip(axes,[('mse','Waveform MSE difference (x1000)',1000),('frf','Complex FRF error difference (pp)',100),('f1','Modal F1 difference (pp)',100)]):
    for a,off,color in [('J',-.13,'#006f80'),('Langevin',.13,'#be5108')]:
        q=[next(x for x in pairs if x['noise']==n and x['reader']=='R00' and x['reference']=='P1' and x['method']==a and x['metric']==field) for n in grp]
        pos=np.arange(len(grp))+off
        for j,x in enumerate(q):ax.plot(np.array([x['lo'],x['hi']])*factor,[pos[j]]*2,lw=2,color=color)
        ax.scatter([x['delta']*factor for x in q],pos,s=32,label=a,color=color,zorder=4)
    ax.axvline(0,ls='--',color='0.3',lw=1);ax.set_yticks(np.arange(len(grp)),grp);ax.invert_yaxis()
    ax.set_title(title,fontsize=11);ax.grid(axis='x',alpha=.16)
    ax.set_xlabel('Higher is better' if field=='f1' else 'Lower is better')
axes[0].legend(frameon=False,loc='best',fontsize=9)
fig.suptitle('Change from frozen P1  |  64 paired parents, 95% stratified bootstrap  |  R00',fontsize=14)
fig.savefig(dst/'paired.png',dpi=160);plt.close(fig)
m.done(dst,parents=64,replicas=2,n_boot=10000,seed=271430,valid=valid,rows=len(summary),comparisons=len(pairs),max_identity_gap=max(controls))
print('Finished',len(summary),valid)
