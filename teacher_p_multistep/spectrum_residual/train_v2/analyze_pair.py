"""Stage B1 paired parent contrasts, predeclared gates and diagnostics. Offline."""
import numpy as np
import matplotlib.pyplot as plt
import modal as m
import sys,collections,itertools
from pathlib import Path
dst=Path(__file__).resolve().parent/'artifacts'
d=dst/'summary'
parents=m.check()
names=[p['id'] for p in parents]
assert [p['stratum'] for p in parents]==list(np.repeat(np.arange(1,5),16))
def verify(z):
    q=m.read(z/'OK.json')
    for k,h in q['files'].items():assert m.sha(z/k)==h
    return q
fit=verify(dst/'fit')
for p in fit['checkpoints']:assert m.sha(dst/'fit'/p['path'])==p['sha256']
hh=fit['checkpoints'][-1]['sha256']
assert hh!=fit['checkpoints'][0]['sha256']
import hashlib
assert hashlib.sha256(np.load(dst/'fit'/'verified.npy').tobytes()).hexdigest()==fit['clean']
assert len(set(fit['init'].values()))==3
design=m.rows(dst/'fit'/'design.csv')
assert len(design)==6144 and sum(bool(r['beta']) for r in design)==1536
assert all(abs(float(r['trace_per_dim'])-1)<1e-12 for r in design)
gstat={k:float(np.mean([float(r[k]) for r in design])) for k in ['gA','gB','sigma']}
train=m.rows(dst/'fit'/'training.csv')
assert len(train)==512 and all(v['A']==r['batch_sha'] and v['idx']==r['indices'] for v,r in zip(train,m.rows(m.ref/'training.csv'),strict=True))
base=['P1','P4C','Spec','Frac','raw']
models=['AS','AF','BS','BF']
features=['mse','frf','f1','hits','extras','near_pairs_both','weak_hit','strong_hit','high_hit','local','boundary_mse']+['b'+str(i) for i in range(6)]
db=collections.defaultdict(dict)
routes=collections.defaultdict(list)
def add(r):
    n,l,j=r['noise'],r['level'],r['reader']
    if j not in ('R00','R11'):return
    key=n,l,j,r['method']
    unit=r['id'],int(r['rep']),int(r.get('init',-1))
    assert unit not in db[key]
    db[key][unit]=[float(r[f]) for f in features]
    if j=='R00' and r['method']=='P1':routes[n,l].append(r)
nfe=0;checks=0;nfits=0;source={}
for part in ['old','high','more','side']:
    for rep in ['0','1']:
        z=dst/(part+rep)
        q=verify(z)
        assert q['weights']==hh and q['teacher_nfe']==0
        for k,h in q['inputs'].items():assert m.sha(m.out/k)==h
        nfe+=q['head_nfe'];checks+=q['reader_check'];nfits+=q['nfits']
        source[z.name]=m.sha(z/'OK.json')
        for r in m.rows(z/'metrics.csv'):add(r)
reuse=0;reader_delta=[]
for z in sorted(dst.glob('*/reader_delta.csv')):
    reuse+=m.read(z.parent/'OK.json')['head_nfe_reused']
    reader_delta.extend(m.rows(z))
assert len(reader_delta)==13*128*2*5
diagnostics=[]
for n,l,k,lab in sorted(set((r['noise'],r['level'],r['method'],r['reader']) for r in reader_delta)):
    tmp=[r for r in reader_delta if (r['noise'],r['level'],r['method'],r['reader'])==(n,l,k,lab)]
    assert len(tmp)==128
    diagnostics.append(dict(noise=n,level=l,method=k,reader=lab,changed=sum(abs(float(v['f1']))>1e-12 for v in tmp),
       hits=sum(float(v['hits']) for v in tmp),extras=sum(float(v['extras']) for v in tmp),delta_f1=np.mean([float(v['f1']) for v in tmp]),
       max_mse=max(abs(float(v['mse'])) for v in tmp),max_frf=max(abs(float(v['frf'])) for v in tmp)))
m.table(d/'reader_sensitivity.csv',diagnostics)
assert nfe==13*128*12 and checks==13*128*2 and len(routes)==13
assert len(db)==13*2*9
def vec(n,l,r,k,seed=None):
    parts=['D','L'] if n=='DL' else [n]
    ss=([seed] if seed!=None else range(3)) if k in models else [-1]
    return np.array([[db[n0,l,r,k][pid,rep,si] for n0 in parts for rep in [0,1] for si in ss] for pid in names]).mean(1)
rng=np.random.default_rng([2026122117,111])
boot=np.column_stack([rng.multinomial(16,[1/16]*16,10000) for _ in range(4)])/64
def ci(z):return np.quantile(z,[.025,.975])
summary=[];paired=[];details=[];flow=[];by_seed=[];sub=[];checklist=[];notable=[]
for (n,l),records in sorted(routes.items()):
    nums=[float(r['sigma']) for r in records]
    assert len(nums)==128
    flow.append(dict(noise=n,level=l,records=len(nums),raw=sum(r['route']=='raw' for r in records),
                 train_low=sum(v<.02 for v in nums),train_high=sum(v>.14 for v in nums),P4_revert=sum(r['route']=='P4' for r in records),
                 snr_med=np.median([float(r['snr']) for r in records]),smin=min(nums),smax=max(nums)))
def averaged(info,v):
    return dict(**info,**dict(zip(features,v.mean(0))))
for n,l in sorted([*routes,('DL','fix')]):
    for r in ['R00','R11']:
        info=dict(noise=n,level=l,reader=r)
        V={k:vec(n,l,r,k) for k in base+models}
        for k,v in V.items():
            assert np.isfinite(v).all()
            assert np.max(abs(v[:,0]-v[:,-6:].sum(1)))<1e-10
            if n=='W' and k in models:assert np.allclose(v,V['P1'],rtol=0,atol=1e-12)
            summary.append(averaged(dict(**info,method=k),v))
            for t,x in enumerate(v.reshape(4,16,-1),1):sub.append(averaged(dict(**info,method=k,st=t),x))
            if k in models:
                for i,seed in enumerate(fit['seeds']):by_seed.append(averaged(dict(**info,method=k,seed=seed),vec(n,l,r,k,i)))
            if n in ['DL','HF'] and l=='fix':
                for j,p in enumerate(names):details.append(dict(**info,id=p,method=k,**dict(zip(features,v[j]))))
        for a,b in [('BS','AS'),('BS','P1'),('BS','BF'),('BS','P4C'),('BS','Spec'),('BF','AF'),('AS','AF'),('AS','Spec')]:
            va=V[a];vb=V[b]
            delta=va-vb
            sim=boot@delta
            for j,f in enumerate(features):
                lo,hi=ci(sim[:,j])
                item=dict(**info,method=a,base=b,metric=f,diff=delta[:,j].mean(),lo=lo,hi=hi,
                    inc=int(np.sum(delta[:,j]>1e-12)),dec=int(np.sum(delta[:,j]<-1e-12)))
                if f in ('mse','frf','local'):
                    item['pct']=100*item['diff']/vb[:,j].mean()
                    item['pct_lo'],item['pct_hi']=ci(100*sim[:,j]/(boot@vb[:,j]))
                paired.append(item)
        if n in ['HF','DL'] and l=='fix':
            for k in ['AS','P1','BF','P4C']:
                diff=V['BS']-V[k]
                check=dict(**info,base=k,mse_lower=diff[:,0].mean()<0,frf_lower=diff[:,1].mean()<0,
                     f1_higher=diff[:,2].mean()>0,low_order_f1_pp=100*diff[:16,2].mean(),near_f1_pp=100*diff[32:48,2].mean(),
                     near_double_per_record=diff[32:48,5].mean(),weak_hits_per_record=diff[:,6].mean(),extras_per_record=diff[:,4].mean())
                checklist.append(check)
            for a,b in [('BS','AS'),('BS','P1')]:
                for st,sl in [(1,slice(0,16)),(2,slice(16,32)),(3,slice(32,48)),(4,slice(48,None))]:
                    v=(V[a]-V[b])[sl,:7]
                    sim=(64/16)*boot[:,sl]@v
                    for jj in [2,4,5,6]:
                        lo,hi=ci(sim[:,jj])
                        notable.append(dict(**info,st=st,method=a,base=b,metric=features[jj],diff=v[:,jj].mean(),lo=lo,hi=hi))
for filename,v in [('main',summary),('pairs',paired),('strata',sub),('seeds',by_seed),('routes',flow),('parent',details),('checklist',checklist),('subgroup_effects',notable)]:
    m.table(d/(filename+'.csv'),v)
colors={'P1':'#515a6a','AS':'#bf5424','BS':'#006d79','BF':'#8663a8','P4C':'#3a72b9'}
def value(n,l,r,k,f):return vec(n,l,r,k).mean(0)[features.index(f)]
def config(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','figure.dpi':150})
fig,axes=plt.subplots(2,2,figsize=(11,7.6),layout='constrained')
for ax,(key,scale,label,lab) in zip(axes.flat,[('mse',1e3,'Waveform MSE  × 1000','R00'),('frf',100,'Relative complex FRF error (%)','R00'),('f1',100,'R00 modal F1 (%)','R00'),('f1',100,'R11 modal F1 (%)','R11')]):
    for k,c in colors.items():
        yy=[value('HF',str(z),lab,k,key)*scale for z in [0,5,10,15]]
        ax.plot([0,5,10,15],yy,marker='o',color=c,label=k,linewidth=2,ms=4)
    config(ax);ax.set_xticks([0,5,10,15]);ax.set_title(label,loc='left');ax.set_xlabel('Nominal SNR (dB)')
axes[0,0].legend(ncol=3,frameon=False,fontsize=8)
fig.suptitle('HF-ACC   |   64 development parents, two replicas, mean over initializations',fontsize=14)
fig.savefig(d/'hf_sweep.png');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,6.3),layout='constrained',sharey=True)
cond=['HF','D','L','DL','COMB','PINK','LF','M','REAL']
for ax,f,label in zip(axes,['mse','frf','f1'],['MSE change (%)','Complex FRF change (%)','R00 F1 change (pp)']):
    ax.axvline(0,color='#747c86',linewidth=1)
    for base0,off,c in [('AS',.12,colors['AS']),('P1',-.12,colors['P1'])]:
        for i,n in enumerate(cond):
            z=next(v for v in paired if v['noise']==n and v['level']=='fix' and v['reader']=='R00' and v['metric']==f and v['method']=='BS' and v['base']==base0)
            val,lo,hi=[100*z[t] for t in ['diff','lo','hi']] if f=='f1' else [z[t] for t in ['pct','pct_lo','pct_hi']]
            ax.plot([lo,hi],[i+off]*2,lw=1.75,c=c)
            ax.plot(val,i+off,'o',ms=4,c=c,label=('BS vs '+base0) if not i else None)
    config(ax);ax.set_title(label,loc='left');ax.set_yticks(range(len(cond)),cond)
    ax.set_xlabel('Better to the right' if f=='f1' else 'Better to the left')
axes[0].invert_yaxis();axes[0].legend(frameon=False,ncol=2,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.18))
fig.suptitle('Paired effects at fixed noise level   |   95% parent bootstrap',fontsize=14)
fig.savefig(d/'fixed_effects.png');plt.close(fig)
# Contrast of contrasts. Does the value of explicitly providing d change with training exposure?
inter=[]
for n,l in sorted([*routes,('DL','fix')]):
    for lab in ['R00','R11']:
        V={k:vec(n,l,lab,k) for k in models}
        dd=(V['BS']-V['BF'])-(V['AS']-V['AF'])
        for j,f in enumerate(features[:7]):
            a0,b0=ci(boot@dd[:,j])
            inter.append(dict(noise=n,level=l,reader=lab,metric=f,AS_AF=(V['AS']-V['AF'])[:,j].mean(),
                              BS_BF=(V['BS']-V['BF'])[:,j].mean(),contrast=dd[:,j].mean(),lo=a0,hi=b0))
m.table(d/'interaction.csv',inter)
fig,axes=plt.subplots(1,2,figsize=(10.3,4.1),layout='constrained')
for ax,n in zip(axes,['HF','DL']):
    a0=vec(n,'fix','R00','AS')[:,-6:];b0=vec(n,'fix','R00','BS')[:,-6:]
    dx=(b0-a0)*1e6
    q=dx.mean(0);lo,hi=np.quantile(boot@dx,[.025,.975],axis=0)
    ax.axhline(0,c='#575b68',lw=1)
    ax.bar(np.arange(6),q,color=np.where(q>0,'#bf5424','#006d79'),width=.68)
    ax.vlines(np.arange(6),lo,hi,colors='#273546',lw=1.3)
    ax.set_title(('HF-ACC' if n=='HF' else 'D/L')+'   |   fixed noise level',loc='left')
    ax.set_xticks(np.arange(6),['0–10','10–30','30–100','100–160','160–220','>220'],rotation=21)
    ax.set_ylabel('Band contribution to ΔMSE × 1e6')
    ax.set_xlabel('Frequency (Hz)')
    config(ax)
fig.suptitle('Expanded minus original training spectra   |   below zero is better',fontsize=13)
fig.savefig(d/'bands.png');plt.close(fig)
params={k:fit[k] for k in ['teacher','seeds','clean','data_seed','old_batches_equal','teacher_nfe','replaced','parameters','gate']}
params.update(head_eval=nfe,reused=reuse,teacher_eval=0,readouts_checked=checks,fit_count=nfits,inputs=source,checkpoints=[{k:z[k] for k in ['path','sha256','step','seen']} for z in fit['checkpoints']],
               training_averages=gstat,bootstrap_reps=10000,seed=[2026122117,111],trial_code=m.sha(Path(__file__)))
m.save(d/'compute.json',params)
m.done(d,**params)
print('Full verification complete',params)
