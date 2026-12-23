"""Fixed primary contrasts, stratified paired uncertainty and physical protection metrics."""
from simulate import *
from evaluate import verify,methods
from collections import defaultdict
import matplotlib.pyplot as plt
s=out/'summary'
s.mkdir()
co,sha=locked()
data=[];changes=[];ps=[];archive={};obs_stream=set();paths=set()
power=design()
checks=defaultdict(float)
for tier in range(1,5):
    for block in range(4):
        tag=f'P{tier}{block}'
        inp=out/tag;dst=out/('s'+tag)
        raw=verify(inp);meta=verify(dst)
        assert meta['source']==m.sha(inp/'OK.json') and meta['code']==m.sha(here/'evaluate.py')
        assert raw['source']==start and raw['calibration']==sha and raw['teacher']==SHA and raw['protocol']==m.sha(here/'PROTOCOL.md')
        assert raw['code']==m.sha(here/'simulate.py') and raw['power']==power
        archive[tag]=[meta['source'],m.sha(dst/'OK.json')]
        ps+=m.read(inp/'parents.json')
        checks['frf']=max(checks['frf'],meta['max_frf_check'])
        for n in 'DL':
            info=raw['runs'][n]
            assert info['teacher']==SHA and info['source']==co['scales'][n]['source']
            assert info['law']==m.sha(m.base/'mechanical.py')
            for row in info['stats']:
                obs_stream.add(tuple(row['obs']));paths.add(tuple(row['path']))
                for k in ['roundtrip','drift_difference']:checks[k]=max(checks[k],row[k])
        data+=m.rows(dst/'records.csv')
        changes+=m.rows(dst/'changes.csv')
assert len(paths)==len(obs_stream)==64 and not paths&obs_stream
assert len(ps)==512 and len(data)==8192 and len(changes)==4096
hist=prior_data()
clean_check(ps,hist)
ids=[r['id'] for r in ps]
assert ids==[f'{split}-{st}-{i:03d}' for st in range(1,5) for i in range(128)]
# Exact overlap checks supplemented with rounded pole coordinates across hosts.
def geom(r):return tuple(np.round(np.r_[r['fd_hz'],r['alpha']],7))
old=[r for r in hist if 'fd_hz' in r and 'alpha' in r]
collisions={geom(r) for r in ps}&{geom(r) for r in old}
m.save(s/'panel.json',dict(previous=len(hist),known_modes=len(old),rounded_pole_overlap=len(collisions),
       ids=ids,hashes=[r['clean'] for r in ps],geometry=[r['geometry'] for r in ps]))
ordered=[(u,n,str(j)) for u in ids for n in 'DL' for j in (0,1)]
def series(rows,field):
    a={(r['id'],r['noise'],r['rep']):r for r in rows}
    assert len(rows)==len(a)==2048
    x=np.array([float(a[k][field]) for k in ordered]).reshape(512,2,2)
    assert np.isfinite(x).all()
    return x
raw_metrics=['f1','f1_R11','recall','frf','local','e_all','e_below','e_low','e_body','e_top','e_valid_band','any_extra','complete']
totals=['hits','n_eligible','weak_hit','weak_eligible','strong_hit','strong_eligible','near_pairs','near_pairs_both',
        'goals_low','hit_low','goals_other','hit_other','goals_high','hit_high','goals_twelve','hit_twelve',
        'extras','extra_low','extra_other','extra_twelve','empty','empty_false','empty_extras','reported']
metrics=raw_metrics+totals
vals={k:{f:series([r for r in data if r['method']==k],f) for f in metrics} for k in methods}
for k in methods:
    v=vals[k]
    for f in ['n_eligible','goals_low','goals_other','goals_high','goals_twelve','empty','weak_eligible','strong_eligible','near_pairs']:
        assert np.array_equal(v[f],vals['P1'][f]) and np.all(v[f]==v[f][:,:1,:1])
    assert np.allclose(v['f1'],2*v['hits']/(v['reported']+v['n_eligible']),atol=1e-14)
    assert np.allclose(v['e_all'],v['e_below']+v['e_low']+v['e_body']+v['e_top'],atol=1e-11)
    assert np.all(v['hit_low']+v['hit_other']==v['hits'])
rng=np.random.default_rng(271704)
W=np.hstack([rng.multinomial(128,np.ones(128)/128,10000) for i in range(4)])/512
def sub(v,n):
    return v if n=='DL' else v[:,['DL'.index(n)],:]
def ci(a,k,x):
    assert x.shape==(512,) and np.isfinite(x).all()
    b=W@x
    a[k]=x.mean()
    a[k+'_lo'],a[k+'_hi']=np.quantile(b,[.025,.975])
    if k=='f1':
        a['adjust_lo'],a['adjust_hi']=np.quantile(b,[.0125,.9875])
        a['parents_positive']=int((x>0).sum())
        a['parents_negative']=int((x<0).sum())
        a['parents_equal']=int((x==0).sum())
def add_rate(a,name,x,d):
    # Paired ratio, using identical true-event denominators across methods.
    b=W@d
    a[name]=float(x.sum()/d.sum()) if d.sum() else None
    y=(W@x)[b>0]/b[b>0]
    a[name+'_lo'],a[name+'_hi']=np.quantile(y,[.025,.975]) if len(y) else (None,None)
    a[name+'_valid']=len(y)
rates=dict(weak_rate=('weak_hit','weak_eligible'),strong_rate=('strong_hit','strong_eligible'),
  near_rate=('near_pairs_both','near_pairs'),low_rate=('hit_low','goals_low'),other_rate=('hit_other','goals_other'),
  twelve_rate=('hit_twelve','goals_twelve'),empty_rate=('empty_false','empty'))
tables=[];strata=[];counts=[];paired=[];ratios=[];parent=[];links=[];acc=[]
for n in ('D','L','DL'):
    nt=512*2*len(n)
    av={k:{f:sub(x,n).mean((1,2)) for f,x in v.items()} for k,v in vals.items()}
    for k,v in av.items():
        key=dict(noise=n,method=k,observations=nt)
        r=key.copy()
        for f in raw_metrics:ci(r,f,v[f])
        tables.append(r)
        for i,u in enumerate(ids):parent.append(dict(id=u,st=ps[i]['stratum'],noise=n,method=k,observations=nt//512,**{f:x[i] for f,x in v.items()}))
        counts.append(dict(**key,**{f:round(v[f].mean()*nt) for f in totals},
             parents12=int(np.count_nonzero(v['goals_twelve'])),parentslow=int(np.count_nonzero(v['goals_low'])),
             parentsempty=int(v['empty'].sum())))
        for j in range(4):
            ix=slice(128*j,128*(j+1))
            strata.append(dict(noise=n,method=k,observations=nt//4,tier=j+1,**{f:v[f][ix].mean() for f in raw_metrics},
                          **{f:round(v[f][ix].mean()*nt/4) for f in totals}))
        t=key.copy()
        for name,(f,d) in rates.items():add_rate(t,name,v[f],v[d])
        ratios.append(t)
    for k,l in [('F','P1'),('F','CC'),('CC','P1'),('P1','raw'),('F','raw')]:
        a=av[k];b=av[l]
        key=dict(noise=n,method=k+'-'+l)
        r=key.copy()
        for f in metrics:ci(r,f,a[f]-b[f])
        paired.append(r)
        t=key.copy()
        for name,(f,d) in rates.items():add_rate(t,name,a[f]-b[f],b[d])
        ratios.append(t)
        if k!='F' or l=='raw':continue
        link=key.copy()
        rr=[r for r in changes if r['reference']==l]
        for label,field in [('all','hits'),('high','hit_high'),('low','hit_low'),('weak','weak_hit'),('strong','strong_hit')]:
            for prefix in ('changed','new','lost'):
                f=prefix+'_'+label;link[f]=round(sub(series(rr,f),n).sum())
            assert link['new_'+label]-link['lost_'+label]==round((a[field]-b[field]).mean()*nt)
        links.append(link)
        # Symmetric accounting of the F1 difference on each observation.
        u=vals[k];v=vals[l];T=u['n_eligible']
        den=(T+u['reported'])*(T+v['reported'])
        bh=(2*T+u['extras']+v['extras'])/den
        be=-(u['hits']+v['hits'])/den
        terms={f:(u[f]-v[f])*scale for f,scale in [('weak_hit',bh),('strong_hit',bh),('extra_low',be),('extra_other',be)]}
        assert abs(sum(terms.values())-u['f1']+v['f1']).max()<1e-12
        r=key.copy()
        for f,x in terms.items():ci(r,f,sub(x,n).mean((1,2)))
        acc.append(r)
for f,rows in dict(means=tables,strata=strata,counts=counts,paired=paired,rates=ratios,parents=parent,changes=links,accounting=acc).items():
    m.table(s/(f+'.csv'),rows)
colors=['#32648f','#bd5014','#16765c']
def select(tbl,k,n='DL'):return next(r for r in tbl if r['method']==k and r['noise']==n)
fig,ax=plt.subplots(2,2,figsize=(11.3,7.4),layout='constrained')
for i,(k,name) in enumerate([('F-P1','vs single step'),('F-CC','vs calibrated sampling')]):
    r=[select(paired,k,n) for n in ['D','L','DL']]
    pt,lo,hi=100*np.array([[v['f1'],v['adjust_lo'],v['adjust_hi']] for v in r]).T
    ax[0,0].errorbar(np.arange(3)+(i-.5)*.18,pt,yerr=np.maximum([pt-lo,hi-pt],0),fmt='o',capsize=4,label=name,color=colors[i])
ax[0,0].axhline(0,color='gray',lw=1)
ax[0,0].set_xticks(range(3),['D','L','Pooled'])
ax[0,0].set_title('Fusion F1 change (pp), 97.5% intervals')
ax[0,0].legend(frameon=False,fontsize=9)
for i,k in enumerate(['P1','CC','F']):
    t=select(ratios,k)
    ax[0,1].bar(np.arange(4)+(i-1)*.24,[100*t[x+'_rate'] for x in ['strong','weak','low','near']],.24,color=colors[i],label=k)
    a=select(tables,k)
    ax[1,0].bar(np.arange(2)+(i-1)*.24,[100*a[x] for x in ['frf','local']],.24,color=colors[i])
    v=[r for r in strata if r['noise']=='DL' and r['method']==k]
    ax[1,1].plot(range(4),[100*r['f1'] for r in v],'-o',color=colors[i],label=k)
ax[0,1].set_xticks(range(4),['Strong','Weak','10–20 Hz','Close pairs'])
ax[0,1].set_title('Recall of true modes or pairs (%)')
ax[0,1].set_ylim(0,115)
ax[0,1].legend(ncol=3,frameon=False)
ax[1,0].set_xticks(range(2),['Supported band','Around peaks'])
ax[1,0].set_title('Relative complex FRF error (%)')
ax[1,1].set_xticks(range(4),['1–2','3–6 apart','3–6 close','7–10'])
ax[1,1].set_title('All-mode F1 by structure (%)')
ax[1,1].legend(ncol=3,frameon=False)
for a in ax.flat:
    a.grid(axis='y',alpha=.16);a.set_axisbelow(True)
fig.suptitle('Fixed frequency fusion   |   512 new structures, 2,048 simulated accelerations')
fig.savefig(s/'overview.png',dpi=170)
plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9.5,4),layout='constrained')
for axis,key,label in zip(ax,['twelve_rate','empty_rate'],['12–14 Hz recall (%)','Empty-neighborhood extra report rate (%)']):
    for i,k in enumerate(['P1','CC','F']):
        v=[select(ratios,k,n) for n in 'DL']
        mid,lo,hi=100*np.asarray([[r[key],r[key+'_lo'],r[key+'_hi']] for r in v],float).T
        axis.errorbar(np.arange(2)+(i-1)*.16,mid,yerr=np.maximum([mid-lo,hi-mid],0),fmt='o',capsize=5,color=colors[i],label=k)
    axis.set_xticks(range(2),['D','L']);axis.set_xlim(-.4,1.4)
    axis.grid(axis='y',alpha=.15)
    axis.set_title(label)
    axis.legend(frameon=False)
fig.savefig(s/'guard.png',dpi=170)
plt.close(fig)
m.done(s,source=start,code={f.name:m.sha(f) for f in here.glob('*.py')},protocol=m.sha(here/'PROTOCOL.md'),calibration=sha,teacher=SHA,
    power=power,previous=len(hist),matched_rounded_poles=len(collisions),split=split,seed=271704,hashes=archive,checks=dict(checks),
    structures=len(ps),observations=len(data)//4,reader_outputs=len(data),center=16*128,path=16*128*192,optimizer_steps=0)
print('Verified',len(ps),len(data),dict(checks),power)
