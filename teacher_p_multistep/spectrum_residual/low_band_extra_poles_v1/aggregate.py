"""Offline R00 event transitions, exact paired F1 accounting and frequency block tests."""
from replay import *
import matplotlib.pyplot as plt
dest=out/'summary'
dest.mkdir()
ref=check()
def associate(a,b):
    if not len(a) or not len(b):return {}
    d=abs(np.subtract.outer([e['fd'] for e in a],[e['fd'] for e in b]))
    i,j=linear_sum_assignment(np.where(d<=1,d,1e6))
    return {int(u):int(v) for u,v in zip(i,j) if d[u,v]<=1}
def bname(e):
    if e is None:return 'absent'
    return ('extra' if e['target']<0 else 'hit')+('_L' if low(e['fd']) else '_R')
def f1(h,t,n):return 2*h/(t+h+n)
cats=['duplicate','adjacent','shift','isolated','ineligible']
triples=[('P1','CC'),('P1','OO'),('OO','CC')]
methods=['P1','OO','CC']
def tag_extra(e,p,goals,hit):
    f=np.array(p['fd_hz']);d=abs(f-e['fd']);k=int(d.argmin())
    r=d[k];weak=np.array(p['isolated_h_peak'])
    if r>3:cat='isolated'
    elif k not in goals:cat='ineligible'
    elif r<=1:
        assert k in hit
        cat='duplicate'
    elif k in hit:cat='adjacent'
    else:cat='shift'
    return dict(category=cat,nearest=k,distance=r,multi=int((d<=3).sum()>1),nearest_hz=f[k],
           nearest_strong=int(weak[k]>.2*weak.max()),nearest_hit=int(k in hit))
def per_record(q,p,h,info,rs,ev,goals):
    norm=np.linalg.norm
    true=h['x'];den=norm(true)
    for k in methods:
        e=ev[k]
        matched={v['target'] for v in e if v['target']>=0}
        e0=[v for v in e if v['target']<0 and low(v['fd'])]
        poles[q['noise'],q['id'],q['rep'],k]=e0
        t=len(goals);n=len(e)-len(matched);l=len(e0)
        a=len(matched);hitlow=int(rs[k]['hit10'])
        r=dict(**q,method=k,total=t,hits=a,weak=int(rs[k]['weak_hit']),strong=int(rs[k]['strong_hit']),
               extra=n,low=l,other=n-l,any_low=int(l>0),hitlow=hitlow,
               true_low=sum(low(p['fd_hz'][j]) for j in goals),f1=f1(a,t,n),
               ideal=f1(a,t,n-l),mute=f1(a-hitlow,t,n-l),
               clean_low=norm(true[band])/den,frf_low=norm((h[k]-true)[band])/den,
               waveform_low=float(rs[k]['e_low']),**{cat:0 for cat in cats})
        for j,v in enumerate(e):
            if v['target']>=0:continue
            label=tag_extra(v,p,goals,matched)
            sel=(abs(freq-v['fd'])<=1)&info['mask']
            feature={}
            for lab in ('raw','P1','OO','CC'):
                diff=h[lab]-true
                feature[lab+'_local']=norm(diff[sel])/den
                feature[lab+'_peak']=max(abs(diff[sel]))/max(abs(true))
            row=dict(**q,method=k,index=j,**v,low=int(low(v['fd'])),**label,**feature,
                     clean_energy=norm(true[sel])/den,alpha_hz=v['alpha']/(2*np.pi),
                     line_dist=label['distance']/max(1e-15,p['alpha'][label['nearest']]/(2*np.pi)))
            if low(v['fd']):r[label['category']]+=1
            extras.append(row)
        assert r['low']==sum(r[cat] for cat in cats)
        ar[k].append(r);records.append(r)
    for start,end in triples:
        c=start+'_'+end
        x,y=ar[start][-1],ar[end][-1]
        a,b=ev[start],ev[end]
        g=associate(a,b)
        d={j:i for i,j in g.items()}
        row=Counter()
        for i,j in list(g.items())+[(i,None) for i in range(len(a)) if i not in g]+[(None,j) for j in range(len(b)) if j not in d]:
            u=a[i] if i is not None else None
            v=b[j] if j is not None else None
            before,after=bname(u),bname(v)
            if before!='extra_L' and after!='extra_L':continue
            if before==after:reason='kept'
            elif before=='extra_L':
                reason='lost' if after=='absent' else ('out' if after=='extra_R' else 'to_hit')
            else:
                reason='new' if before=='absent' else ('in' if before=='extra_R' else 'from_hit')
            row[reason]+=1
            label=tag_extra(v,p,goals,{z['target'] for z in b if z['target']>=0}) if after=='extra_L' else {}
            shifted=int(label.get('category')=='shift' and label.get('nearest') in {z['target'] for z in a if z['target']>=0})
            row['lost_truth_near']+=shifted
            links.append(dict(**q,contrast=c,kind=reason,before=before,after=after,
                        start_fd=u and u['fd'],end_fd=v and v['fd'],lost_truth_near=shifted,**label))
        assert row['new']+row['in']+row['from_hit']+row['kept']==y['low']
        assert row['lost']+row['out']+row['to_hit']+row['kept']==x['low']
        t=x['total'];assert t==y['total']
        denom=(t+x['hits']+x['extra'])*(t+y['hits']+y['extra'])
        bh=(2*t+x['extra']+y['extra'])/denom
        be=-(x['hits']+y['hits'])/denom
        effect={k:mult*(y[k]-x[k]) for k,mult in [('weak',bh),('strong',bh),('low',be),('other',be)]}
        residual=y['f1']-x['f1']-sum(effect.values())
        assert abs(residual)<1e-12
        tr=dict(**q,contrast=c,**effect,closure=residual,delta=y['f1']-x['f1'],
                without_low=y['ideal']-x['ideal'],ideal_gap=y['ideal']-x['f1'],mute_gap=y['mute']-x['f1'],
                low_diff=y['low']-x['low'],all_diff=y['extra']-x['extra'],
                **{k:row[k] for k in ['new','lost','kept','in','out','from_hit','to_hit','lost_truth_near']})
        parts[c].append(tr)
ar=defaultdict(list);parts=defaultdict(list);poles={};extras=[];links=[];records=[]
sw=defaultdict(list);audit={}
for n in 'DL':
    for rep in '01':
        tag=n+rep
        d=out/tag
        meta=m.read(d/'OK.json')
        assert meta['code']==m.sha(here/'replay.py') and meta['source']==base
        for f,h in meta['files'].items():assert m.sha(d/f)==h
        audit[tag]=m.sha(d/'OK.json')
        for rw in m.rows(d/'swap.csv'):sw[rw['arm']].append(rw)
        for j in range(4):
            for task in archive(tag+str(j),ref):per_record(*task)
for name,rr in dict(records=records,extras=extras,links=links,decomposition=sum(parts.values(),[])).items():
    m.table(dest/(name+'.csv'),rr)
ids=[r['id'] for r in ar['CC'][:128]]
assert len(set(ids))==128 and [z['st'] for z in ar['CC'][:128]]==list(np.repeat(np.arange(1,5),32))
rng=np.random.default_rng(271608)
W=np.hstack([rng.multinomial(32,np.ones(32)/32,10000) for i in range(4)])/128
def arr(rs,k):
    assert [r['id'] for r in rs]==ids*4 and [r['noise']+str(r['rep']) for r in rs]==list(np.repeat(['D0','D1','L0','L1'],128))
    a=np.array([float(r[k]) for r in rs]);assert np.isfinite(a).all()
    return a.reshape(2,2,128)
def sub(a,n):return a if n=='DL' else a[['DL'.index(n)]]
def ci(r,k,a,n):
    z=sub(a,n).mean((0,1))
    r[k]=z.mean()
    r[k+'_lo'],r[k+'_hi']=np.quantile(W@z,[.025,.975])
def total(v,n):return int(round(sub(v,n).sum()))
def count(rs,k,n):return total(arr(rs,k),n)
stat=[];comps=[];swaps=[];fac=[];bands=[];reps=[];desc=[];groups=[]
for k in ['CC','P1','OO']:
    for n in ('D','L'):
        for i in ids:
            a,b=[poles[n,i,r,k] for r in [0,1]]
            same=len(associate(a,b))
            other=[len(associate(a,poles[n,j,1,k])) for j in ids if i!=j and i.split('-')[1]==j.split('-')[1]]
            reps.append(dict(method=k,noise=n,id=i,n0=len(a),n1=len(b),shared=same,unrelated=np.mean(other),
                             both=int(bool(a and b)),either=int(bool(a or b))))
for n in ['D','L','DL']:
    for k,rs in ar.items():
        a=dict(noise=n,method=k)
        for key in ['total','weak','strong','extra','low','other','any_low','hitlow','true_low']+cats:
            a[key]=count(rs,key,n)
        for key in ['f1','ideal','mute','frf_low','waveform_low']:ci(a,key,arr(rs,key),n)
        rr=[r for r in reps if r['method']==k and r['noise'] in n]
        for key in ['shared','unrelated','both','either']:a[key]=sum(r[key] for r in rr)
        stat.append(a)
        for j in range(1,5):
            case=[r for r in rs if r['st']==j and r['noise'] in n]
            groups.append(dict(noise=n,method=k,st=j,low=sum(r['low'] for r in case),other=sum(r['other'] for r in case),
                               f1=np.mean([r['f1'] for r in case]),ideal=np.mean([r['ideal'] for r in case])))
        lowex=[r for r in extras if r['method']==k and r['low'] and r['noise'] in n]
        if lowex:
            get=lambda name:np.array([r[name] for r in lowex])
            desc.append(dict(noise=n,method=k,N=len(lowex),under11=sum(get('fd')<11),under12=sum(get('fd')<12),
                     fd=np.median(get('fd')),mind=np.min(get('distance')),distance=np.median(get('distance')),
                     d5=sum(get('distance')>5),d10=sum(get('distance')>10),orders=np.median(get('orders')),
                     beyond3width=sum(get('line_dist')>3),alpha=np.median(get('alpha')),score=np.median(get('score')),
                     multi=get('multi').sum(),CC_better=int(sum(get('CC_local')<get('P1_local'))),
                     CC_over_P1=np.median(get('CC_local')/get('P1_local')),OO_over_P1=np.median(get('OO_local')/get('P1_local'))))
        for left in range(10,20):
            bands.append(dict(noise=n,method=k,left=left,extras=sum(left<=r['fd']<left+1 for r in lowex)))
    for c,rs in parts.items():
        a=dict(noise=n,contrast=c)
        for key in ['new','lost','kept','in','out','from_hit','to_hit','low_diff','all_diff','lost_truth_near']:
            a[key]=count(rs,key,n)
        for key in ['delta','weak','strong','low','other','ideal_gap','without_low','mute_gap']:
            ci(a,key,arr(rs,key),n)
        comps.append(a)
    for arm,rs in sw.items():
        a=dict(noise=n,arm=arm)
        for key in ['extra10','hit10','extras','weak_hit','strong_hit','near_pairs_both','replay_diff']:
            a[key]=count(rs,key,n)
        ci(a,'f1',arr(rs,'f1'),n)
        swaps.append(a)
    for suffix in ['','soft']:
        for feature in ['extra10','extras','hit10','weak_hit','strong_hit','f1']:
            pp,cc,cp,pc=[arr(sw[k],feature) for k in ['PP','CC','CP'+suffix,'PC'+suffix]]
            r=dict(noise=n,edge=suffix or 'hard',metric=feature)
            inside=(cp-pp+cc-pc)*.5;outside=(pc-pp+cc-cp)*.5
            assert abs(inside+outside-cc+pp).max()<1e-12
            for key,xx in [('delta',cc-pp),('inside',inside),('outside',outside),('interaction',cc-pc-cp+pp),
                 ('insert',cp-pp),('remove',pc-cc)]:ci(r,key,xx,n)
            fac.append(r)
for name,data in dict(means=stat,contributions=comps,swaps=swaps,blocks=fac,hist=bands,replicas=reps,local=desc,strata=groups).items():
    m.table(dest/(name+'.csv'),data)
assert all(len(z)==512 for z in [*ar.values(),*sw.values()])
assert len(sw)==6 and len(ar)==3
def top(rows):return [r for r in rows if r['noise']=='DL']
assert {r['method']:r['low'] for r in top(stat)}=={'P1':18,'OO':88,'CC':89}
assert {r['method']:r['extra'] for r in top(stat)}=={'P1':28,'OO':120,'CC':125}
fig,ax=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
colors=['#3577aa','#e69227','#167467']
for j,k in enumerate(methods):
    rr=[r for r in top(bands) if r['method']==k]
    ax[0,0].bar(np.arange(10,20)+.5+.27*(j-1),[r['extras'] for r in rr],.27,color=colors[j],label=k)
ax[0,0].set_xticks(range(10,21))
ax[0,0].set_title('Unmatched poles per 1 Hz bin')
ax[0,0].legend(frameon=False)
r=next(z for z in top(comps) if z['contrast']=='P1_CC')
keys=['weak','strong','low','other','delta']
xx=np.array([[r[k],r[k+'_lo'],r[k+'_hi']] for k in keys]).T*100
ax[0,1].barh(range(5),xx[0],color=['#167467' if v>=0 else '#a23c26' for v in xx[0]])
ax[0,1].errorbar(xx[0],range(5),xerr=np.maximum([xx[0]-xx[1],xx[2]-xx[0]],0),fmt='none',ecolor='k',capsize=3)
ax[0,1].set_yticks(range(5),['Weak hits','Strong hits','Extras 10–20','Other extras','Net'])
ax[0,1].axvline(0,c='k',lw=.7)
ax[0,1].set_title('CC minus P1: contributions to F1 (pp)')
keys=['PP','CP','CPsoft','PC','PCsoft','CC']
for a,metric,title in [(ax[1,0],'extra10','Low-band extras after spectral exchange'),(ax[1,1],'f1','All-mode F1 (%)')]:
    z=[next(r for r in top(swaps) if r['arm']==k) for k in keys]
    vals=[r[metric]*(100 if metric=='f1' else 1) for r in z]
    if metric=='f1':
        a.plot(keys,vals,'o',color=colors[0]);a.margins(y=.24)
    else:
        a.bar(keys,vals,color=[colors[0] if k[0]=='P' else colors[2] for k in keys]);a.margins(y=.2)
    for j,v in enumerate(vals):a.annotate(str(v) if metric=='extra10' else f'{v:.2f}',(j,v),xytext=(0,5),textcoords='offset points',ha='center')
    a.set_title(title)
for a in ax.flat:a.grid(axis='y',alpha=.15)
fig.suptitle('Frozen complex FRFs   |   512 observations, 128 parent structures')
fig.savefig(dest/'audit.png',dpi=170)
plt.close(fig)
m.done(dest,base=base,readers=codes,inputs=ref['inputs'],swap=audit,seed=271608,
  max_closure=max(abs(r['closure']) for rs in parts.values() for r in rs),
  old_events=len(extras),nfe=0,original=512,readouts=3072,
  code={p.name:m.sha(p) for p in here.glob('*.py')})
print('Done',top(comps)[0])
