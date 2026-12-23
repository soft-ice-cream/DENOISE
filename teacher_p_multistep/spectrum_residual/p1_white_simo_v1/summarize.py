"""Collect all successful SIMO shards without reusing a parent as an independent replicate."""
from whiteio import *
from collections import Counter,defaultdict
from scipy.stats import beta
import matplotlib.pyplot as plt
D=dest('summary');P=[];obs=[];M=defaultdict(dict);snr=[];checks=[];nfe=0
def key(r):return (r['id'],r['spectrum'],int(r['rep']))
def method(r):return r['method']+'-'+r['rule']
for j in range(16):
    d=dest(f'S{j:02d}');record=verify(d)
    assert record['source']==source() and record['updates']==0
    old=archive/"artifacts"/d.name
    assert record["reference"]==sha(old/"OK.json")
    verify(old)
    frozen=read(old/"frozen.json")
    assert frozen['teacher']==TEACHER
    checks.append(dict(record['checks'],closure=frozen['max_closure']))
    nfe+=record['nfe']
    P+=read(old/'parents.json');snr+=rows(d/'noise.csv')
    for dataset,folder in [('W',d),('C',old)]:
        for r in rows(folder/'records.csv'):
            if r['rule']=='R00':
                r['rule']=dataset;obs.append(r)
        for r in rows(folder/'matched.csv'):
            if r['rule']=='R00':
                r['rule']=dataset;M[key(r),method(r)][r['mode']]=r
unique(P,[])
assert len(P)==896 and nfe==10240 and Counter(r['stratum'] for r in P)=={1:128,2:128,3:128,4:128,5:384}
assert len(obs)==len(P)*17
tab(D/'snr.csv',snr)
pos=sorted([r['id'] for r in P if r['stratum']<5])
neg=sorted([r['id'] for r in P if r['stratum']==5])
st={r['id']:r['stratum'] for r in P}
data={};clean=[]
for r in obs:
    if r['method']=='clean':
        if r['id'] in pos:clean.append(r)
        continue
    assert (key(r),method(r)) not in data
    data[key(r),method(r)]=r
assert len(clean)==512
def ids(ps,no='DL'):return [(p,n,i) for p in ps for n in no for i in range(2)]
methods=[m+'-'+r for r in ['W','C'] for m in ['raw','P1']]
cols=['f1','shape_f1','hits','reported','extras','near_pairs','near_pairs_both','n_eligible','weak_eligible','weak_hit','strong_eligible','strong_hit','mac80','complete','frf','mse']
def stats(rs):
    v={k:np.array([float(r[k]) for r in rs]) for k in cols if r_has(rs[0],k)}
    out={k:np.mean(t) for k,t in v.items()}
    for key,num,den in ratios:
        if num in v:out[key]=v[num].sum()/v[den].sum() if sum(v[den]) else None
    return dict(n=len(rs),**out)
def r_has(r,k):return r.get(k,'')!='' and not (r['rule']=='SISO' and k in ['mse','frf'])
ratios=[('recall','hits','n_eligible'),('weak','weak_hit','weak_eligible'),('strong','strong_hit','strong_eligible'),('pairs','near_pairs_both','near_pairs'),('shape','mac80','n_eligible'),('precision','hits','reported')]
overall=[dict(group='all',method='clean-R00',**stats(clean))]
contrast=[('raw-W','P1-W'),('raw-C','P1-C'),('raw-C','raw-W'),('P1-C','P1-W')]
did=[];output=[];dif=[];conditional=[];individual=[]
def uns(s):return set(filter(None,s.split('|')))
def group(name,ps,no):
    keys=ids(ps,no);k=len(keys)//len(ps)
    G={m:[data[i,m] for i in keys] for m in methods}
    for m,rs in G.items():overall.append(dict(group=name,method=m,**stats(rs)))
    rng=np.random.default_rng(272301)
    counts=Counter(st[p] for p in ps)
    assert [st[p] for p in ps]==sorted(st[p] for p in ps)
    W=np.hstack([rng.multinomial(n,np.full(n,1./n),size=10000) for n in counts.values()]).astype(float)
    def avg(a):return np.asarray(a,dtype=float).reshape(len(ps),k).mean(1)
    scores={};boot={}
    for m,rs in G.items():
        vals={v:avg([r[v] for r in rs]) for v in cols if r_has(rs[0],v)}
        Q=W@np.stack(list(vals.values()),1)/len(ps)
        means={v:x.mean() for v,x in vals.items()};B={v:q for v,q in zip(vals,Q.T)}
        for key,num,den in ratios:
            if num in vals and means[den]>0 and B[den].min()>0:
                means[key]=means[num]/means[den];B[key]=B[num]/B[den]
        scores[m]=means;boot[m]=B
        if name=='all':individual.extend(dict(id=p,st=st[p],method=m,**{v:a[i] for v,a in vals.items()}) for i,p in enumerate(ps))
    for metric in sorted(set.intersection(*(set(v) for v in scores.values()))):
        def diff(table):return (table['P1-W'][metric]-table['raw-W'][metric])-(table['P1-C'][metric]-table['raw-C'][metric])
        lo,hi=np.quantile(diff(boot),[.025,.975])
        did.append(dict(group=name,metric=metric,effect_white_minus_colored=diff(scores),lo=lo,hi=hi))
    for u,v in contrast:
        for metric in sorted(scores[u].keys()&scores[v].keys()):
            x=scores[u][metric];y=scores[v][metric];delta=boot[v][metric]-boot[u][metric]
            lo,hi=np.quantile(delta,[.025,.975])
            output.append(dict(group=name,old=u,new=v,metric=metric,x=x,y=y,delta=y-x,lo=lo,hi=hi))
        add=drop=keep=0
        matched=[]
        for i,r,t in zip(keys,G[u],G[v]):
            a,b=uns(r['targets']),uns(t['targets'])
            assert a==set(M[i,u]) and b==set(M[i,v])
            add+=len(b-a);drop+=len(a-b);keep+=len(a&b)
            for mode in sorted(a&b):matched.append((M[i,u][mode],M[i,v][mode]))
        dif.append(dict(group=name,old=u,new=v,keep=keep,added=add,lost=drop))
        for val in ['df','dzpp','mac']:
            if not keep or (val=='mac' and 'SISO' in u+v):continue
            ab=np.array([[float(x[val]),float(y[val])] for x,y in matched])
            conditional.append(dict(group=name,old=u,new=v,shared=keep,metric=val,x=ab[:,0].mean(),y=ab[:,1].mean()))
group('all',pos,'DL')
for n in 'DL':group(n,pos,n)
for i in range(1,5):group('tier'+str(i),[p for p in pos if st[p]==i],'DL')
tab(D/'parents.csv',individual);tab(D/'mean.csv',overall);tab(D/'paired.csv',output)
tab(D/'shared.csv',conditional);tab(D/'hits.csv',dif)
tab(D/'interaction.csv',did)
null=[]
for u,v in contrast:
    a,b=[np.array([int(data[i,m]['nullwin']) for i in ids(neg)]).reshape(len(neg),4).astype(bool) for m in (u,v)]
    added=int((b&~a).any(1).sum())
    up=beta.ppf(.975,added+1,len(neg)-added) if added<len(neg) else 1.
    null.append(dict(old=u,new=v,old_trials=a.sum(),new_trials=b.sum(),old_parents=a.any(1).sum(),new_parents=b.any(1).sum(),
         added=added,removed=(a&~b).any(1).sum(),upper=up,below_1pct=up<.01))
tab(D/'removed.csv',null)
short={'snr_db':{n:np.quantile([float(a['snr_db']) for a in snr if a['stream']==n and a['st']!='5'],[.1,.5,.9]) for n in 'DL'},
 'checks':{k:max(a[k] for a in checks) for k in checks[0]},'nfe':nfe,'noise':{k:op([float(a[k]) for a in snr]) for k,op in [('lag1',np.mean),('power',np.mean),('c01',np.mean),('max_reconstruction',max)]},
 'null':null,'means':[a for a in overall if a['group']=='all'],
 'primary':[r for r in output if r['old']=='raw-W' and r['new']=='P1-W' and r['group']=='all'],
 'change':[r for r in dif if r['group']=='all'],
 'matched':[r for r in conditional if r['group']=='all' and r['new']=='P1-W']}
save(D/'brief.json',short)
fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout='constrained',sharey=True)
for ax,metric,title in zip(axes,['f1','shape_f1'],['Matched frequencies','Frequency + MAC >= 0.8']):
    rr=[r for r in output if r['old']=='raw-W' and r['new']=='P1-W' and r['metric']==metric]
    xs=np.array([[r[k] for r in rr] for k in ['delta','lo','hi']])*100
    ax.axvline(0,color='#6c747d',linewidth=1)
    for j,(x,l,h) in enumerate(xs.T):
        ax.errorbar(x,-j,xerr=[[x-l],[h-x]],fmt='o',capsize=4,color='#126e78' if x>=0 else '#b93f34')
    ax.set_yticks(-np.arange(len(rr)),['All','White stream 1','White stream 2','2 modes','3-6 separated','3-6 close','7-10 modes'])
    ax.set(xlabel='P1 minus raw F1 (percentage points)',title=title);ax.grid(axis='x',alpha=.2)
fig.suptitle('One impact, simultaneous sensors: white measurement noise | 95% paired intervals')
fig.savefig(D/'paired.png',dpi=165);plt.close(fig)
write_ok(D,nfe=nfe,parents=len(P),checks=short['checks'],updates=0,merge_program=sha(root/'summarize.py'),
    inputs={f'S{j:02d}':sha(dest(f'S{j:02d}')/'OK.json') for j in range(16)})
print('SIMO summary',short['nfe'],short['checks'])
