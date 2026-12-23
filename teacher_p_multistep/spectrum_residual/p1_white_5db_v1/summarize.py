"""Score only saved predictions, using paired parent units."""
from dbio import *
from gallery import plotset
from collections import Counter,defaultdict
D=dest('summary')
raw={};existing={};meta={};noise={};hit=defaultdict(dict);hist={};nfe=0;idx={};par=[]
def key(r):return (r['id'],r.get('stream',r.get('spectrum')),int(r.get('rep',0)))
for i in range(16):
    t=f'S{i:02d}';d=dest(t);ref=prevroot/'artifacts'/t;original=archive/'artifacts'/t
    info=verify(d);verify(original);verify(ref)
    assert info['source']==source() and info['reference']==sha(original/'OK.json') and info['white']==sha(ref/'OK.json')
    nfe+=info['nfe']
    for j,p in enumerate(read(original/'parents.json')):
        if p['stratum']<5:
            idx[p['id']]=(t,j);meta[p['id']]=p;par.append(p)
    for r in rows(ref/'noise.csv'):
        if r['st']!='5' and 4.5<=float(r['snr_db'])<=5.5:hist[key(r)]=r
    for r in rows(ref/'records.csv'):
        if key(r) in hist:existing[key(r),r['method']]=r
    for r in rows(d/'snr.csv'):noise[key(r)]=r
    for r in rows(d/'records.csv'):raw[key(r),r['method']]=r
    for r in rows(d/'matched.csv'):hit[key(r),r['method']][r['mode']]=r
unique(par,[])
assert len(meta)==512 and len(noise)==1024 and len(raw)==2048 and len(existing)==2*len(hist)
cols=['f1','shape_f1','complete','frf','mse','extras','n_eligible','hits','strong_hit','strong_eligible','weak_hit','weak_eligible','near_pairs_both','near_pairs','reported','mac80']
ratios={'weak':('weak_hit','weak_eligible'),'strong':('strong_hit','strong_eligible'),'pairs':('near_pairs_both','near_pairs'),'recall':('hits','n_eligible'),'precision':('hits','reported')}
result=[];parent=[]
def group(label,keys,table,boot=True):
    if not keys:return
    ps=sorted(set(k[0] for k in keys))
    which=defaultdict(list)
    for k in keys:which[k[0]].append(k)
    counts=Counter(meta[i]['stratum'] for i in ps)
    rng=np.random.default_rng(272501)
    W=np.hstack([rng.multinomial(n,np.full(n,1./n),size=10000) for n in counts.values()]).astype(float)/len(ps) if boot else None
    s={};q={}
    for arm in ['raw','P1']:
        A=np.stack([np.mean([[float(table[k,arm][a]) for a in cols] for k in which[p]],axis=0) for p in ps])
        if label=='all':parent.extend(dict(id=p,st=meta[p]['stratum'],arm=arm,**dict(zip(cols,row))) for p,row in zip(ps,A))
        s[arm]=dict(zip(cols,A.mean(axis=0)))
        if boot:q[arm]=dict(zip(cols,(W@A).T))
        for name,(a,b) in ratios.items():
            v=s[arm]
            if v[b]>0:
                v[name]=v[a]/v[b]
                if boot:
                    h=q[arm]
                    if h[b].min()>0:h[name]=h[a]/h[b]
    for k in s['raw']:
        x=s['raw'][k];y=s['P1'][k];lo=hi=None
        if boot and k in q['raw'] and k in q['P1']:lo,hi=np.quantile(q['P1'][k]-q['raw'][k],[.025,.975])
        result.append(dict(panel=label,parents=len(ps),strikes=len(keys),metric=k,raw=x,P1=y,delta=y-x,lo=lo,hi=hi))
group('old_4.5_to_5.5',sorted(hist),existing,False)
group('all',sorted(noise),raw)
for j in range(1,5):group('tier'+str(j),sorted(k for k,r in noise.items() if int(r['st'])==j),raw)
for j in [0,1]:group('active'+str(j),sorted(k for k,r in noise.items() if int(r['active'])==j),raw,False)
tab(D/'paired.csv',result);tab(D/'parents.csv',parent)
tab(D/'original_subset.csv',[dict(r,snr_db=hist[k]['snr_db']) for (k,a),r in existing.items()])
def quant(k):return np.quantile([float(r[k]) for r in noise.values()],[0,.1,.5,.9,1])
shared=[];add=lost=0
for k in sorted(noise):
    a=hit[k,'raw'];b=hit[k,'P1']
    assert len(a)==int(raw[k,'raw']['hits']) and len(b)==int(raw[k,'P1']['hits'])
    add+=len(b.keys()-a.keys());lost+=len(a.keys()-b.keys())
    for j in a.keys()&b.keys():shared.append([float(h[j][c]) for h in [a,b] for c in ['df','dzpp','mac']])
brief=dict(nfe=nfe,limits=info['limits'],active=sum(int(r['active']) for r in noise.values())//2,
    old_n=len(hist),old_parents=len({k[0] for k in hist}),old_counts=dict(Counter(r['st'] for r in hist.values())),
    stats={k:quant(k) for k in ('snr','out_snr','gain','sigma','low_channel','high_channel')},
    old_ids=sorted(set(i[0] for i in hist)),added=add,lost=lost,shared=len(shared),common_errors=np.mean(shared,axis=0))
examples=[]
for st in range(1,5):
    k=min((k for k,r in noise.items() if int(r['st'])==st),key=lambda k:(abs(float(noise[k]['snr'])-5),k))
    id0,n,_=k;tag,ii=idx[id0];p=meta[id0]
    with np.load(archive/'artifacts'/tag/'waves.npz') as a,np.load(dest(tag)/'predictions.npz') as b:
        assert a['ids'][ii]==b['ids'][ii]==id0
        lo,hi=b['offsets'][ii:ii+2];s=slice(lo,hi)
        t=a['clean'][s].astype(float);y=b[n+'0raw'][s];v=b[n+'0P1'][s].astype(float)
        force=a['unit_force'].copy()*p['impulse'];pre=a['unit_pre']*p['impulse']
        if len(pre):force[-len(pre):]+=pre
        F=np.fft.rfft(force);f=np.fft.rfftfreq(2048,1/512)
        mask=(f>=10)&(f<=220)&(abs(F)>=.1*abs(F[0]))
        H={l:np.fft.rfft(z)[:,mask]/F[mask] for l,z in zip(['clean','noisy','P1'],[t,y,v])}
        assert abs(20*np.log10(np.linalg.norm(t)/np.linalg.norm(t-y))-float(noise[k]['snr']))<1.e-8
        label=f'tier{st}'
        plotset(D,label,f[mask],H,f"{id0} | {n}0 | input {float(noise[k]['snr']):.3f} dB",'Normalized accelerance magnitude')
        np.savez_compressed(D/(label+'.npz'),id=id0,stream=n,fs=512,force=a['unit_force']*p['impulse'],force_pre=pre,
            x=t,y=y,pred=v,frequency=f[mask],truth_hz=p['fd_hz'],**H)
    for arm in ['raw','P1']:examples.append(dict(raw[k,arm],input_db=noise[k]['snr'],output_db=noise[k]['out_snr']))
tab(D/'examples.csv',examples)
save(D/'brief.json',brief)
tab(D/'measured_5db.csv',[r for r in rows(prevroot/'artifacts/field/comparison.csv') if r['snr']=='5'])
write_ok(D,inputs={f'S{i:02d}':sha(dest(f'S{i:02d}')/'OK.json') for i in range(16)},
    program=sha(root/'summarize.py'),nfe=nfe,updates=0)
