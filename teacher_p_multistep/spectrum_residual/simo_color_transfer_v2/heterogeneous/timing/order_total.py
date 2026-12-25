"""Cross-check paired inputs, mechanical truth, estimators and timing (no network)."""
from pathlib import Path
import numpy as np
import json,csv,gzip,hashlib,os,sys
from collections import defaultdict
root=Path(__file__).resolve().parent
repo=root.parents[4]
D=root/'artifacts'
out=D/sys.argv[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    x=json.loads((p/'OK.json').read_text())
    for k,v in x['files'].items():assert sha(p/k)==v,k
    return x
def rows(p):
    with (gzip.open(p,'rt') if p.name.endswith('gz') else p.open()) as f:
        return list(csv.DictReader(f))
def emit(name,data):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader();w.writerows(data)
def num(x):return float(x) if x not in ('',None) else np.nan
def clean(x):return float(x) if np.isfinite(x) else None
def avg(t):
    x=np.asarray(t,dtype=float)
    return clean(np.nanmean(x)) if np.isfinite(x).any() else None
def group(L,*keys):
    v=defaultdict(list)
    for r in L:v[tuple(r[k] for k in keys)].append(r)
    return v
prior=verify(D/'clockgate')
assert prior['updates']==0 and prior['nfe']==87552
base=['raw','Wjoint','MU','M']
methods=base+[k+'+P' for k in base]+['pre'+k for k in base[1:]]
spectra={'W','Mx','X','R'}
cov=[];scores=[];modes=[];changes=[];physics=[];inputs=[];energy=[];hist=[];old=[];archive={};checks={};billed=0
for i in range(6):
    t=f'Q{i:02d}';p=D/t
    z=verify(p);archive[t]=sha(p/'OK.json')
    src,run,h=(p/'source.txt').read_text().split()
    assert run==os.environ['UPSTREAM'] and src==h
    assert z['updates']==0 and z['nfe']==31488 and z['count']==1232 and z['inputs']==608
    assert z['previous']==sha(D/'clockgate'/'OK.json') and z['freq']==list(range(40,301))
    assert all(z[k]==prior[k] for k in ['teacher','bs'])
    for k,v in z['source'].items():assert sha(repo/k)==v,k
    if i:assert sig==(z['source'],h)
    sig=(z['source'],h)
    for k,v in z['checks'].items():checks[k]=max(checks.get(k,0.),v)
    prev=D/f'K{i:02d}'
    assert sha(prev/'OK.json')==prior['inputs'][prev.name] and verify(prev)['drive']==z['drive']
    hist.extend(rows(prev/'identity.csv.gz'));old.extend(rows(prev/'physics.csv'))
    first=D/f'T{i:02d}'
    assert verify(first)['drive']==z['drive']
    hist.extend(rows(first/'identity.csv.gz'));old.extend(rows(first/'physics.csv'))
    billed+=z['nfe']
    for dst,filename,n in [(scores,'scores.csv',1232),(modes,'modes.csv.gz',0),(energy,'energy.csv',88),(cov,'covariances.csv.gz',704),
         (inputs,'identity.csv.gz',608),(changes,'changes.csv',1680),(physics,'physics.csv',8)]:
        data=rows(p/filename)
        if n:assert len(data)==n
        if dst is physics:assert all(v['force']==z['drive'] and int(v['cell'])==int(v['id'])%8 for v in data)
        dst.extend(data)
assert billed==188928 and max(checks.values())<1.e-9
for k in ('shape','clean','eigen'):assert len({r[k] for r in physics+old})==144
assert sorted(int(r['id']) for r in physics)==list(range(48))
assert len({r['Y'] for r in inputs+hist})==10944 and len({r['innovation'] for r in inputs+hist})==2736
for key,t in group(inputs,'dataset','identity','drive','rep','db').items():
    assert len(t)==4 and {r['spectrum'] for r in t}==spectra
    assert len({r['innovation'] for r in t})==1
    for r in t:
        assert r['raw']==r['Y'] and abs(num(r['expected'])-num(r['db']))<1.e-10
        if r['spectrum']=='W':assert r['M']==r['MU']
sn=[]
for block,reg in [('previous',hist),('order',inputs)]:
    for (dt,sp,db),rr in group(reg,'dataset','spectrum','db').items():
        j=[float(r['band']) for r in rr]
        g=[num(r['full'])-num(r['band']) for r in rr]
        sn.append(dict(panel=block,dataset=dt,spectrum=sp,db=db,n=len(rr),band_mean=np.mean(j),
                       median_full_minus_band=np.median(g),p05=np.percentile(g,5),p95=np.percentile(g,95)))
emit('snr',sn)
units=['dataset','id','db','spectrum','holdout']
mp=group(modes,*units,'anchor','method')
bags=group(scores,*units,'anchor')
assert len(bags)==672
empty=0
for k,t in bags.items():
    assert len(t)==11 and {r['method'] for r in t}==set(methods)
    assert len({r['R'] for r in t})==1
    M={r['method']:r for r in t}
    if k[3]=='W':
        for end in ('','+P'):assert M['MU'+end]['digest']==M['M'+end]['digest']
    if k[-1]=='same':
        b={r['method']:r for r in bags[k[:-1]+('held',)]}
        for n,v in M.items():assert v['digest']==b[n]['digest'] and v['P']==b[n]['P']
    for r in t:
        R,P,J=[int(r[x]) for x in ['R','P','J']]
        assert 0<=J<=int(r['paired'])<=min(R,P)
        if R+P:assert abs(float(r['f1'])-2*J/(R+P))<1e-13
        else:assert not r['f1'];empty+=1
        mm=mp[k+(r['method'],)]
        assert len(mm)==R and sum(int(u['joint']) for u in mm)==J
        if k[-1]=='physical':assert sum(int(u['weak'])*int(u['joint']) for u in mm)==int(r['weak_joint'])
chain=verify(D/'clockclose')
assert chain['nfe_total']==410112 and chain['updates']==0
assert len(energy)==528 and len(cov)==4224
assert len({r['op'] for r in energy})==528
meta={x['Y']:x for x in inputs}
for x in cov:
    ref=meta[x['data']]
    for f in ['spectrum','dataset','drive','rep','db','K']:assert x[f]==ref[f],f
    assert int(ref['identity'])==int(x['id'])+(9300 if x['dataset']=='field' else 19200)
    assert ref['K']!=x['Knew'] and x['pre']!=x['data']
    assert int(x['rep'])!=int(x['holdout'])
shards={s:v for (s,),v in group(cov,'data').items()}
assert set(shards)==set(meta)
for key,s in shards.items():
    assert len(s)==(1 if meta[key]['dataset']=='sim' else 2)
    assert len({x['holdout'] for x in s})==len(s)
audit={k:max(float(r[k]) for r in cov) for k in ('fft_error','csd_error','adj_error','commute','outside_error')}
audit['closure']=max(float(r['closure']) for r in energy)
assert max(audit.values())<1e-10
audit.update(lowest=min(float(r['min_eig']) for r in cov),max_cond=max(float(r['condition']) for r in cov))
assert audit['lowest']>0 and np.isfinite(audit['max_cond'])
logs=[]
for (s,g,b),rr in group(cov,'dataset','spectrum','db').items():
    x=[float(r['spread']) for r in rr];y=[float(r['condition']) for r in rr]
    v=[float(r['ratio']) for r in energy if (r['dataset'],r['spectrum'],r['db'])==(s,g,b)]
    assert len(rr)==8*len(v)
    logs.append(dict(dataset=s,spectrum=g,db=b,n=len(rr),median_spread=np.median(x),
        median_cond=np.median(y),max_cond=np.max(y),mean_noise_norm_ratio=np.mean(v)))
emit('spectra',logs)
metrics=['f1','soft','freq_f1','loss','R','P','J','miss','unmatched','rejected','df','dz','shape','rel','held_frf','near_both']
def summarize(t):
    a={k:avg([num(r.get(k)) for r in t]) for k in metrics}
    denom=sum(int(r['weak']) for r in t if r.get('weak'))
    num0=sum(int(r['weak_joint']) for r in t if r.get('weak_joint'))
    a.update(weak_n=denom,weak_yes=num0,weak_recall=num0/denom if denom else None,n=len(t),
             parents=len({r['id'] for r in t}),defined=sum(int(bool(r['f1'])) for r in t))
    return a
def select(t,name):
    if name=='color':return [r for r in t if r['spectrum']!='W']
    if name[:2] in ('W/','C/'):return [r for r in t if (r['spectrum']=='W')==(name[0]=='W') and r['db']==name[-1]]
    return [r for r in t if r['spectrum']==name]
areas=['color','W','Mx','X','R','C/0','C/5','W/0','W/5']
sets=['sim-physical','field-same','field-held']
views={q:[r for r in scores if r['dataset']+'-'+r['anchor']==q] for q in sets}
summary=[];parent=[];sub=[];blank=[]
for q,records in views.items():
    for a in areas:
        u=select(records,a)
        for (m,),t in group(u,'method').items():
            tag=dict(panel=q,area=a,method=m)
            summary.append(dict(tag,**summarize(t)))
            for (i,),v in group(t,'id').items():
                parent.append(dict(tag,id=int(i),case=v[0]['case'],**summarize(v)))
            if a in ('color','W'):
                for k in (['case'] if q.startswith('field') else ['case','cell','nmode','near','high']):
                    for (b,),w in group(t,k).items():
                        sub.append(dict(tag,split=k,level=b,**summarize(w)))
emit('summary',summary);emit('by_parent',parent);emit('subgroups',sub)
rng=np.random.default_rng(277541)
B=np.zeros((4000,48))
for i in range(8):B[:,i::8]=rng.multinomial(6,np.full(6,1/6),size=4000)
assert np.all(B.sum(axis=1)==48)
pairs=[('preM','M'),('preM','M+P'),('preM','preMU'),('preM','Wjoint'),('preM','preWjoint'),
       ('preM','raw+P'),('M','MU'),('M','Wjoint'),('M+P','M'),('raw+P','raw'),('preMU','MU'),
       ('preWjoint','Wjoint'),('MU','Wjoint'),('preMU','Wjoint'),('M','raw')]
def ci(x):
    if len(x)!=48:return None,None
    a=np.isfinite(x)
    den=B@a.astype(float)
    v=(B@np.nan_to_num(x))/np.maximum(den,1.)
    return tuple(np.percentile(v[den>0],[2.5,97.5])) if (den>0).all() else (None,None)
dif=[]
idx={(r['panel'],r['area'],r['method'],r['id']):r for r in parent}
for a in areas:
    for m,l in pairs:
        for val in ['f1','soft','freq_f1','loss','rel','held_frf','unmatched','rejected','miss','near_both','J']:
            ab={}
            for q in sets:
                n=6 if q.startswith('field') else 48
                def values(k):return np.array([num(idx[q,a,k,j][val]) for j in range(n)])
                y=values(m)-values(l)
                if np.isfinite(y).any():ab[q]=y
            if 'field-same' in ab:ab['same_minus_held']=ab['field-same']-ab['field-held']
            for q,y in ab.items():
                v,w=ci(y)
                dif.append(dict(panel=q,area=a,method=m,base=l,metric=val,delta=avg(y),
                    lo=v,hi=w,positive=int((y>1e-14).sum()),negative=int((y< -1e-14).sum()),
                    tie=int((abs(y)<=1e-14).sum()),paired=int(np.isfinite(y).sum())))
emit('contrasts',dif)
roll=[];stats=[]
for a in areas:
    for (s,k,m,b),t in group(select(changes,a),'dataset','anchor','method','base').items():
        u=sum(int(r['gain']) for r in t);v=sum(int(r['lost']) for r in t)
        x=avg([num(r['hit_effect']) for r in t]);y=avg([num(r['count_effect']) for r in t])
        basekey=s+'-'+k
        goal=next(r for r in dif if r['panel']==basekey and r['area']==a and r['method']==m and r['base']==b and r['metric']=='f1')
        assert abs(x+y-goal['delta'])<1.e-12
        roll.append(dict(panel=basekey,method=m,base=b,area=a,n=len(t),gained=u,lost=v,net=u-v,hits=x,count=y,total=x+y))
emit('effects',roll)
# Secondary audit: same true mode on both sides. Use physical, not held labels.
def parameters(r):
    z,d,g,f=[float(r[k]) for k in ('zeta','damping','freq','fd')]
    assert 0<z<1 and 0<d<1
    a=g/np.sqrt(1.-d*d);true=f/np.sqrt(1.-z*z)
    return dict(fn_abs=abs(a-true)/true,df_hz=abs(g-f),z_signed=(d-z)/z,z_abs=abs(d-z)/z,
                z_delta_pp=100*(d-z),mac=float(r['mac']),joint=int(r['joint']),up=int(d>z))
shared=[];changes2=[]
for a in ('color','W','C/0','C/5','W/0','W/5'):
    by=group(select([r for r in modes if r['anchor']=='physical'],a),'id','db','spectrum','mode')
    mapped=[{s['method']:s for s in g if s['paired']=='1'} for g in by.values()]
    assert len(by)==384*(6 if a=='color' else 2 if a=='W' else 3 if a[0]=='C' else 1)
    for x,y in pairs:
        matched=[(int(v[x]['id']),parameters(v[x]),parameters(v[y])) for v in mapped if x in v and y in v]
        if not matched:continue
        for k in matched[0][1]:
            parents=np.zeros((48,3))
            for j,s,t in matched:parents[j]+=[s[k],t[k],1]
            first,second,total=parents.sum(axis=0)
            arr=B@parents
            assert np.min(arr[:,2])>0
            lo,hi=np.percentile((arr[:,0]-arr[:,1])/arr[:,2],[2.5,97.5])
            shared.append(dict(area=a,method=x,base=y,metric=k,n=len(matched),opportunities=len(by),
                parents=int((parents[:,2]>0).sum()),first=first/total,second=second/total,
                delta=(first-second)/total,lo=lo,hi=hi))
        both=sum(int(t['joint'])*int(s['joint']) for _,s,t in matched)
        up=sum(int(s['joint']) for _,s,t in matched)-both
        down=sum(int(t['joint']) for _,s,t in matched)-both
        changes2.append(dict(area=a,method=x,base=y,matched=len(matched),up=up,down=down,
           both=both,neither=len(matched)-both-up-down,
           gained=sum(v[x]['joint']=='1' for v in mapped if x in v and y not in v),
           lost=sum(v[y]['joint']=='1' for v in mapped if y in v and x not in v)))
emit('matched',shared);emit('same_modes',changes2)
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(13,5.25),sharey=True,gridspec_kw={'width_ratios':[1.2,1.2,1.]})
def get(s,k,a='color',q='f1'):
    return next(t[q] for t in summary if t['panel']==s and t['area']==a and t['method']==k)
order=['raw','raw+P','Wjoint','preWjoint','MU','preMU','M','M+P','preM']
tones=['#8793a6','#446081','#674693','#9d67ad','#e19143','#bc5908','#067684','#52a89e','#005b46']
for i,(ax,label,s,metric) in enumerate(zip(axes,['Simulated system','Measured truss','Near pair recovery'],['sim-physical','field-held','sim-physical'],['f1','f1','near_both'])):
    x=np.array([get(s,k,'color',metric) for k in order])*100.
    ax.barh(order,x,color=tones,height=.52)
    ax.set_xlim(0,110 if i!=1 else 62)
    for j,value in enumerate(x):ax.text(value+1,j,f'{value:.1f}',va='center',fontsize=9)
    ax.set_title(label+'\n'+['Physical truth   ·   F1 (%)','Held hit   ·   F1 (%)','Both modes   ·   hits (%)'][i],loc='left',fontsize=11,pad=10)
    ax.spines[:].set_visible(False);ax.grid(axis='x',color='#ddd',lw=.6);ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5,labelsize=9)
axes[0].invert_yaxis()
fig.subplots_adjust(left=.096,right=.985,top=.75,bottom=.17,wspace=.13)
fig.text(.024,.91,'Does applying the spatial filter first help?',fontsize=15,fontweight='bold')
fig.text(.024,.038,'0 / 5 dB colored noise   |   pre = before denoising, +P = after   |   Truss agreement is repeatability on one rig, not ground-truth accuracy.',fontsize=9)
fig.savefig(out/'overview.png',dpi=160);plt.close(fig)
manifest=dict(inputs=archive,shard_head=sig[1],source_run=os.environ['UPSTREAM'],controls=checks,
              updates=0,nfe=billed,nfe_total=billed+chain['nfe_total'],teacher=z['teacher'],bs=z['bs'],code=sha(Path(__file__)),prior=sha(D/'clockgate'/'OK.json'),
              scores=len(scores),modal_records=len(modes),measurements=len(inputs),bootstrap=[277541,4000],
              csd=audit,conditional_rows=len(cov),undefined=empty,files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix!='.log'})
(out/'OK.json').write_text(json.dumps(manifest,allow_nan=False,indent=1)+'\n')
verify(out)
print('Verified',manifest,flush=True)
