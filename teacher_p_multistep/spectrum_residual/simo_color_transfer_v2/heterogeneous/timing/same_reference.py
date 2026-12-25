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
ok=verify(D/'clockaudit')
assert ok['updates']==ok['new_nfe']==0
methods=['raw','Wjoint','MU','M'];data=[];field=[];sourced={};aet=[]
summary=rows(D/'clockaudit'/'performance.csv')
for g,k in zip('TKQ',('clocksum','clockgate','clockfinal')):
    job=verify(D/k);assert sha(D/k/'OK.json')==ok['inputs'][k]
    for i in range(6):
        name=g+str(i).zfill(2)
        w=D/name;v=verify(w);sourced[name]=sha(w/'OK.json');assert sourced[name]==job['inputs'][name]
        for r in rows(w/'scores.csv'):
            if r['method'] not in methods or r['dataset']!='field':continue
            assert r['anchor'] in ['held','same'] and r['case']==v['case']
            data.append(dict(batch=g,**r))
        if g=='T':continue
        for r in rows(w/'modes.csv.gz'):
            if r['method'] not in methods or r['dataset']!='field':continue
            assert r['anchor'] in ['held','same'] and r['case']==v['case']
            field.append(dict(batch=g,**r))
tags=['case','anchor','holdout','db','spectrum']
sw=group(data,'batch',*tags,'method')
ind=group(field,'batch',*tags,'method')
assert len(sw)==5*144*4 and len(ind)==4*144*4
for k,items in sw.items():
    assert len(items)==1
    if k[0]=='T':continue
    q=items[0];v=ind[k]
    assert int(q['R'])==len(v) and int(q['J'])==sum(int(z['joint']) for z in v)
    other=('held' if k[2]=='same' else 'same')
    assert sw[k[:2]+(other,)+k[3:]][0]['digest']==q['digest']
# Only compare the same held reference (or same in-fold reference) across batches.
idx=group(field,*tags,'mode')
assert all(len(x)==8 for x in idx.values())
scat=[];pr=[]
def col(n):
    return 'W' if n=='W' else 'color'
def label(q):
    if int(q['joint']):return 'pass'
    if int(q['paired']):return 'mac'
    return 'no_freq'
for key,z in idx.items():
    assert len({(x['fd'],x['zeta']) for x in z})==1
    a={(x['batch'],x['method']):x for x in z}
    assert len(a)==8
    for name,reference in [('M','MU'),('M','Wjoint'),('MU','Wjoint'),('M','raw')]:
        row=dict(zip(tags+['mode'],key),fd=z[0]['fd'],zeta=z[0]['zeta'],method=name,base=reference,area=col(key[4]))
        for batch in ('K','Q'):
            u=a[batch,name];v=a[batch,reference]
            row[batch]=int(u['joint'])-int(v['joint'])
            row[batch+'_from']=label(v);row[batch+'_to']=label(u)
            for s in ('freq','mac','damping'):
                row[batch+'_from_'+s]=v[s];row[batch+'_to_'+s]=u[s]
        scat.append(row)
emit('paired_modes',scat)
def count(v):
    result=dict(n=len(v))
    for b in ['K','Q']:
        for action,s in [('gain',1),('loss',-1)]:
            result[b+'_'+action]=sum(x[b]==s for x in v)
            end='to' if s==-1 else 'from'
            result[b+'_'+action+'_mac']=sum(x[b]==s and x[f'{b}_{end}']=='mac' for x in v)
            result[b+'_'+action+'_freq']=sum(x[b]==s and x[f'{b}_{end}']=='no_freq' for x in v)
    result.update(repeat_gain=sum(x['K']==x['Q']==1 for x in v),repeat_loss=sum(x['K']==x['Q']==-1 for x in v),
        loss_to_gain=sum(x['K']==-1 and x['Q']==1 for x in v),gain_to_loss=sum(x['K']==1 and x['Q']==-1 for x in v))
    return result
for var in [['case'],['case','holdout','mode','fd'],[]]:
    fields=['anchor','area','method','base']+var
    out0=[]
    for key,g in group(scat,*fields).items():
        rr=dict(zip(fields,key));rr.update(count(g))
        if len(var)>1:
            rr.update(signed=rr['K_gain']+rr['Q_gain']-rr['K_loss']-rr['Q_loss'])
        out0.append(rr)
    emit({0:'repeats',1:'config',4:'reference_modes'}[len(var)],out0)
# Split shape-vs-frequency loss. Joint = frequency-only - rejection of paired frequencies by MAC.
part=[]
for key,z in group(data,'batch',*tags).items():
    method={x['method']:x for x in z};assert len(method)==4
    for name,reference in [('M','MU'),('M','Wjoint'),('MU','Wjoint'),('M','raw')]:
        u=method[name];v=method[reference]
        def d(k):return float(u[k])-float(v[k])
        p=dict(zip(['batch']+tags,key),method=name,base=reference,area=col(key[-1]))
        for h in ['f1','freq_f1','soft','P','J','rel','unmatched','rejected','loss','held_frf']:p[h]=d(h)
        p['shape']=d('f1')-d('freq_f1')
        assert abs(p['shape']+2*int(u['rejected'])/(int(u['R'])+int(u['P']))-2*int(v['rejected'])/(int(v['R'])+int(v['P'])))<1e-12
        part.append(p)
def pooled(t):
    info={'n':len(t)}
    for h in ['f1','freq_f1','shape','soft','P','J','rel','unmatched','rejected','loss','held_frf']:
        info[h]=np.mean([x[h] for x in t])
    return info
for j,v in enumerate([['batch','case'],['case'],['batch']]):
    box=[];names=['method','base','area','anchor']+v
    for k,t in group(part,*names).items():
        box.append(dict(zip(names,k),**pooled(t)))
    emit(['by_run_case','by_case','by_run'][j],box)
extra=[]
for (a,b,h,t),u in group(part,'method','base','anchor','area').items():
    w=[x for x in u if x['batch']!='T']
    for ff,sel in [('KQ',w)]+([('TKQ',u)] if h=='held' else []):
        for omit in ['none']+sorted({x['case'] for x in sel}):
            v=[x for x in sel if x['case']!=omit]
            out0=dict(method=a,base=b,anchor=h,area=t,batches=ff,omit=omit,**pooled(v))
            if omit=='none' and ff=='TKQ':
                yy={x['method']:x for x in summary if x['split']=='all' and x['panel']=='field' and x['area']==('all' if t=='color' else t)}
                assert abs(out0['f1']-float(yy[a]['f1'])+float(yy[b]['f1']))<1e-12
            extra.append(out0)
emit('omit_one',extra)
emit('paired_scores',part)
import matplotlib.pyplot as plt
cases=sorted({x['case'] for x in data})
fig,ax=plt.subplots(figsize=(10,5))
for j,(b,h,t,cl) in enumerate([('T','held','T held','#385677'),('K','held','K held','#01907c'),('Q','held','Q held','#bd5314'),('K','same','K same','#01907c'),('Q','same','Q same','#bd5314')]):
    view=[x for x in part if x['method']=='M' and x['base']=='MU' and x['area']=='color' and x['batch']==b and x['anchor']==h]
    y=np.array([pooled([r for r in view if r['case']==z])['f1']*100 for z in cases])
    ax.scatter(y,np.arange(len(cases))+.115*(j-2),facecolors=cl if h=='held' else 'none',edgecolors=cl,marker='o' if h=='held' else 's',lw=1.4,label=t,s=36)
ax.set_yticks(np.arange(len(cases)),cases);ax.invert_yaxis();ax.set_ylim(len(cases)-.5,-.55)
ax.axvline(0,lw=1,c='.4')
ax.set_axisbelow(True);ax.spines[:].set_visible(False);ax.grid(axis='x',color='#e4e7e9')
ax.set_xlabel('M minus MU   |   joint F1, percentage points',labelpad=8)
fig.text(.04,.914,'One truss, six mass configurations',size=15,weight='bold')
fig.text(.04,.035,'Held = third hit. Same = two measured hits before adding noise. Different markers reuse the same underlying structure.',size=9)
ax.legend(loc='upper right',bbox_to_anchor=(1,1.19),ncol=5,frameon=False,fontsize=8,columnspacing=.9)
fig.subplots_adjust(top=.79,left=.12,right=.98,bottom=.2)
fig.savefig(out/'sensitivity.png',dpi=160);plt.close(fig)
manifest=dict(inputs=sourced,previous=sha(D/'clockaudit'/'OK.json'),new_nfe=0,updates=0,
   scores=len(data),mode_records=len(field),opportunities=len(idx),code=sha(Path(__file__)),
   files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix!='.log'})
(out/'OK.json').write_text(json.dumps(manifest,allow_nan=False,indent=2)+'\n')
verify(out)
print(manifest)
