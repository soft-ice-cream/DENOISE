"""Post-hoc transfer accounting on three sealed physical and truss batches (no network)."""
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
runs=['clocksum','clockgate','clockfinal']
rates=[175104,87552,188928]
core=['raw','Wjoint','MU','M']
def keep(r):
    return r['method'] in core and ((r['dataset']=='field' and r['anchor']=='held') or
                                    (r['dataset']=='sim' and r['anchor']=='physical'))
archive={};loads=[];records=[];mobs=[];link=0;err=0.;okcounts=0;traces=[];truth={}
for letter,name,cost in zip('TKQ',runs,rates,strict=True):
    ok=verify(D/name);archive[name]=sha(D/name/'OK.json')
    assert ok['updates']==0 and ok['nfe']==cost
    if loads:assert (ok['teacher'],ok['bs'])==loads[-1]
    loads.append((ok['teacher'],ok['bs']))
    for i in range(6):
        t=letter+str(i).zfill(2);w=D/t;info=verify(w)
        assert sha(w/'OK.json')==ok['inputs'][t]
        assert info['updates']==0 and info['nfe']*6==cost
        for f,h in info['source'].items():assert sha(repo/f)==h
        a=rows(w/'scores.csv')
        assert len(a)==info['count']
        for u in a:
            n,j,p=map(int,[u['R'],u['J'],u['P']])
            assert int(u['miss'])==n-j and int(u['unmatched'])+int(u['rejected'])==p-j
            if n+p:err=max(err,abs(2*j/(n+p)-float(u['f1'])))
            else:assert not u['f1']
            if keep(u):
                assert n>0 and u['f1']
                u.update(batch=letter,sid=48*'TKQ'.index(letter)+int(u['id']) if u['dataset']=='sim' else int(u['id']))
                records.append(u)
        for r in rows(w/'modes.csv.gz'):
            if r['dataset']=='sim' and r['method'] in core:
                sid=48*'TKQ'.index(letter)+int(r['id'])
                obs=(float(r['fd']),float(r['zeta']),int(r['weak']),int(r['near_mode']))
                key=(sid,int(r['mode']))
                assert truth.setdefault(key,obs)==obs
                if int(r['paired']):
                    assert abs(float(r['freq'])-obs[0])<=8.+1e-12 and int(r['joint'])==int(float(r['mac'])>=.8)
                else:assert int(r['joint'])==0
                mobs.append(dict(r,sid=sid))
        meta=rows(w/'identity.csv.gz')
        for _,chunk in group(meta,'dataset','identity','drive','rep','db').items():
            assert len(chunk)==4 and len({q['innovation'] for q in chunk})==1
            ref={q['spectrum']:q for q in chunk}
            assert ref['X']['diagonal']==ref['R']['diagonal'] and ref['W']['M']==ref['W']['MU']
            link+=1
        okcounts+=len(a)
assert okcounts==19152 and len(records)==3*(48+18)*8*4 and len(truth)==1152 and len(mobs)==1152*8*4
assert err<1e-12 and link==2736
detail=group(mobs,'sid','db','spectrum','method')
entry=group(records,'dataset','batch','sid','db','holdout','spectrum')
for k,a in entry.items():
    assert len(a)==4 and {r['method'] for r in a}==set(core) and len({r['R'] for r in a})==1
    if k[-1]=='W':
        assert len({r['digest'] for r in a if r['method'] in ('M','MU')})==1
    for r in a:
        if k[0]=='field':continue
        v=detail[r['sid'],r['db'],r['spectrum'],r['method']]
        assert len(v)==int(r['R']) and sum(int(u['joint']) for u in v)==int(r['J'])
        assert sum(int(u['joint'])*int(u['weak']) for u in v)==int(r['weak_joint'])
        for obj,attr in [('weak','weak'),('near','near_mode')]:
            trial=[int(q['joint']) for q in v if int(q[attr])]
            if obj=='near':
                if trial:assert len(trial)==2 and all(trial)==bool(int(r['near_both']))
                else:assert not r['near_both']
            if obj=='weak':assert len(trial)==int(r['weak'])
def val(r,key):return num(r.get(key))
def isasp(r,m):
    if m=='all':return r['spectrum']!='W'
    return r['spectrum']==m
def describe(rows0):
    v={f:avg([val(r,f) for r in rows0]) for f in ('R','P','J','miss','rejected','unmatched','f1','freq_f1','soft','rel','held_frf','near_both','loss')}
    return dict(v,rows=len(rows0),weak=sum(int(r.get('weak') or 0) for r in rows0),
                weak_yes=sum(int(r.get('weak_joint') or 0) for r in rows0),
                near_n=sum(bool(r.get('near_both')) for r in rows0),
                near_yes=sum(int(r.get('near_both') or 0) for r in rows0))
for (s,m),t in group(records,'dataset','method').items():
    for reg in ('all','W','R','Mx','X'):
        part=[r for r in t if isasp(r,reg)]
        for split in (['batch','case','db','nmode','near','high'] if s=='sim' else ['batch','case','db']):
            for (level,),u in group(part,split).items():
                traces.append(dict(panel=s,area=reg,method=m,split=split,level=level,**describe(u)))
        traces.append(dict(panel=s,area=reg,method=m,split='all',level='all',**describe(part)))
emit('performance',traces)
# Fixed accounting of the gain relative to the identical benchmark under each spectrum.
# A white realization is paired with each of its colored counterparts, not counted as three systems.
def asmap(g):return {v['method']:v for v in g}
delta=[]
for key,grp in entry.items():
    if key[-1]=='W':continue
    t=asmap(grp);w=asmap(entry[key[:-1]+('W',)])
    S,run,i,db,h,spec=key
    r=t['M']
    for comparator in ['Wjoint','raw']:
        row=dict(panel=S,batch=run,id=i,case=r['case'],db=db,holdout=h,spectrum=spec,base=comparator,
            nmode=r.get('nmode'),high=r.get('high'),near=r.get('near'))
        for metric in ('f1','rel','J','P','unmatched','rejected','freq_f1','held_frf','loss'):
            start=val(w['MU'],metric)-val(w[comparator],metric)
            uncond=val(t['MU'],metric)-val(t[comparator],metric)
            spectral=val(t['M'],metric)-val(t['MU'],metric)
            net=val(t['M'],metric)-val(t[comparator],metric)
            assert abs(start+(uncond-start)+spectral-net)<1e-12
            for name,v in zip(('white','shift','correction','net'),(start,uncond-start,spectral,net)):
                row[metric+'_'+name]=v
        for k,m,b in [('M',t['M'],t[comparator]),('MU',t['MU'],t[comparator]),('W',w['MU'],w[comparator]),('C',t['M'],t['MU'])]:
            n=int(m['R'])+int(m['P']);p=int(b['R'])+int(b['P'])
            j=int(m['J']);v=int(b['J'])
            row[k+'_hit']=(j-v)*(1/n+1/p);row[k+'_count']=(j+v)*(1/n-1/p)
            assert abs(row[k+'_hit']+row[k+'_count']-float(m['f1'])+float(b['f1']))<1e-12
        delta.append(row)
emit('transfer_rows',delta)
rng=np.random.default_rng(277631)
mult=np.zeros((4000,144))
for first in range(0,144,48):
    for i in range(8):
        mult[:,first+i:first+48:8]=rng.multinomial(6,np.full(6,1/6),size=4000)
assert np.all(mult.sum(axis=1)==144)
def boot(X):
    Y=mult@X
    return np.percentile(Y/144,[2.5,97.5],axis=0)
effects=[];disagree=[]
def push(s,sel,where,comp,r):
    m={i:v for (i,),v in group(r,'id').items()}
    ismain=(s=='sim' and len(m)==144)
    cols=[col for col in r[0] if col.endswith(('_white','_shift','_correction','_net','_hit','_count'))]
    ids=sorted(m)
    vals=np.asarray([[float(x[k]) for k in cols] for i in ids for x in m[i]])
    assert np.isfinite(vals).all() and len({len(L) for L in m.values()})==1
    A=vals.reshape(len(ids),-1,len(cols)).mean(axis=1)
    bounds=boot(A) if ismain else [[None]*len(cols)]*2
    if ismain:assert ids==list(range(144))
    tag=dict(panel=s,area=sel,subset=where,base=comp,records=len(r),parents=len(ids))
    for j,k in enumerate(cols):
        effects.append(dict(tag,term=k,mean=A[:,j].mean(),lo=bounds[0][j],hi=bounds[1][j],
               positive=int((A[:,j]>1e-12).sum()),negative=int((A[:,j]<-1e-12).sum())))
    for t in ['net','correction']:
        z=[p for p in r if p['rel_'+t]<-1e-12]
        disagree.append(dict(tag,term=t,frf_better=len(z),f1_worse_in_better=sum(p['f1_'+t]<-1e-12 for p in z),
              f1_better_in_better=sum(p['f1_'+t]>1e-12 for p in z),
              frf_worse=sum(p['rel_'+t]>1e-12 for p in r),
              f1_better_in_worse=sum(p['f1_'+t]>1e-12 and p['rel_'+t]>1e-12 for p in r)))
for (s,c),t in group(delta,'panel','base').items():
    for area in ['all','Mx','X','R']:
        part=[r for r in t if isasp(r,area)]
        push(s,area,'all',c,part)
        if area!='all':continue
        for k in (['case','batch','db','nmode','near','high'] if s=='sim' else ['case','batch','db']):
            for (lev,),ll in group(part,k).items():push(s,area,k+'='+str(lev),c,ll)
emit('mean_effects',effects);emit('discordance',disagree)
# Paired opportunities, with uncertainty resampled at the structure level, including zero-weak parents.
events=[]
for reg in ('all','W','Mx','X','R'):
    keys=group([r for r in mobs if isasp(r,reg)],'sid','db','spectrum','mode')
    for level in ('all','weak','near_mode'):
        slots=[asmap(g) for g in keys.values() if level=='all' or int(g[0][level])]
        assert all(len(r)==4 for r in slots)
        for m,b in [('M','MU'),('M','Wjoint'),('M','raw'),('MU','Wjoint'),('MU','raw')]:
            v=np.zeros((144,7))
            for u in slots:
                r=u[m];l=u[b];g=int(r['joint']);f=int(l['joint'])
                v[r['sid']]+=[g,f,1,g*(1-f),f*(1-g),int(r['paired']),int(l['paired'])]
            y=mult@v
            q=y[:,2]>0
            diff=(y[q,0]-y[q,1])/y[q,2]
            lo,hi=np.percentile(diff,[2.5,97.5])
            g,f,n,add,drop,p,p0=v.sum(axis=0).astype(int)
            assert g-f==add-drop
            events.append(dict(area=reg,band=level,method=m,base=b,parents=int((v[:,2]>0).sum()),n=n,hits=g,previous=f,
                paired=p,paired0=p0,new=add,lost=drop,delta=(g-f)/n,lo=lo,hi=hi,draws=int(q.sum())))
emit('opportunities',events)
compact=[r for r in effects if r['term'].startswith('f1_') or r['term'] in ('rel_net','rel_correction','C_hit','C_count','M_hit','M_count','J_net','P_net','freq_f1_net','unmatched_net','rejected_net')]
emit('focus',compact)
# Independent recomputation of all individual summaries from the committed shards.
for batch,name in zip('TKQ',runs,strict=True):
    for x in rows(D/name/'summary.csv'):
        if x['area'] not in ('color','W','Mx','X','R') or x['panel'] not in ('sim-physical','field-held') or x['method'] not in core:continue
        one=next(r for r in traces if r['panel']==x['panel'].split('-')[0] and r['area']==('all' if x['area']=='color' else x['area']) and r['method']==x['method'] and r['split']=='batch' and r['level']==batch)
        for k in ('f1','freq_f1','soft','rel','held_frf','J','P','loss'):
            err=max(err,abs(one[k]-float(x[k])))
assert err<1.e-12
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(11.4,5.2),sharex=True)
keys=['white','shift','correction','net']
texts=['White gap','Noise change','Spectrum head','Final gap']
for sid,(panel,ax) in enumerate(zip(['sim','field'],axs)):
    a=[x for x in effects if x['panel']==panel and x['base']=='Wjoint' and x['area']=='all' and x['subset']=='all']
    delta0=np.array([next(x['mean'] for x in a if x['term']=='f1_'+k) for k in keys])*100
    b0=np.array([0,delta0[0],sum(delta0[:2]),0]);end=delta0+b0
    assert abs(end[2]-end[3])<1e-9
    ax.axhline(0,color='#2a3c4c',lw=.8)
    for i,(base,n,y) in enumerate(zip(b0,delta0,end)):
        color=('#198263' if n>0 else '#bd5338') if i!=3 else '#38597d'
        ax.bar(i,n,bottom=base,width=.65,color=color)
        if i!=3:ax.plot([i+.325,i+.675],[y,y],c='#697782',ls='--',lw=.7)
        ax.text(i,y+(.8 if n>0 else -.8),f'{n:+.2f}',ha='center',va='bottom' if n>0 else 'top',size=10,weight='bold',color=color)
    ax.set_xticks(range(4),texts,fontsize=9)
    ax.set_title(['Ground truth   |   144 simulated structures','Held hit   |   one measured truss'][sid],loc='left',size=12,pad=11)
    ax.grid(axis='y',color='#e4e7e9');ax.set_axisbelow(True);ax.set_ylim(min(-23.,min(end)-4),max(10.,max(end)+4))
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
axs[0].set_ylabel('Joint F1 gap  (percentage points)')
fig.subplots_adjust(top=.79,bottom=.19,left=.08,right=.985,wspace=.16)
fig.text(.023,.91,'Where the gap to multichannel empirical Wiener comes from',fontsize=15,weight='bold')
fig.text(.025,.046,'0 and 5 dB. White baseline gap + change in relative performance under color + spectral adjustment = final gap. No model updates.',fontsize=9)
fig.savefig(out/'gap.png',dpi=165);plt.close(fig)
manifest=dict(inputs=archive,updates=0,new_nfe=0,checks=dict(rows=okcounts,seen=len(records),linked=link,
    modes=len(truth),max_error=err),bootstrap=[277631,4000],teacher=loads[0][0],bs=loads[0][1],
    code=sha(Path(__file__)),files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix!='.log'})
(out/'OK.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
verify(out)
print('Rechecked',manifest,flush=True)
