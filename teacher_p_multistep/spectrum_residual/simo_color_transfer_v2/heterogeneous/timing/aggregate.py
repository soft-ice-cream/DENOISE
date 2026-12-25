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
prev=root.parent/'spatial'/'artifacts'/'vecclose'
prior=verify(prev)
assert prior['updates']==0 and prior['sample_equivalents']==147456
methods=['clean','raw','Wjoint','MU','M','shiftMU','shiftM']
spectra={'W','Mx','X','R'}
scores=[];modes=[];changes=[];physics=[];ctrl=[];inputs=[];billed=0;archive={};driver=set()
for i in range(6):
    t=f'T{i:02d}';p=D/t
    z=verify(p);archive[t]=sha(p/'OK.json')
    src,run,h=(p/'source.txt').read_text().split()
    assert run==os.environ['UPSTREAM'] and src==h
    assert z['updates']==0 and z['nfe']==29184 and z['count']==1064 and z['inputs']==608
    assert z['previous']==sha(prev/'OK.json') and z['freq']==list(range(40,301))
    assert z['teacher']=='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
    assert z['bs']=='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
    for k,v in z['source'].items():assert sha(repo/k)==v,k
    if i:assert sig==(z['source'],z['reference'],h)
    sig=(z['source'],z['reference'],h)
    billed+=z['nfe'];driver.add(z['drive'])
    for dst,filename,n in [(scores,'scores.csv',1064),(modes,'modes.csv.gz',3584),
        (inputs,'identity.csv.gz',608),(changes,'changes.csv',384),(physics,'physics.csv',8),(ctrl,'controls.csv',24)]:
        data=rows(p/filename)
        assert len(data)==n
        if dst is physics:assert all(v['force']==z['drive'] for v in data)
        dst.extend(data)
assert billed==175104 and len(driver)==6
for k in ['clean','shape','eigen','id']:assert len({r[k] for r in physics})==48
assert sorted(int(r['id']) for r in physics)==list(range(48))
checks={k:max(float(a[k]) for a in physics) for k in ['foh_time','double','dynamic','alias','formula','foh_continuous','finite_gap']}
assert max(checks[k] for k in ['foh_time','double','dynamic','alias','formula'])<1.e-8
sn=[]
for q,t in group(inputs,'dataset','identity','drive','rep','db').items():
    assert len(t)==4 and {r['spectrum'] for r in t}==spectra
    assert len({r['innovation'] for r in t})==1
    for r in t:
        assert r['Y']==r['raw'] and int(r['move'])+int(r['peak'])==sig[1]
        assert abs(float(r['expected'])-int(r['db']))<1e-9
        if r['spectrum']=='W':assert r['M']==r['MU'] and r['shiftMU']==r['shiftM']
assert len({r['innovation'] for r in inputs})==len(inputs)//4
assert len({r['Y'] for r in inputs})==len(inputs)
for (s,d,b),t in group(inputs,'dataset','db','spectrum').items():
    x=[float(r['band']) for r in t]
    sn.append(dict(dataset=s,db=d,spectrum=b,n=len(t),mean=np.mean(x),p05=np.percentile(x,5),p95=np.percentile(x,95)))
emit('snr',sn)
units=['dataset','id','db','spectrum','holdout']
def key(r):return tuple(r[k] for k in units)
mp=group(modes,*units,'method')
bags=group(scores,*units,'anchor')
empty=0
for k,t in bags.items():
    assert len(t)==7 and {r['method'] for r in t}==set(methods)
    assert len({r['R'] for r in t})==1
    M={r['method']:r for r in t}
    if k[3]=='W':
        for f,b in [('M','MU'),('shiftM','shiftMU')]:assert M[f]['digest']==M[b]['digest']
    if k[-1]=='physical':
        assert all(r['id']==k[1] and k[0]=='sim' for r in t)
        h={r['method']:r for r in bags[k[:-1]+('held',)]}
        assert all(M[m]['digest']==h[m]['digest'] and M[m]['P']==h[m]['P'] for m in methods)
    for r in t:
        R,P,J=[int(r[x]) for x in ['R','P','J']]
        assert 0<=J<=int(r['paired'])<=min(R,P)
        if R+P:assert abs(float(r['f1'])-2*J/(R+P))<1e-13
        else:assert not r['f1'];empty+=1
        if k[-1]=='physical':
            mm=mp[k[:-1]+(r['method'],)]
            assert len(mm)==R and sum(int(u['joint']) for u in mm)==J
            assert sum(int(u['weak'])*int(u['joint']) for u in mm)==int(r['weak_joint'])
assert len(bags)==912 and len(mp)==2688
for r in changes:
    assert abs(sum(float(r[k]) for k in ['control','noise','white','spectral'])-float(r['L']))<1e-12
    a=bags[('sim',r['id'],r['db'],r['spectrum'],'2','physical')]
    e={u['method']:int(u['J']) for u in a}
    assert e[r['first']]==int(r['win'])+int(r['both']) and e[r['second']]==int(r['loss'])+int(r['both'])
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
sets=['sim-physical','sim-held','field-held']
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
                for k in (['case'] if q=='field-held' else ['case','cell','nmode','near','high']):
                    for (b,),w in group(t,k).items():
                        sub.append(dict(tag,split=k,level=b,**summarize(w)))
emit('summary',summary);emit('by_parent',parent);emit('subgroups',sub)
crows=[]
for k in ['all','high','nmode','near']:
    for keys,data in group(ctrl,*(['control'] if k=='all' else ['control',k])).items():
        crows.append(dict(control=keys[0],split=k,level=keys[-1] if len(keys)>1 else '-',**summarize(data),
                       gap_to_infinite=avg([float(v['gap_to_infinite']) for v in data])))
emit('references',crows)
rng=np.random.default_rng(277141)
B=np.zeros((4000,48))
for i in range(8):B[:,i::8]=rng.multinomial(6,np.full(6,1/6),size=4000)
assert np.all(B.sum(axis=1)==48)
pairs=[('raw','clean'),('Wjoint','raw'),('MU','raw'),('M','raw'),('MU','Wjoint'),('M','Wjoint'),
       ('M','MU'),('shiftMU','MU'),('shiftM','M'),('shiftM','shiftMU'),('shiftM','Wjoint')]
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
                n=6 if q=='field-held' else 48
                def values(k):return np.array([num(idx[q,a,k,j][val]) for j in range(n)])
                y=values(m)-values(l)
                if np.isfinite(y).any():ab[q]=y
            if 'sim-held' in ab:ab['held_minus_true']=ab['sim-held']-ab['sim-physical']
            for q,y in ab.items():
                v,w=ci(y)
                dif.append(dict(panel=q,area=a,method=m,base=l,metric=val,delta=avg(y),
                    lo=v,hi=w,positive=int((y>1e-14).sum()),negative=int((y< -1e-14).sum()),
                    tie=int((abs(y)<=1e-14).sum()),paired=int(np.isfinite(y).sum())))
emit('contrasts',dif)
res=[]
for a in areas:
    for (x,y),u in group(select(changes,a),'first','second').items():
        s={k:sum(int(r[k]) for r in u) for k in ('win','loss','both','clean_win','clean_loss')}
        g={k:avg([num(r[k]) for r in u]) for k in ('control','noise','white','spectral','L')}
        res.append(dict(area=a,method=x,base=y,n=len(u),**s,**g))
emit('attribution',res)
def class0(r):
    return 'below30' if num(r['level'])< -30 else 'weak' if int(r['weak']) else 'above15'
classes=[]
for a in ['color','W','C/0','C/5']:
    for r in select(modes,a):
        r['class0']=class0(r)
    for (m,c),u in group(select(modes,a),'method','class0').items():
        classes.append(dict(area=a,method=m,peak_class=c,count=len(u),aligned=sum(int(r['paired']) for r in u),
            accepted=sum(int(r['joint']) for r in u),recall=avg([int(r['joint']) for r in u])))
emit('modal_levels',classes)
print('Checks passed',billed,checks,empty,flush=True)
# Secondary audit: same true mode on both sides. Use physical, not held labels.
def parameters(r):
    z,d,g,f=[float(r[k]) for k in ('zeta','damping','freq','fd')]
    assert 0<z<1 and 0<d<1
    a=g/np.sqrt(1.-d*d);true=f/np.sqrt(1.-z*z)
    return dict(fn_abs=abs(a-true)/true,df_hz=abs(g-f),z_signed=(d-z)/z,z_abs=abs(d-z)/z,
                z_delta_pp=100*(d-z),mac=float(r['mac']),joint=int(r['joint']),up=int(d>z))
shared=[];changes2=[]
for a in ('color','W','C/0','C/5','W/0','W/5'):
    by=group(select(modes,a),'id','db','spectrum','mode')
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
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bcc9ce',
                     'axes.labelcolor':'#344855','text.color':'#152d37','xtick.color':'#344855','ytick.color':'#344855'})
fig,axs=plt.subplots(1,3,figsize=(12,4.4),sharey=True)
cols=['#c37220','#125671']
for j,(ax,q,title) in enumerate(zip(axs,sets,['Driven simulation / true poles','Same data / third-hit reference','Real truss / third-hit reference'])):
    for k,a in enumerate(['W','color']):
        pts=[100*next(r['f1'] for r in summary if r['panel']==q and r['method']==m and r['area']==a) for m in methods]
        bars=ax.barh(np.arange(7)+.19*(2*k-1),pts,height=.34,color=cols[k],label=['White','Colored'][k])
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
    ax.set_title(title,loc='left',fontsize=10,fontweight='bold')
    ax.set_xlim(0,116);ax.set_xticks([0,25,50,75,100]);ax.set_yticks(range(7),['No injection']+methods[1:])
    ax.grid(axis='x',alpha=.21);ax.set_axisbelow(True);ax.set_xlabel('Frequency + MAC F1 (%)')
axs[0].invert_yaxis()
fig.subplots_adjust(top=.78,bottom=.19,left=.11,right=.97,wspace=.18)
fig.text(.031,.924,'How much does the reference change the verdict?',fontsize=15,fontweight='bold')
fig.text(.031,.042,'0 and 5 dB added noise, 3 outputs, 4 sequential drive points. Every estimate uses two impacts per point. Real truss values measure agreement, not truth.',fontsize=8)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.97,.977))
fig.savefig(out/'overview.png',dpi=165);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
for ax,a in zip(axs,['W','color']):
    tags=[('MU','raw'),('MU','Wjoint'),('M','MU'),('shiftMU','MU'),('shiftM','M'),('shiftM','Wjoint')]
    for k,q in enumerate(sets):
        v=[next(r for r in dif if r['panel']==q and r['area']==a and r['metric']=='f1' and r['method']==m and r['base']==l) for m,l in tags]
        ys=np.arange(len(tags))+.23*(k-1)
        col=['#12637c','#92b8b8','#c06111'][k]
        if k<2:ax.hlines(ys,[100*r['lo'] for r in v],[100*r['hi'] for r in v],color=col,linewidth=2)
        ax.scatter([100*r['delta'] for r in v],ys,color=col,marker=['o','D','s'][k],
                   label=['Simulation, truth','Simulation, third hit','Real truss, third hit'][k],s=26,zorder=3)
    ax.set_title('White' if a=='W' else 'Colored',loc='left',fontweight='bold',fontsize=11)
    ax.axvline(0,color='#758793',lw=1);ax.grid(axis='x',alpha=.18)
    ax.set_xlabel('Paired change in joint F1 (percentage points)')
    ax.set_yticks(range(len(tags)),[m+' vs '+l for m,l in tags]);ax.margins(x=.11,y=.1)
axs[0].invert_yaxis()
fig.subplots_adjust(top=.78,bottom=.19,left=.175,right=.97,wspace=.12)
fig.text(.026,.923,'Paired comparisons',fontsize=15,fontweight='bold')
fig.text(.03,.04,'Lines are 95% stratified structure bootstrap intervals for the simulations. Field measurements reuse one truss and are shown descriptively.',fontsize=8)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper right',ncol=3,frameon=False,bbox_to_anchor=(.97,.977))
fig.savefig(out/'effects.png',dpi=165);plt.close(fig)
manifest=dict(inputs=archive,shard_head=sig[2],source_run=os.environ['UPSTREAM'],target_sample=sig[1],
              updates=0,nfe=billed,teacher=z['teacher'],bs=z['bs'],code=sha(Path(__file__)),prior=sha(prev/'OK.json'),
              scores=len(scores),modal_records=len(modes),measurements=len(inputs),bootstrap=[277141,4000],
              checks=checks,undefined=empty,files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.suffix!='.log'})
(out/'OK.json').write_text(json.dumps(manifest,allow_nan=False,indent=1)+'\n')
verify(out)
