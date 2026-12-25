"""Post-hoc repeatability across added noise and archived F/J sessions; no model calls."""
from verify_common import *
from collections import Counter
import matplotlib.pyplot as plt
ledger=verify(D/'vectruss');verify(D/'vecplot')
S=['274921','276101','276102']
ref={}; base={}; orig={}; panel={}; poles={};native=defaultdict(dict);historical=defaultdict(dict)
cases=[]; cp={}; errors=[]
def design(r):
    return r['case'],r['holdout'],r['rep'],r['N']
def valid(r):
    return r['spectrum'] not in ('W','native')
def idx(r):return design(r)+(r['spectrum'],r['db'])
def roll(r):return (idx(r),r['seed'],r['method'])
def report(r):
    c=int(r['refs']);n=design(r)
    if n in ref:assert ref[n]==c
    ref[n]=c
    assert c+int(r['reported'])>0
    assert abs(num(r['joint_f1'])-2*num(r['joint'])/(c+int(r['reported'])))<1e-10
    return r
def target(r):return int(r['target'])
matches=defaultdict(dict);cubes={}
for i in range(6):
    src=D/f'J{i:02d}';out0=old/f'F{i:02d}';j=verify(src);p=verify(out0)
    assert j['case']==p['case'] and sha(src/'OK.json')==ledger['jobs'][src.name]
    cases.append(j['case'])
    for r in rows(out0/'single_pairs.csv'):
        if r['layout']!='multi_ref':continue
        report(r)
        if r['spectrum']=='native':base[design(r)]=r
        elif valid(r):orig[idx(r),r['method']]=r
    for r in rows(out0/'links.csv'):
        if r['layout']!='multi_ref':continue
        if r['spectrum']=='native':native[design(r)][target(r)]=num(r['mac'])
        elif valid(r):historical[idx(r),r['method']][target(r)]=num(r['mac'])
    for r in rows(src/'results.csv'):
        if not valid(r):continue
        assert roll(r) not in panel
        panel[roll(r)]=report(r)
    for r in gz(src/'links.csv.gz'):
        if not valid(r):continue
        a=target(r);matches[roll(r)][a]=num(r['mac'])
        loc=(r['case'],r['holdout'],a)
        f=num(r['ref_freq'])
        if loc in poles:assert abs(poles[loc]-f)<1e-8
        poles[loc]=f
    for r in gz(src/'cubes.csv.gz'):
        if valid(r):cubes[idx(r),r['seed'],target(r)]=r
    for r in rows(src/'replay.csv'):errors.append(r)
    for r in rows(src/'identity.csv'):
        if r['seed']==S[0]:
            for method in ('raw','MU','M','Wjoint'):
                a=int(r['exact_'+method])
                if (r['case'],method) not in cp:cp[r['case'],method]=[]
                cp[r['case'],method].append(a)
assert len(base)==54 and len(cases)==6
for k,r in base.items():
    assert sum(v>=.8 for v in native[k].values())==int(r['joint'])
for tag,src in [(historical,orig),(matches,panel)]:
    for k,r in src.items():
        assert len(tag[k])==int(r['matched']) and sum(v>=.8 for v in tag[k].values())==int(r['joint'])
        assert all(0<=t<int(r['refs']) for t in tag[k])
cohort=sorted({x[0] for x in panel})
assert len(cohort)==324 and len(panel)==len(cohort)*3*12
def status(x,i):
    if i not in x:return -1
    return int(x[i]>=.8)
def pair(g,u,v):
    return (int(u==1)-int(v==1)) if not g or min(u,v)>=0 else 0
def nrow(x):return None if x is None else float(x)
def mean(q):return float(np.mean(q)) if len(q) else None
def pp(q):return None if not len(q) else 100*float(np.mean(q))
def keep(r):return r['N']=='2'
replay=[];units=[];inspect0=[];matrix=[]
for n in ['1','2']:
    subset=[k for k in cohort if k[3]==n]
    for arm in ('raw','Wjoint','MU','M'):
        a=[orig[k,arm] for k in subset];b=[panel[k,S[0],arm] for k in subset]
        diff=np.array([num(y['joint_f1'])-num(x['joint_f1']) for x,y in zip(a,b)])
        same=np.array([num(y['same_rel'])-num(x['same_frf']) for x,y in zip(a,b)])
        dist=np.array([num(y['rel'])-num(x['frf']) for x,y in zip(a,b)])
        def change(t):return sum(u[t]!=v[t] for u,v in zip(a,b))
        def switches(k):
            x=historical[k,arm];y=matches[k,S[0],arm]
            return sum(int(status(x,i)==1)!=int(status(y,i)==1) for i in range(ref[k[:4]]))
        replay.append(dict(N=n,method=arm,n=len(a),earlier=mean([num(x['joint_f1']) for x in a]),
             now=mean([num(y['joint_f1']) for y in b]),pp=pp(diff),mae_pp=pp(abs(diff)),max_pp=100*max(abs(diff)),
             any_f1=int(sum(abs(diff)>1e-10)),different_reports=change('reported'),different_joint=change('joint'),
             switched=sum(switches(k) for k in subset),max_rel=max(abs(dist)),max_same=max(abs(same))))
        for k,x,y,v,d in zip(subset,a,b,diff,dist):
            if min(cp[k[0],arm])==1:assert abs(v)<1e-9
            inspect0.append(dict(case=k[0],holdout=k[1],rep=k[2],N=n,spectrum=k[4],db=k[5],method=arm,
                 equal_hashes_in_case=sum(cp[k[0],arm]),n_hashes=len(cp[k[0],arm]),delta_pp=v*100,
                 rel_delta=d,report_delta=int(y['reported'])-int(x['reported']),changed=switches(k)))
    for k in subset:
        for i in range(ref[k[:4]]):
            loc=k[0],k[1],i
            r=dict(case=k[0],holdout=k[1],rep=k[2],N=n,spectrum=k[4],db=k[5],target=i,
                   ref_hz=poles.get(loc),native=status(native[k[:4]],i),native_mac=native[k[:4]].get(i))
            for s,alias in zip(['old']+S,['old','replay','A','B']):
                for arm in ('raw','Wjoint','MU','M','Norm'):
                    if s=='old' and arm=='Norm':continue
                    z=historical[k,arm] if s=='old' else matches[k,s,arm]
                    r[alias+'_'+arm]=status(z,i)
                    r[alias+'_'+arm+'_mac']=z.get(i)
                q=r[alias+'_M'];u=r[alias+'_MU']
                r[alias+'_event']=pair(True,q,u)
                if s!='old' and min(q,u)>=0:
                    w=cubes[k,s,i]
                    assert int(w['cross'])==r[alias+'_event'] and w['resolved']=='1'
                    r[alias+'_gap']=num(w['gap'])
                    for t in ('poles','direction','drive'):r[alias+'_'+t]=num(w[t+'_pp'])
                else:
                    for t in ('gap','poles','direction','drive'):r[alias+'_'+t]=None
            units.append(r)
assert len(units)==sum(ref[k[:4]] for k in cohort)
for n in ['1','2']:
    u=[r for r in units if r['N']==n]
    for first,second in [('old','replay'),('old','A'),('old','B'),('A','B')]:
        for j in (-1,1):
            s=[r for r in u if r[first+'_event']==j]
            def event(r):
                m=r[second+'_M'];a=r[second+'_MU']
                if min(m,a)<0:return 'no_pair'
                return {j:'same',0:'tie',-j:'reverse'}[r[second+'_event']]
            hist=Counter(map(event,s))
            matrix.append(dict(N=n,first=first,second=second,event=j,n=len(s),
                **{k:hist[k] for k in ['same','reverse','tie','no_pair']},native_joint=sum(r['native']==1 for r in s),
                native_nofreq=sum(r['native']==-1 for r in s)))
tab(out/'replay.csv',replay);tab(out/'replay_detail.csv',inspect0)
tab(out/'event_overlap.csv',matrix);tab(out/'reference_grid.csv',units)
anchor=[];switch=[];budget=[]
for n in ['1','2']:
    u=[r for r in units if r['N']==n]
    for name in ('all','joint','mac_miss','freq_miss'):
        group=[v for v in u if name=='all' or {1:'joint',0:'mac_miss',-1:'freq_miss'}[v['native']]==name]
        for method in ('raw','Wjoint','MU','M','Norm'):
            get=lambda k:[v[k+'_'+method] for v in group]
            at=np.array([get(k) for k in ('A','B')])
            anchor.append(dict(N=n,anchor=name,method=method,opportunities=len(group),
                    freq=mean((at>=0).ravel()),joint=mean((at==1).ravel()),
                    both=int(sum(np.all(at==1,axis=0))),once=int(sum(np.sum(at==1,axis=0)==1)),
                    neither=int(sum(np.all(at!=1,axis=0)))))
        for a,b in [('M','MU'),('Norm','M'),('Wjoint','M')]:
            def gain(r,c):return int(r[c+'_'+a]==1)-int(r[c+'_'+b]==1)
            x,y=[np.array([gain(r,c) for r in group]) for c in ['A','B']]
            switch.append(dict(N=n,anchor=name,first=a,second=b,opportunities=len(group),wins=int(sum(x>0)+sum(y>0)),
                       losses=int(sum(x<0)+sum(y<0)),repeat_wins=int(sum((x>0)&(y>0))),
                       repeat_losses=int(sum((x<0)&(y<0))),opposite=int(sum(x*y<0))))
    for a,b in [('M','MU'),('Norm','M'),('Wjoint','M'),('Wjoint','Norm')]:
        for seedset in [S[1:2],S[2:],S[1:]]:
            pool=[]
            for k in cohort:
                if k[3]!=n:continue
                for s in seedset:
                    va=panel[k,s,a];vb=panel[k,s,b]
                    x=identity(va,vb,{j:int(w>=.8) for j,w in matches[k,s,a].items()},{j:int(w>=.8) for j,w in matches[k,s,b].items()})
                    pool.append(x)
            h=means(pool,['only_pair_pp','mac_flip_pp','reports_pp','total_pp'])
            assert abs(h['total_pp']-h['only_pair_pp']-h['mac_flip_pp']-h['reports_pp'])<1.e-9
            budget.append(dict(N=n,first=a,second=b,dataset=seedset[0] if len(seedset)==1 else 'new',**h))
tab(out/'native.csv',anchor);tab(out/'joint_changes.csv',switch);tab(out/'wiener_gap.csv',budget)
slices=[];hot=[]
for n in ['1','2']:
    sub=[v for v in units if v['N']==n]
    for c in ('A','B'):
        for sign in (-1,0,1):
            s=[r for r in sub if r[c+'_event']==sign and r[c+'_gap'] is not None]
            col=lambda a:[r[c+'_'+a] for r in s]
            slices.append(dict(N=n,seed=c,event=sign,n=len(s),min_gap=min(col('gap')),median_gap=float(np.median(col('gap'))),
                   gap_lt01=sum(z<.1 for z in col('gap')),mean_delta_mac=mean(np.array(col('M_mac'))-np.array(col('MU_mac'))),
                   near=mean((np.minimum(abs(np.array(col('M_mac'))-.8),abs(np.array(col('MU_mac'))-.8))<.02))))
    counts=defaultdict(list)
    for r in sub:counts[r['case'],r['holdout'],r['target']].append(r)
    for (case,h,i),g in counts.items():
        r=g[0]
        assert len(g)==(6 if n=='2' else 12)
        meta=dict(case=case,holdout=h,target=i,N=n,ref_hz=r['ref_hz'],opportunities=len(g))
        for c in ('A','B'):
            for arm in ('raw','Wjoint','MU','M','Norm'):
                meta[c+'_'+arm]=sum(q[c+'_'+arm]==1 for q in g)
            meta[c+'_mac_lost']=sum(q[c+'_event']==-1 for q in g)
        meta['lost_both']=sum(q['A_event']==-1 and q['B_event']==-1 for q in g)
        meta['loss_joint']=sum(meta[s+'_MU']-meta[s+'_M'] for s in ('A','B'))
        hot.append(meta)
tab(out/'singular_gap.csv',slices)
tab(out/'per_reference.csv',sorted(hot,key=lambda r:-r['loss_joint']))
fig,axes=plt.subplots(1,2,figsize=(11,4.45))
names=['raw','Wjoint','MU','M','Norm']
for ax,n in zip(axes,['1','2']):
    pos=np.arange(len(names))
    for p,lab,col in [(-1,'Repeat hits agree before injection','#145a88'),(1,'All reference modes','#b77709')]:
        g=[next(x for x in anchor if x['N']==n and x['anchor']==('joint' if p<0 else 'all') and x['method']==m) for m in names]
        heights=np.array([100*r['joint'] for r in g])
        bars=ax.bar(pos+p*.19,heights,width=.365,label=lab,color=col)
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
    ax.set_xticks(pos,['Raw','Wiener','MU','M','Norm'])
    ax.set_ylim(0,100);ax.set_title(('One hit' if n=='1' else 'Two hits')+' per excitation location',loc='left',weight='bold')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axes[0].set_ylabel('Recall with frequency and shape (%)')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
fig.tight_layout(rect=[0,.09,1,.99]);fig.savefig(out/'native.png',dpi=140);plt.close(fig)
write_ok(out,updates=0,nfe=0,cases=cases,grid=len(units),records=len(panel),source=sha(D/'vectruss/OK.json'),
  plot=sha(D/'vecplot/OK.json'),code=sha(Path(__file__)),design=sha(A/'REPEAT_DESIGN.md'),
  original={f'F{i:02d}':sha(old/f'F{i:02d}/OK.json') for i in range(6)})
