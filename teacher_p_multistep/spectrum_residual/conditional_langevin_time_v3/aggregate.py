"""Summarize matched 24-evaluation readouts, without any model calls."""
from conditional_langevin_v2.frozen import m,chk,match
from pathlib import Path
from collections import defaultdict
import numpy as np, json
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'artifacts';dst=out/'summary';dst.mkdir()
parents=m.check();ids=[p['id'] for p in parents]
strata=sorted(set(p['stratum'] for p in parents))
blocks=[np.flatnonzero([p['stratum']==s for p in parents]) for s in strata]
assert list(map(len,blocks))==[16]*4
weights=np.zeros((10000,64));rng=np.random.default_rng(271460)
for j in blocks:weights[:,j]=rng.multinomial(16,np.ones(16)/16,10000)/64
ns=['D','L','HF','COMB'];steps=[48,96,192]
labels=['mixed','warm']
methods=['P1','P4C','BS']+[k+str(s) for s in steps for k in labels]
fields=['mse','frf','local','f1','extras','weak_hit','strong_hit','hits','reported','recall','near_pairs_both','complete','any_extra','high_abs']
freqfields=['extra10_20','hit10_20','extra_line','hit_line']
acc=defaultdict(list);traces=defaultdict(list);diag=[];rawchanges=[]
counter=[];checks={};budgets=[];identity=[]
def bands(x,y):
    d=(x*y).mean(-1)
    fx=np.fft.rfft(x,norm='ortho')[:,40:80]
    fy=np.fft.rfft(y,norm='ortho')[:,40:80]
    return np.array([d,2*np.sum((fx*fy.conj()).real,axis=1)/2048])
def prog(z,name):return z['method'].startswith(name)
def ratios(c):
    a,b=c[4]-c[0],c[5]-c[2]
    S=bands(a,b);V=.5*bands(a-b,a-b)
    return S,V
for n in ns:
    for rep in '01':
        rowrng=[]
        for half in 'ab':
            key=n+rep+half
            p=out/key;r=out/('s'+key)
            ni=m.read(p/'OK.json');ri=m.read(r/'OK.json')
            for dr,meta in [(p,ni),(r,ri)]:
                for filename,value in meta['files'].items():assert m.sha(dr/filename)==value
            checks[key]=[max(v['peak'] for v in ni['checks'].values()),max(v['rms'] for v in ni['checks'].values()),ri['replay_diff'],ri['replay_r00_f1']]
            budgets.append(dict(piece=key,seconds=ni['seconds'],replayed=ni['replayed'],extra=ni['extra'],evals=ni['evals']))
            waves=np.load(p/'waves.npz');ds=np.load(p/'diagnostics.npz')
            resumed=np.load(p/'resume.npz')
            assert int(resumed['counter'])==192 and np.isfinite(resumed['z']).all()
            assert list(waves['ids'])==list(resumed['ids'])==list(ds['ids'])
            gen=np.random.default_rng();gen.bit_generator.state=json.loads(str(resumed['rng']))
            rowrng.append(gen.bit_generator.state)
            assert ds['path'].shape==(192,2,32,4)
            traces[n].append(ds['path'].mean((1,2)))
            idlist=list(waves['ids'])
            assert idlist==(ids[:32] if half=='a' else ids[32:])
            dr={(q['id'],int(q['step'])):q for q in m.rows(p/'numbers.csv')}
            for s in steps:
                c=ds['chains'+str(s)]
                S,V=ratios(c)
                diff=waves['warm'+str(s)]-waves['mixed'+str(s)]
                val=bands(diff,diff)
                identity.append(abs(S/4+V/8-val).max())
                for i,pid in enumerate(idlist):
                    u=dr[pid,s]
                    q={k:float(v) for k,v in u.items() if k not in ['step','id','tag']}
                    assert abs(q['window']-S[0,i]-V[0,i])<1e-10
                    assert abs(q['window_low']-S[1,i]-V[1,i])<1e-10
                    diag.append(dict(noise=n,rep=rep,id=pid,step=s,**q,sys=S[0,i],fluct=V[0,i],
                                sys_low=S[1,i],fluct_low=V[1,i],output_low=val[1,i],
                                end=ds['path'][s-1,:,i,1].mean(),end_low=ds['path'][s-1,:,i,2].mean()))
            ev=defaultdict(lambda:np.zeros(6))
            poles=defaultdict(list);targets=defaultdict(set)
            for v in m.rows(r/'events.csv'):
                f=float(v['fd']);extra=v['target']=='-1';method=v['method'];pid=v['id']
                low=10<=f<20;line=min(abs(f-i) for i in [50,100,150])<=1
                ev[pid,method]+=np.array([low*extra,low*(not extra),line*extra,line*(not extra),extra,not extra])
                if extra:poles[pid,method].append(f)
                else:targets[pid,method].add(int(v['target']))
            for z in m.rows(r/'records.csv'):
                v=np.array([float(z[k]) for k in fields])
                assert v[4]+v[7]==v[8] and v[5]+v[6]==v[7]
                nm=z['method'];lab=z['reader'];pid=z['id']
                if lab=='R00':
                    e=ev[pid,nm]
                    assert np.array_equal(e[-2:],v[[4,7]])
                    v=np.r_[v,e[:4]]
                acc[n,lab,'BS' if nm.startswith('BS') else nm,pid].append(v)
            for pid in idlist:
                for a,b in [('warm192','warm48'),('mixed192','mixed48'),('warm192','mixed192'),('warm48','mixed48')]:
                    old=poles[pid,b];now=poles[pid,a];joint=match(old,now)
                    i=targets[pid,a];j=targets[pid,b]
                    peak=parents[ids.index(pid)]['isolated_h_peak']
                    weak={l for l,t in enumerate(peak) if t<=.2*max(peak)}
                    rawchanges.append(dict(noise=n,rep=rep,id=pid,method=a,reference=b,
                        removed=len(old)-len(joint),added=len(now)-len(joint),same=len(joint),
                        weak_gain=len((i-j)&weak),weak_lost=len((j-i)&weak),strong_gain=len((i-j)-weak),strong_lost=len((j-i)-weak)))
        assert rowrng[0]==rowrng[1]
assert max(identity)<1e-12
m.table(dst/'differences_by_record.csv',diag)
m.table(dst/'turnover.csv',rawchanges)
m.table(dst/'compute.csv',budgets)
metrics=[];pairs=[];byid=[];sub=[];summary=[];dm=[];pathrows=[]
plan=[(k+str(i),k+'48') for k in labels for i in [96,192]]
plan+=[('warm'+str(i),'mixed'+str(i)) for i in steps]
plan+=[(k+'192',b) for k in labels for b in ['P1','P4C','BS',k+'96']]
def contrast(v,names,meta,dest):
    q=weights@v
    l,h=np.quantile(q,[.025,.975],axis=0)
    for j,name in enumerate(names):
        c=v[:,j];dest.append(dict(**meta,metric=name,delta=c.mean(),lo=l[j],hi=h[j],less=int((c<0).sum()),equal=int((c==0).sum()),more=int((c>0).sum())))
for n in ['DL']+ns:
    select=['D','L'] if n=='DL' else [n]
    u=np.mean([v for z in select for v in traces[z]],0)
    for i,t in enumerate(u):pathrows.append(dict(noise=n,step=i+1,state=t[0],prediction=t[1],low10_20=t[2],band=t[3]))
    keys=['end','end_low','window','window_low','independent','output','output_low','sys','fluct','sys_low','fluct_low']
    mem={}
    for step in steps:
        q=[z for z in diag if z['step']==step and z['noise'] in select]
        assert len(q)==128*len(select)
        values=np.array([[z[k] for k in keys] for z in q])
        byp=np.stack([values[[j for j,x in enumerate(q) if x['id']==pid]].mean(0) for pid in ids])
        mem[step]=byp
        av={k:x for k,x in zip(keys,byp.mean(0))}
        av.update({k:np.median([r[k] for r in q]) for k in ['mixed_rhat','warm_rhat','mixed_closure','warm_closure','mixed_drift','warm_drift','ratio']})
        av.update(relative_to_independent=av['window']/av['independent'],fraction_low=av['window_low']/av['window'],
                  rms_relative_to_random=np.sqrt(av['window']/av['independent']))
        summary.append(dict(noise=n,step=step,**av))
        contrast(byp,keys,dict(noise=n,step=step,reference=0),dm)
        if step>48:contrast(byp-mem[48],keys,dict(noise=n,step=step,reference=48),dm)
    for lab in ['R00','R11']:
        v={}
        flds=fields+freqfields if lab=='R00' else fields
        for method in methods:
            plist=[]
            for pid in ids:
                values=[v0 for z in select for v0 in acc[z,lab,method,pid]]
                assert len(values)==2*len(select)*(3 if method=='BS' else 1)
                plist.append(np.mean(values,0))
            mat=np.array(plist)
            assert np.isfinite(mat).all()
            v[method]=mat
            key=dict(noise=n,reader=lab,method=method)
            metrics.append(dict(**key,**dict(zip(flds,mat.mean(0)))))
            for i,row in enumerate(mat):byid.append(dict(**key,id=ids[i],st=parents[i]['stratum'],**dict(zip(flds,row))))
            for st,idx in zip(strata,blocks):sub.append(dict(**key,stratum=st,**dict(zip(flds,mat[idx].mean(0)))))
        for x,y in plan:contrast(v[x]-v[y],flds,dict(noise=n,reader=lab,method=x,reference=y),pairs)
        # Direct method-by-time interaction; two separate CIs are not a difference test.
        contrast((v['warm192']-v['mixed192'])-(v['warm48']-v['mixed48']),flds,
                  dict(noise=n,reader=lab,method='interaction192',reference='interaction48'),pairs)
for k,v in [('main',metrics),('parent',byid),('pairs',pairs),('strata',sub),('memory',summary),('memory_bootstrap',dm),('path',pathrows)]:
    m.table(dst/(k+'.csv'),v)
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for ax,key,title in zip(axes,['prediction','low10_20'],['Full signal','10–20 Hz contribution']):
    for c,n in zip(['#106e79','#c1532d','#8061a8','#60656e'],ns):
        vals=[x[key] for x in pathrows if x['noise']==n]
        ax.semilogy(np.arange(1,193),vals,color=c,lw=1.65,label=n)
    for step in steps:ax.axvspan(step-23,step,color='#2a7b5b',alpha=.08)
    ax.legend(frameon=False,ncol=2);ax.grid(alpha=.18);ax.set_title(title)
    ax.set_xlabel('Teacher evaluation');ax.set_xlim(1,192)
axes[0].set_ylabel('Mean squared difference, matched innovations')
fig.suptitle('Initialization memory   |   shaded windows have equal length')
fig.savefig(dst/'memory.png',dpi=165);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12.5,6.9),layout='constrained')
for ax,key,title,factor in zip(axes.flat,['extras','extra10_20','weak_hit','f1','frf','mse'],
        ['Unmatched reports','10–20 Hz unmatched','Weak hits','Modal F1 (%)','Complex FRF error (%)','MSE × 1000'],[1,1,1,100,100,1000]):
    def get(name):return next(r[key]*factor for r in metrics if r['noise']=='DL' and r['reader']=='R00' and r['method']==name)
    for lab,c in zip(labels,['#c1532d','#106e79']):
        ax.plot(steps,[get(lab+str(k)) for k in steps],'-o',color=c,lw=2,label=lab)
    for lab,c,ls in [('P1','#777777','--'),('P4C','#8053aa',':'),('BS','#568237','-.')]:
        ax.axhline(get(lab),c=c,ls=ls,label=lab,lw=1.3)
    ax.set_title(title);ax.set_xticks(steps);ax.grid(alpha=.18);ax.set_xlabel('Steps per chain')
axes[0,0].legend(ncol=2,frameon=False,fontsize=8)
fig.suptitle('D and L equally weighted   |   64 parents   |   R00')
fig.savefig(dst/'time.png',dpi=165);plt.close(fig)
m.done(dst,parents=64,checks=checks,identity_max=max(identity),bootstrap=10000,seed=271460,
       evals=sum(a['evals'] for a in budgets),replayed=sum(a['replayed'] for a in budgets),extra=sum(a['extra'] for a in budgets))
print('Finished',len(byid),len(pairs),max(identity))
