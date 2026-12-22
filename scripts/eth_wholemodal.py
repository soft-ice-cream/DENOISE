"""Paired held-out frequency responses and 6-output impact SIMO modal reproducibility."""
from pathlib import Path
import numpy as np, csv, json, hashlib
import matplotlib.pyplot as plt
from scipy import signal
from ippt_plscf import check,mac,pair,poles,residues
p=Path('outputs/eth_frame/whole')
dest=p/'simo'
dest.mkdir(exist_ok=True)
source=json.loads((p/'source.json').read_text())
assert source['sha']==hashlib.sha256((p/'measurements.npz').read_bytes()).hexdigest()
data=np.load(p/'measurements.npz')
def write(name,rows):
    with (dest/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rel(x,y):return float(np.linalg.norm(x-y)/np.linalg.norm(y))
def avg(x):return float(np.mean(x)) if len(x) else None
def stable(H,f,upper=False):
    runs=[];prev=[];idx=[]
    for n in range(8,41,2):
        pp=poles(H,f,n)
        now=[dict(f=v.imag/(2*np.pi),z=-v.real/abs(v)) for v in pp]
        links=pair(now,prev,.25,True)
        keys=[]
        for j,d in enumerate(now):
            if j in links:key=idx[links[j]]
            else:key=len(runs);runs.append([])
            runs[key].append((pp[j],n));keys.append(key)
        prev,idx=now,keys
    cand=[]
    for run in sorted(runs,key=lambda a:-len(a)):
        if len(run)<3:continue
        ff=np.median([v.imag for v,n in run])
        v,n=sorted(run,key=lambda q:(q[0].imag,q[1]))[(len(run)-1+int(upper))//2]
        if all(abs(v.imag-q[0].imag)>.5*np.pi for q in cand):cand.append((v,len(run),n))
    modes=residues(H,f,np.array([q[0] for q in cand]))
    return sorted([dict(m,orders=length,order=n) for m,(_,length,n) in zip(modes,cand)],key=lambda x:x['f'])
def selftest():
    c=check()
    f=np.arange(2,40.01,.25)
    dt=.5/(f[-1]+4)
    z=np.exp(2j*np.pi*f*dt)
    roots=np.array([-.23+5.6j*2*np.pi,-.3+6.8j*2*np.pi,-1.1+21j*2*np.pi,-1.5+24j*2*np.pi])
    s=np.exp(roots*dt)
    phi=np.random.default_rng(4).normal(size=(4,6))
    H=(1/(z[:,None]-s)+1/(z[:,None]-s.conj()))@phi
    modes=stable(H[:,:,None],f)
    err=[min(abs(t['f']-r.imag/(2*np.pi)) for t in modes) for r in roots]
    assert max(err)<.001,err
    return dict(original=c,exact_control_hz=err)
ctrl=selftest()
print(ctrl)
(dest/'control.json').write_text(json.dumps(ctrl))
rows=[];matches=[];details=[];shapes={};curves={};folds=[];sensitivity=[]
def ident(name,h,f,upper):
    modes=stable(h[:,:,None],f,upper)
    for j,d in enumerate(modes):
        key=name+'_'+str(j)
        shapes[key]=d['shape']
        details.append(dict(uid=key,**{k:v for k,v in d.items() if k!='shape'}))
    return modes
def h1(yy,ff,sub):
    return np.einsum('icf,if->cf',yy[sub],ff[sub].conj())/np.sum(abs(ff[sub])**2,axis=0)
def force_mask(F,hi):
    b=(freq>=2)&(freq<=hi)
    return b & (abs(F)>=.1*np.max(abs(F[:,b]),axis=-1,keepdims=True)).all(0)

def comparison(r,t,base,matchtol):
    a=pair(r,t,matchtol)
    orig=pair(r,base,matchtol)
    both=sorted(set(a)&set(orig))
    def fields(q,v,j):
        pred=q[v[j]]
        return np.array([abs(pred['f']-r[j]['f']),100*abs(pred['z']-r[j]['z']),mac(pred['shape'],r[j]['shape'])])
    err=[fields(t,a,j) for j in a]
    de=[fields(t,a,j)-fields(base,orig,j) for j in both]
    stats=dict(tol=matchtol,refs=len(r),selected=len(t),hit=len(a),miss=len(r)-len(a),extra=len(t)-len(a),
        consistent=sum(int(v[2]>=.80) for v in err),common=len(both),
        df=avg([e[0] for e in err]),dz=avg([e[1] for e in err]),mac=avg([e[2] for e in err]),
        ddf=avg([e[0] for e in de]),ddz=avg([e[1] for e in de]),dmac=avg([e[2] for e in de]))
    return stats,a
def plotgroup(test,hidx,f,curves):
    top=max(abs(h).max() for h in curves.values())
    ymax=10**np.ceil(np.log10(top*3))
    for k,h in curves.items():
        fig,ax=plt.subplots(figsize=(10.2,4.4),layout='constrained')
        for i in range(6):
            ax.semilogy(f,np.maximum(abs(h[:,i]),1.e-18),lw=.75,label='ABCDEF'[i],alpha=.77)
        ax.semilogy(f,np.linalg.norm(h,axis=1),color='#162c40',lw=1.45,label='6-channel norm')
        title={'raw':'Raw full impact','Full1':'Global P, one step','Full4':'Global P, four steps','C':'Global backbone, one step','OLA1':'Overlapping P, one step','OLA4':'Overlapping P, four steps','H1':'Other raw impacts, H1'}
        ax.set(xlim=(2,40),ylim=(ymax*1e-6,ymax),xlabel='Frequency (Hz)',ylabel='|Acceleration / force|  (file units)',
               title=f'ETH frame   /   Test {test}, hit {hidx}   /   '+title[k])
        ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=8)
        fig.savefig(dest/f'T{test}_{k}.png',dpi=145);plt.close(fig)

arms=['raw','C','Full1','Full4','OLA1','OLA4']
refs_used=[];times=[];cross=[]
for g,(test,hidx) in enumerate(source['cases']):
    order=data['order'+str(test)]
    assert order[0]==hidx and len(set(order))==len(order)
    keys=[f'{test}_{v}' for v in order]
    u=[data['Y'+k] for k in keys]
    force=[data['F'+k] for k in keys]
    sub=np.arange(1,len(order))
    rr={k:data[k+keys[0]] for k in arms[1:]}
    rr['raw']=u[0]
    bsize=u[0].shape[1]
    assert all(x.shape==(6,bsize) for x in rr.values())
    for m,x in rr.items():
        def norm(v):return np.linalg.norm(v)
        def cosine(v,w):return np.vdot(v,w)/max(1e-30,norm(v)*norm(w))
        d=x-u[0]
        times.append(dict(test=test,arm=m,seconds=bsize/100,rms=np.mean(x*x)**.5,
          change=rel(x,u[0]),change4=rel(x[:,:400],u[0][:,:400]),tail_change=rel(x[:,3200:],u[0][:,3200:]),
          tail_power_vs_raw=(norm(x[:,3200:])/norm(u[0][:,3200:]))**2,
          lag2048=cosine(x[:,2048:],x[:,:-2048]),correction_lag2048=cosine(d[:,2048:],d[:,:-2048]),
          jump2048_rms=np.mean(np.diff(x,axis=1)[:,2047::2048]**2)**.5/np.mean(np.diff(x,axis=1)**2)**.5))
        if m in ['raw','Full4','OLA4']:
            fig,axes=plt.subplots(6,1,sharex=True,figsize=(11,7),layout='constrained')
            for i,ax in enumerate(axes):
                ax.plot((np.arange(bsize)-10)/100,x[i],lw=.48,color='#165e80')
                ym=1.05*max(abs(rr[q][i]).max() for q in ['raw','Full4','OLA4'])
                ax.set(ylim=(-ym,ym),ylabel='ABCDEF'[i]);ax.grid(alpha=.2)
            axes[0].set_title(f'ETH Test {test}, hit {hidx}    /    {m}    /    native acceleration channels (file units)')
            axes[-1].set(xlabel='Time from peak force (s)',xlim=(-.1,(bsize-11)/100))
            fig.savefig(dest/f'T{test}_time_{m}.png',dpi=145);plt.close(fig)
    for dur,N in [('whole',10000),('first32',3200),('first2048',2048)]:
        freq=np.fft.rfftfreq(N,.01)
        F0=np.stack([np.fft.rfft(v,n=N) for v in force])
        U0=np.stack([np.fft.rfft(v,n=N) for v in u])
        y=rr.copy()
        if N==2048:
            for m in ('Prefix1','Prefix4'):y[m]=data[m+keys[0]]
        Y0={k:np.fft.rfft(v,n=N) for k,v in y.items()}
        for hi in (40,20):
            mask=force_mask(F0,hi)
            f=freq[mask];F=F0[:,mask]
            assert len(f)>.8*(hi-2)*N/100
            baseline=dict(test=test,strike=hidx,window=dur,upper_hz=hi)
            tag=f'T{test}_{dur}_{hi}'
            print(tag,len(f),'bins',flush=True)
            ref=h1(U0[:,:,mask],F,sub).T
            H={k:(v[:,mask]/F[0]).T for k,v in Y0.items()}
            if hi==40:
                curves[tag+'_frequency']=f
                for m,h in dict(H,H1=ref).items():curves[tag+'_'+m]=h
                if dur=='whole':
                    plotgroup(test,hidx,f,dict(H,H1=ref))
                    # Force, reference, grid and record are identical; vary response extent only.
                    for count in [400,2048,3200,bsize]:
                        for m,v in y.items():
                            ha=(np.fft.rfft(v[:,:count],n=N)[:,mask]/F[0]).T
                            cross.append(dict(test=test,points=count,arm=m,frf=rel(ha,ref),response=rel(ha*F[0,:,None],ref*F[0,:,None])))
            for m,h in H.items():
                folds.append(dict(**baseline,arm=m,bins=len(f),frf=rel(h,ref),response=rel(h*F[0,:,None],ref*F[0,:,None]),inband_change=rel(h,H['raw'])))
            for upper in ([False,True] if dur=='whole' else [False]):
                side='upper' if upper else 'lower'
                modes={k:ident(tag+'_'+side+'_'+k,h,f,upper) for k,h in dict(H,H1=ref).items()}
                R=modes['H1']
                for m,h in H.items():
                    key=dict(**baseline,side=side,arm=m)
                    for tol in [.50,.25]:
                        stat,a=comparison(R,modes[m],modes['raw'],tol)
                        rows.append(dict(**key,**stat))
                        for j,q in enumerate(R):
                            v=a.get(j)
                            t=modes[m][v] if v is not None else None
                            matches.append(dict(**key,tol=tol,reference=j,fref=q['f'],zref=q['z'],testmode=v,
                                            f=t['f'] if t else None,z=t['z'] if t else None,MAC=mac(q['shape'],t['shape']) if t else None))
                if hi!=40 or dur!='whole' or upper:continue
                for j in sub:
                    re=h1(U0[:,:,mask],F,sub[sub!=j]).T
                    r=stable(re[:,:,None],f)
                    refs_used.append(dict(**baseline,remove=order[j],weight=np.mean(abs(F[j])**2/np.sum(abs(F[sub])**2,axis=0)),ref_shift=rel(re,ref),n_modes=len(r)))
                    for m,h in H.items():
                        stat,a=comparison(r,modes[m],modes['raw'],.5)
                        sensitivity.append(dict(**baseline,remove=order[j],arm=m,frf=rel(h,re),**stat))
write('modal',rows);write('frf',folds);write('poles',details);write('matches',matches)
write('reference_influence',refs_used);write('omit_one',sensitivity)
write('tails',times);write('common_reference',cross)
np.savez_compressed(dest/'shapes.npz',**shapes)
np.savez_compressed(dest/'frf.npz',**curves)
sums=[]
for dur,side in [('whole','lower'),('whole','upper'),('first32','lower'),('first2048','lower')]:
 for hi in (40,20):
  for tol in (.50,.25):
   for m in arms+['Prefix1','Prefix4']:
    ss=[x for x in rows if x['window']==dur and x['side']==side and x['upper_hz']==hi and x['arm']==m and x['tol']==tol]
    if not ss:continue
    assert len(ss)==3
    fs=[x for x in folds if x['window']==dur and x['upper_hz']==hi and x['arm']==m]
    total=lambda k:sum(r[k] for r in ss)
    def wt(k,n):
        return sum(r[k]*r[n] for r in ss if r[n])/total(n) if total(n) else None
    d=dict(window=dur,side=side,upper_hz=hi,tol=tol,arm=m,frf=avg([x['frf'] for x in fs]),response=avg([x['response'] for x in fs]),
         **{k:total(k) for k in ['refs','selected','hit','miss','extra','consistent','common']},
         F1=2*total('hit')/max(1,total('refs')+total('selected')),
         **{k:wt(k,'hit') for k in ['df','dz','mac']},**{k:wt(k,'common') for k in ['ddf','ddz','dmac']})
    sums.append(d)
    if hi==40 and tol==.5:print(d)
write('summary',sums)
assert len(folds)==120 and len(rows)==312 and len(sensitivity)==78
assert all(r['hit']+r['extra']==r['selected'] and r['miss']+r['hit']==r['refs'] for r in rows)
assert all(np.isfinite(r['frf']) for r in folds)
old=list(csv.DictReader((p.parent/'pilot/simo/frf.csv').open()))
for d in folds:
    if d['arm']=='raw' and d['window']=='first32':
        r=next(row for row in old if int(row['test'])==d['test'] and row['reference_s']=='32' and row['arm']=='long32' and int(row['upper_hz'])==d['upper_hz'])
        assert abs(d['frf']-float(r['frf']))<1e-9
print('Completed paired whole-impact evaluation')
