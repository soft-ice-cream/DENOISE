"""Paired held-out frequency responses and 6-output impact SIMO modal reproducibility."""
from pathlib import Path
import numpy as np, csv, json, hashlib
import matplotlib.pyplot as plt
from scipy import signal
from ippt_plscf import check,mac,pair,poles,residues
p=Path('outputs/eth_frame/pilot')
dest=p/'simo'
dest.mkdir(exist_ok=True)
source=json.loads((p/'source.json').read_text())
assert source['sha']==hashlib.sha256((p/'measurements.npz').read_bytes()).hexdigest()
data=np.load(p/'measurements.npz')
assert data['raw'].shape==(3,6,2048)
methods=['long32','raw4','roundtrip','P1','P4','PC']
def write(name,rows):
    with (dest/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rel(x,y):return float(np.linalg.norm(x-y)/np.linalg.norm(y))
def avg(x):return float(np.mean(x)) if len(x) else None
def stable(H,f):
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
        v,n=min(run,key=lambda a:abs(a[0].imag-ff))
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
def ident(name,h,f):
    modes=stable(h[:,:,None],f)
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
        title={'long32':'Original, 32 s','raw4':'Original, 4 s','roundtrip':'4 s, resampling only','P1':'Teacher P, 1 step','P4':'Teacher P, 4 steps','PC':'Spectral correction','H1':'Other raw impacts, H1, 32 s'}
        ax.set(xlim=(2,40),ylim=(ymax*1e-6,ymax),xlabel='Frequency (Hz)',ylabel='|Acceleration / force|  (file units)',
               title=f'ETH frame   /   Test {test}, hit {hidx}   /   '+title[k])
        ax.grid(alpha=.2);ax.legend(ncol=4,fontsize=8)
        fig.savefig(dest/f'T{test}_{k}.png',dpi=145);plt.close(fig)
refs_used=[]; grid=[]; shortlinks=[]
for g,(test,hidx) in enumerate(source['cases']):
    test=str(test)
    u=data['Y'+test]
    force=data['F'+test]
    order=data['order'+test]
    assert order[0]==hidx and len(set(order))==len(order)
    rr={'long32':u[0],'raw4':u[0,:,:400]}
    for k,m in zip(['raw','P1','P4','PC'],methods[2:]):
        rr[m]=signal.resample(data[k][g],400,axis=-1)
    assert rel(rr['raw4'],rr['roundtrip'])<1e-10
    for duration in [32,4]:
        N=100*duration
        freq=np.fft.rfftfreq(N,.01)
        F0=np.fft.rfft(force[:,:N])
        U0=np.fft.rfft(u[:,:,:N])
        Y0={k:np.fft.rfft(v,n=N) for k,v in rr.items() if duration==32 or k!='long32'}
        sub=np.arange(1,len(order))
        for hi in [40,20]:
            mask=force_mask(F0,hi)
            f=freq[mask];F=F0[:,mask]
            assert len(f)>.8*(hi-2)*duration
            baseline=dict(test=test,strike=hidx,reference_s=duration,upper_hz=hi)
            tag=f'T{test}_R{duration}_{hi}'
            print(tag,len(f),'bins',flush=True)
            ref=h1(U0[:,:,mask],F,sub).T
            H={k:(v[:,mask]/F[0]).T for k,v in Y0.items()}
            modes={k:ident(tag+'_'+k,h,f) for k,h in dict(H,H1=ref).items()}
            R=modes['H1']
            if hi==40:
                curves[tag+'_frequency']=f
                for m,h in dict(H,H1=ref).items():curves[tag+'_'+m]=h
                if duration==32:plotgroup(test,hidx,f,dict(H,H1=ref))
            for m,h in H.items():
                key=dict(**baseline,arm=m)
                folds.append(dict(**key,bins=len(f),frf=rel(h,ref),response=rel(h*F[0,:,None],ref*F[0,:,None]),
                    change4=rel(rr[m][:,:400],rr['raw4']),inband_change=rel(h,H['raw4'])))
                if duration==32:
                    kgrid=(np.arange(len(freq))[mask]%8)==0
                    grid.append(dict(**key,native_bins=sum(kgrid),frf=rel(h[kgrid],ref[kgrid]),response=rel((h*F[0,:,None])[kgrid],(ref*F[0,:,None])[kgrid])))
                for tol in [.50,.25]:
                    stat,a=comparison(R,modes[m],modes['raw4'],tol)
                    rows.append(dict(**key,**stat))
                    for j,q in enumerate(R):
                        v=a.get(j)
                        t=modes[m][v] if v is not None else None
                        matches.append(dict(**key,tol=tol,reference=j,fref=q['f'],zref=q['z'],testmode=v,
                                    f=t['f'] if t else None,z=t['z'] if t else None,MAC=mac(q['shape'],t['shape']) if t else None))
            if hi!=40:continue
            for j in sub:
                other=sub[sub!=j]
                re=h1(U0[:,:,mask],F,other).T
                r=stable(re[:,:,None],f)
                refs_used.append(dict(**baseline,remove=order[j],weight=np.mean(abs(F[j])**2/np.sum(abs(F[sub])**2,axis=0)),ref_shift=rel(re,ref),n_modes=len(r)))
                for m,h in H.items():
                    stat,a=comparison(r,modes[m],modes['raw4'],.5)
                    sensitivity.append(dict(**baseline,remove=order[j],arm=m,frf=rel(h,re),**stat))
            if duration==32:
                long_modes=modes
            else:
                for m in H:
                    stat,a=comparison(long_modes['H1'],modes[m],modes['raw4'],.5)
                    shortlinks.append(dict(test=test,strike=hidx,arm=m,**stat))
write('modal',rows);write('frf',folds);write('poles',details);write('matches',matches)
write('reference_influence',refs_used);write('omit_one',sensitivity)
write('shared_bins',grid);write('native_vs_long',shortlinks)
np.savez_compressed(dest/'shapes.npz',**shapes)
np.savez_compressed(dest/'frf.npz',**curves)
sums=[]
for dur in (32,4):
 for hi in (40,20):
  for tol in (.50,.25):
   for m in methods:
    ss=[x for x in rows if x['reference_s']==dur and x['upper_hz']==hi and x['arm']==m and x['tol']==tol]
    if not ss:continue
    assert len(ss)==3
    fs=[x for x in folds if x['reference_s']==dur and x['upper_hz']==hi and x['arm']==m]
    total=lambda k:sum(r[k] for r in ss)
    def wt(k,n):
        return sum(r[k]*r[n] for r in ss if r[n])/total(n) if total(n) else None
    d=dict(reference_s=dur,upper_hz=hi,tol=tol,arm=m,frf=avg([x['frf'] for x in fs]),response=avg([x['response'] for x in fs]),
         **{k:total(k) for k in ['refs','selected','hit','miss','extra','consistent','common']},
         F1=2*total('hit')/max(1,total('refs')+total('selected')),
         **{k:wt(k,'hit') for k in ['df','dz','mac']},**{k:wt(k,'common') for k in ['ddf','ddz','dmac']})
    sums.append(d)
    if hi==40 and tol==.5:print(d)
write('summary',sums)
assert len(folds)==66 and len(rows)==132
assert all(r['hit']+r['extra']==r['selected'] and r['miss']+r['hit']==r['refs'] for r in rows)
assert all(abs(r['inband_change'])<1e-10 for r in folds if r['arm']=='roundtrip')
assert all(np.isfinite(r['frf']) for r in folds)
print('Completed ETH paired evaluation')
