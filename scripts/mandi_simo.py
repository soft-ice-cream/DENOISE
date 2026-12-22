"""Paired held-out frequency responses and 12-output impact SIMO modal reproducibility."""
from pathlib import Path
import numpy as np, csv, json, hashlib
import matplotlib.pyplot as plt
from scipy import signal
from ippt_plscf import check,mac,pair,poles,residues
p=Path('outputs/mandi/pilot')
dest=p/'simo'
dest.mkdir(exist_ok=True)
source=json.loads((p/'source.json').read_text())
assert source['sha']==hashlib.sha256((p/'measurements.npz').read_bytes()).hexdigest()
data=np.load(p/'measurements.npz')
assert data['raw'].shape==(6,12,2048)
methods=['raw','P1','P4','PC']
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
    f=np.arange(2,80.01,.25)
    dt=.5/(f[-1]+4)
    z=np.exp(2j*np.pi*f*dt)
    roots=np.array([-.23+5.6j*2*np.pi,-.3+6.8j*2*np.pi,-1.1+21j*2*np.pi,-1.5+24j*2*np.pi])
    s=np.exp(roots*dt)
    phi=np.random.default_rng(4).normal(size=(4,12))
    H=(1/(z[:,None]-s)+1/(z[:,None]-s.conj()))@phi
    modes=stable(H[:,:,None],f)
    err=[min(abs(t['f']-r.imag/(2*np.pi)) for t in modes) for r in roots]
    assert max(err)<.001,err
    return dict(original=c,exact_control_hz=err)
ctrl=selftest()
print(ctrl)
(dest/'control.json').write_text(json.dumps(ctrl))
freq=np.fft.rfftfreq(2048,1/512)
FF={k:np.fft.rfft(data[k]) for k in ('force','full_force')}
YY={m:np.fft.rfft(data[m]) for m in methods}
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
for group,state in enumerate(['D3','D1']):
    sl=slice(3*group,3*group+3)
    forc=FF['force'][sl]
    for hi in (80,30):
        window=force_mask(forc,hi)
        f=freq[window]
        assert len(f)>(hi-2)*2
        F=forc[:,window]
        y={m:YY[m][sl][:,:,window] for m in methods}
        print(state,hi,len(f),'bins',flush=True)
        for i in range(3):
            ref=np.where(np.arange(3)!=i)[0]
            ref1=h1(y['raw'],F,ref).T
            H={m:(y[m][i]/F[i]).T for m in methods}
            a,b=[y['raw'][j]/F[j] for j in ref]
            spread=np.linalg.norm(a-b)/(.5*(np.linalg.norm(a)+np.linalg.norm(b)))
            key=f'{state}_h{i+1}_{hi}'
            base=dict(state=state,strike=i+1,upper_hz=hi)
            modes={m:ident(key+'_'+m,h,f) for m,h in dict(H,H1=ref1).items()}
            rr=modes['H1']
            curves[key+'_freq']=f
            for m,h in dict(H,H1=ref1).items():curves[key+'_'+m]=h
            if hi==80 and i==0:
                top=max(np.linalg.norm(h,axis=1).max() for h in list(H.values())+[ref1])
                for m,h in dict(H,H1=ref1).items():
                    fig,ax=plt.subplots(figsize=(10.6,4.3),layout='constrained')
                    for j in range(12):
                        ax.semilogy(f,abs(h[:,j]),color='#7ca4bd',alpha=.5,lw=.6)
                    ax.semilogy(f,np.linalg.norm(h,axis=1),lw=1.3,color='#004653',label='12-output norm')
                    ax.set(xlim=(2,80),ylim=(top*1e-5,top*1.2),xlabel='Frequency (Hz)',ylabel='Accelerance (m/s²)/N',title=f'IIT Mandi   /   {state}   /   '+('H1 from raw impacts 2 and 3' if m=='H1' else f'Impact 1   /   {m}'))
                    ax.grid(alpha=.2);ax.legend()
                    fig.savefig(dest/(state+'_'+m+'.png'),dpi=155);plt.close(fig)
            for m,h in H.items():
                folds.append(dict(**base,arm=m,bins=len(f),ref_pair_spread=spread,frf=rel(h,ref1),response=rel(h*F[i,:,None],ref1*F[i,:,None]),frf_move=rel(h,H['raw']),time_move=rel(data[m][group*3+i],data['raw'][group*3+i])))
            for tol in (.50,.25):
                links={m:pair(rr,modes[m],tol) for m in methods}
                for m in methods:
                    t=modes[m];a=links[m];count=len(a);both=sorted(set(a)&set(links['raw']))
                    def shape(j,arm):return mac(rr[j]['shape'],modes[arm][links[arm][j]]['shape'])
                    def delta(j,arm,k):return abs(rr[j][k]-modes[arm][links[arm][j]][k])
                    valid=[j for j in a if shape(j,m)>=.8]
                    rows.append(dict(**base,arm=m,match_tol=tol,refs=len(rr),est=len(t),hit=count,extra=len(t)-count,miss=len(rr)-count,consistent=len(valid),
                        df=avg([delta(j,m,'f') for j in a]),dz_pp=avg([100*delta(j,m,'z') for j in a]),mac=avg([shape(j,m) for j in a]),
                        common=len(both),dmac=avg([shape(j,m)-shape(j,'raw') for j in both]),ddf=avg([delta(j,m,'f')-delta(j,'raw','f') for j in both]),ddz=avg([100*(delta(j,m,'z')-delta(j,'raw','z')) for j in both])))
                    for j,q in enumerate(rr):
                        v=a.get(j)
                        matches.append(dict(**base,arm=m,tol=tol,reference=j,fref=q['f'],zref=q['z'],test=v,f=t[v]['f'] if v is not None else None,z=t[v]['z'] if v is not None else None,MAC=shape(j,m) if v is not None else None))
        # Keep the intersection of both force-quality masks for the paired gate control.
        mask=window & force_mask(FF['full_force'][sl],hi)
        assert mask.sum()>0
        for typ in FF:
            f2=FF[typ][sl][:,mask]
            for i in range(3):
                rr=h1(YY['raw'][sl][:,:,mask],f2,np.arange(3)!=i)
                for m in methods:
                    test=YY[m][sl][i][:,mask]/f2[i]
                    sensitivity.append(dict(state=state,hit=i+1,upper_hz=hi,arm=m,force=typ,bins=mask.sum(),frf=rel(test,rr),response=rel(test*f2[i],rr*f2[i])))
write('modal_by_hit',rows);write('frf_by_hit',folds);write('poles',details);write('matches',matches);write('force_window',sensitivity)
np.savez_compressed(dest/'shapes.npz',**shapes)
np.savez_compressed(dest/'frf.npz',**curves)
summary=[]
for hi in (80,30):
 for state in ['all','D3','D1']:
  for tol in (.5,.25):
   for m in methods:
    def keep(r):return r['upper_hz']==hi and (state=='all' or r['state']==state) and r['arm']==m
    sel=[r for r in rows if keep(r) and r['match_tol']==tol]
    rf=[r for r in folds if keep(r)]
    def tot(k):return sum(r[k] for r in sel)
    def mean(k):return avg([r[k] for r in rf])
    def wt(k,n):return sum(r[k]*r[n] for r in sel if r[n])/tot(n) if tot(n) else None
    def countbetter(k):
        raw=[r for r in folds if r['arm']=='raw' and r['upper_hz']==hi and (state=='all' or r['state']==state)]
        return sum(int(t[k]<s[k]) for t,s in zip(rf,raw))
    x=dict(upper=hi,state=state,tol=tol,arm=m,frf=mean('frf'),better=countbetter('frf'),response=mean('response'),better_Y=countbetter('response'),move=mean('time_move'),**{k:tot(k) for k in ('refs','est','hit','miss','extra','consistent','common')},F1=2*tot('hit')/max(1,tot('refs')+tot('est')),**{k:wt(k,'hit') for k in ['df','dz_pp','mac']},**{k:wt(k,'common') for k in ['ddf','ddz','dmac']})
    summary.append(x)
    if state=='all' and tol==.5:print(x)
write('summary',summary)
# Diagnostics at native sampling rate. Background and the two sides of the impact are not independent strikes.
qc=[]
inputrows=list(csv.DictReader((p/'channels.csv').open()))
fig,axs=plt.subplots(2,2,figsize=(11,6),layout='constrained')
for i,pre in enumerate(data['pre']):
    state=['D3','D1'][i//3];h=i%3+1
    f,d=signal.welch(pre,500,nperseg=250,noverlap=125,axis=-1)
    corr=data['corr'][i]
    x=inputrows[i*12:i*12+12]
    ch=lambda k:np.array([float(z[k]) for z in x])
    qc.append(dict(state=state,hit=h,bg_sd_median=np.median(ch('background_ms2')),ratio=np.median(ch('response_bg_dB')),stable=int((abs(ch('sd_ratio_dB'))<=3).sum()),lag1_med=np.median(ch('lag1')),low_high_med_db=np.median(ch('low_high_psd_db')),med_flatness=np.median(ch('psd_flatness')),med_abs_corr=np.median(abs(corr[np.triu_indices(12,1)])),max_abs_corr=max(abs(corr[np.triu_indices(12,1)]))))
    axs[0,i//3].semilogy(f[1:],np.median(d,axis=0)[1:],label=f'Hit {h}',lw=1)
    if h==1:
        ax=axs[1,i//3];pic=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
        ax.set_xticks(range(12),range(1,13));ax.set_yticks(range(12),range(1,13))
        ax.set_title(state+'   /   pre-impact correlation, hit 1')
        fig.colorbar(pic,ax=ax)
        ax=axs[0,i//3];ax.set(xlabel='Frequency (Hz)',ylabel='PSD, (m/s²)²/Hz',title=state+'   /   12-channel median background')
        ax.grid(alpha=.2)
for ax in axs[0]:ax.legend()
fig.savefig(dest/'background.png',dpi=150);plt.close(fig)
write('background',qc)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,hi in zip(axs,[80,30]):
    for m,color in zip(methods,['#243b53','#078575','#ca5d2a','#7664ac']):
        ax.plot(range(6),[r['frf']*100 for r in folds if r['arm']==m and r['upper_hz']==hi],marker='o',label=m,color=color,lw=1.6)
    ax.set_xticks(range(6),[f'{s}-{h}' for s in ['D3','D1'] for h in range(1,4)])
    ax.set(ylabel='Relative complex FRF difference (%)',title=f'2–{hi} Hz   /   held-out raw H1')
    ax.axvline(2.5,ls=':',c='gray');ax.legend(ncol=2);ax.grid(alpha=.2)
fig.savefig(dest/'comparison.png',dpi=155);plt.close(fig)
assert len(rows)==96 and len(folds)==48 and len(qc)==6
print('Audit completed')
