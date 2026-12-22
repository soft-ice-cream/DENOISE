from pathlib import Path
import csv,json,hashlib
import numpy as np
from ippt_plscf import check,stable,mac,pair
root=Path('outputs/ippt/modal')
control=check()
print(control)
(root/'control.json').write_text(json.dumps(control))
p=root.parent/'predict'
meta=json.loads((p/'manifest.json').read_text())
assert hashlib.sha256((p/'lab.npz').read_bytes()).hexdigest()==meta['hash']
D=np.load(p/'lab.npz')
out=sum(meta['groups'],[])
def fft(name):return np.fft.rfft(D[name].reshape(3,4,21,-1),axis=-1)[:,:,:,40:301]
F=fft('force')
f=np.arange(160,1201,4)
mask=(abs(F)/abs(F).max(axis=-1,keepdims=True)).min(axis=(0,1,2))>=.1
print('valid',sum(mask))
assert mask.sum()>=180
f=f[mask];F=F[:,:,:,mask]
methods=['raw','P1','P4','PC']
Y={m:fft(m)[:,:,:,mask] for m in methods}
H={m:Y[m]/F for m in methods}
tables=[];details=[];shapes={};curves={};matched=[]
def write(name,rows):
    with (root/(name+'.csv')).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def mode_list(name,h):
    polar=stable(h,f)
    for j,d in enumerate(polar):
        key=name+'_'+str(j)
        shapes[key]=d['shape']
        details.append(dict(uid=key,**{k:v for k,v in d.items() if k!='shape'}))
    return polar
def avg(v):return float(np.mean(v)) if len(v) else None
def analyze(kind,inp,sl,shared=None):
    def get(x):return x[inp,sl].transpose(2,1,0)
    key=f'{kind}_{i}_{inp.start}_{sl.start}'
    ref=get(h1)
    R=mode_list(key+'_H1',ref)
    test={m:get(H[m][i]) for m in methods}
    modes={m:mode_list(key+'_'+m,h) for m,h in test.items()}
    if kind=='MIMO21':
        for m,h in dict(test,H1=ref).items():curves[str(i)+'_'+m]=h
    for tol in (4,8):
        for comp,r in [('own',R)]+([('joint',shared)] if shared is not None else []):
            links={m:pair(r,t,tol) for m,t in modes.items()}
            for m,t in modes.items():
                a=links[m];hit=len(a);both=sorted(set(a)&set(links['raw']))
                spatial=ref.shape[1]>1
                def shape(j,k):return mac(r[j]['shape'],modes[k][links[k][j]]['shape'])
                df=[abs(t[v]['f']-r[j]['f']) for j,v in a.items()]
                dz=[100*abs(t[v]['z']-r[j]['z']) for j,v in a.items()]
                h=test[m]
                row=dict(kind=kind,fold=i+1,input=inp.start+1 if inp.stop-inp.start==1 else 'all',output=out[sl.start] if not spatial else kind,
                    reference=comp,Hz=tol,arm=m,nref=len(r),selected=len(t),hit=hit,extra=len(t)-hit,miss=len(r)-hit,
                    F1=2*hit/(len(r)+len(t)) if len(t)+len(r) else None,
                    df=avg(df),dz_pp=avg(dz),MAC=avg([shape(j,m) for j in a]) if spatial else None,
                    consistent=sum(shape(j,m)>=.8 for j in a) if spatial else 0,common=len(both),paired_MAC_change=avg([shape(j,m)-shape(j,'raw') for j in both]) if spatial else None,
                    paired_df_change=avg([abs(t[a[j]]['f']-r[j]['f'])-abs(modes['raw'][links['raw'][j]]['f']-r[j]['f']) for j in both]),
                    paired_dz_pp_change=avg([100*(abs(t[a[j]]['z']-r[j]['z'])-abs(modes['raw'][links['raw'][j]]['z']-r[j]['z'])) for j in both]),
                    err=np.linalg.norm(h-ref)/np.linalg.norm(ref),
                    change=np.linalg.norm(h-test['raw'])/np.linalg.norm(test['raw']))
                tables.append(row)
                if spatial and tol==8:
                    for j,b in enumerate(r):
                        v=a.get(j)
                        matched.append(dict(key=key,method=m,ref=j,fref=b['f'],zref=b['z'],test=v,f=t[v]['f'] if v is not None else None,z=t[v]['z'] if v is not None else None,MAC=shape(j,m) if v is not None else None))
    return R
for i in range(3):
    other=np.arange(3)!=i
    h1=(Y['raw'][other]*F[other].conj()).sum(0)/(abs(F[other])**2).sum(0)
    for start,end in [(0,12),(12,21),(0,21)]:
        sl=slice(start,end)
        analyze('MIMO'+str(end-start),slice(0,4),sl)
        if end==21 and start==0:continue
        for k in range(4):
            rr=analyze('SIMO'+str(end-start),slice(k,k+1),sl)
            for j in range(start,end):analyze('SISO',slice(k,k+1),slice(j,j+1),rr)
    print('fold',i,flush=True)
write('comparisons',tables);write('poles',details);write('matches',matched)
np.savez_compressed(root/'shapes.npz',**shapes)
np.savez_compressed(root/'frf.npz',f=f,**curves)

summary=[]
for kind in ['SISO','SIMO12','SIMO9','SIMO','MIMO12','MIMO9','MIMO21']:
 for comp in (['own','joint'] if kind=='SISO' else ['own']):
  for tol in (4,8):
   for m in methods:
    rows=[r for r in tables if (r['kind']==kind or (kind=='SIMO' and r['kind'].startswith(kind))) and r['arm']==m and r['reference']==comp and r['Hz']==tol]
    total=lambda k:sum(r[k] for r in rows)
    def weighted(k,n):
        pairs=[(r[k],r[n]) for r in rows if r[k]!=None]
        if pairs:return sum(a*b for a,b in pairs)/sum(b for a,b in pairs)
    d=dict(kind=kind,comparison=comp,Hz=tol,arm=m,n=len(rows),ref=total('nref'),est=total('selected'),hit=total('hit'),F1=2*total('hit')/max(1,total('nref')+total('selected')),df=weighted('df','hit'),dz=weighted('dz_pp','hit'),mac=weighted('MAC','hit'),consistent=total('consistent'),common=total('common'),dmac=weighted('paired_MAC_change','common'),ddf=weighted('paired_df_change','common'),ddz=weighted('paired_dz_pp_change','common'),err=avg([r['err'] for r in rows]),change=avg([r['change'] for r in rows]))
    summary.append(d)
    if tol==8:print(kind,comp,m,d['ref'],d['est'],d['hit'],*[round(d[k],5) if d[k]!=None else '-' for k in ['F1','df','dz','mac','dmac','err']])
write('summary',summary)

import matplotlib.pyplot as plt
for arm in methods+['H1']:
    fig,ax=plt.subplots(figsize=(11,4.4),layout='constrained')
    h=curves['0_'+arm]
    y=np.linalg.svd(h,compute_uv=False)
    for j in range(4):ax.semilogy(f,y[:,j],lw=1,label=f'SV {j+1}')
    ax.set(xlim=(160,1200),xlabel='Frequency (Hz)',ylabel='Singular value (m/s²/N)',title=f'IPPT   /   21 responses × 4 hammer DOFs    •    {arm}    /    fold 1')
    ax.grid(alpha=.2);ax.legend(ncol=4)
    fig.savefig(root/('cmif_'+arm+'.png'),dpi=155);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for ax,k,title in zip(axs,['F1','mac','err'],['Pole repeatability F1','Matched shape MAC','Relative FRF discrepancy']):
    cats=['SIMO12','SIMO9','MIMO21']
    for j,m in enumerate(methods):
        y=[next(q[k] for q in summary if q['kind']==kind and q['arm']==m and q['Hz']==8) for kind in cats]
        ax.bar(np.arange(3)+(j-1.5)*.19,y,.18,color=['#364456','#4A90C3','#06836A','#E18D3F'][j],label=m)
    ax.set_xticks(range(3),cats);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    if k!='err':ax.set_ylim(0,1)
axs[-1].legend(ncol=2,fontsize=8)
fig.savefig(root/'overview.png',dpi=150)
