"""Equal parent weights. Stratified paired resampling, never treating noise replicates as parents."""
import csv,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
src=here/'run01'/'score'
out=here/'run01'/'stats'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,o):(out/(name+'.json')).write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda v:v.tolist()))
def read(n):
    with (src/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def ci(x):
    return np.quantile(x,[.025,.975])
def stats():
    out.mkdir(exist_ok=True)
    assert not (out/'summary.csv').exists()
    m=json.loads((src/'verification.json').read_text())
    for k,v in m['results'].items():assert sha(src/(k+'.csv'))==v
    records=read('by_record')
    modes=read('by_mode')
    arm=['clean','raw','P1','P4','P4C','Fraction','Swap','Spectrum']
    spectra=['DL','D','L','M','W']
    rng=np.random.default_rng([2026122117,90])
    summary=[];pair=[];strata=[];linked=[];flips=[];transfer=[]
    for noise in spectra:
        data=[v for v in records if v['noise'] in noise]
        indices=sorted({(int(v['stratum']),v['id']) for v in data})
        ix={v[1]:i for i,v in enumerate(indices)}
        assert len(ix)==64
        boot=np.concatenate([s*16+rng.integers(0,16,(10000,16)) for s in range(4)],axis=1)
        V={}
        for a in arm:
            r=sorted([v for v in data if v['method']==a],key=lambda v:(ix[v['id']],v['noise'],v['rep']))
            assert len(r)==64*len(noise)*2
            def A(k):return np.array([float(v[k]) for v in r]).reshape(64,-1)
            def total(k):return int(A(k).sum())
            def avg(k):return A(k).mean()
            def agg(k):return A(k).mean(1)
            assert np.allclose(A('f1'),2*A('hits')/(A('reported')+A('n_eligible')))
            V[a]={k:agg(k) for k in ['mse','frf','frf_abs','frf_local','f1','recall','extras','hits','complete','frf_high_abs','weak_hit','near_pairs_both']}
            d=V[a]
            summary.append(dict(noise=noise,method=a,n=len(r),
                **{k:v.mean() for k,v in d.items() if k not in ['hits','extras','weak_hit','near_pairs_both']},
                **{k:total(k) for k in ['n_eligible','hits','extras','weak_eligible','weak_hit','strong_eligible','strong_hit',
                    'high_eligible','high_hit','near_pairs','near_pairs_both']},
                snr_min=A('snr').min(),snr_median=np.median(A('snr')),snr_max=A('snr').max(),
                frf_median=np.median(A('frf'))))
            if noise=='DL':
                for st in range(4):
                    ss=slice(st*16,(st+1)*16)
                    strata.append(dict(stratum=st+1,method=a,**{k:v[ss].mean() for k,v in d.items()}))
            if a=='Spectrum':
                for j in range(64):
                    transfer.append(dict(noise=noise,id=indices[j][1],stratum=indices[j][0],
                        **{q+'_'+k:V[q][k][j] for q in arm for k in ['mse','frf','f1','recall','extras']}))
        if noise=='W':
            for a in ('Spectrum','Fraction','Swap'):
                for k in V[a]:assert np.array_equal(V[a][k],V['P1'][k])
        for a,b in [('Spectrum',q) for q in ('raw','P1','P4','P4C','Fraction','Swap')]+[('Fraction','P1'),('P4C','P4')]:
            for k in V[a]:
                x,y=V[a][k],V[b][k]
                u=x-y
                lo,hi=ci(u[boot].mean(1))
                percent=dict(change_pct='',lo_pct='',hi_pct='')
                if k in ['mse','frf','frf_local','frf_abs','frf_high_abs']:
                    l,h=ci(100*u[boot].mean(1)/y[boot].mean(1))
                    percent=dict(change_pct=100*u.mean()/y.mean(),lo_pct=l,hi_pct=h)
                pair.append(dict(noise=noise,method=a,base=b,key=k,difference=u.mean(),lo=lo,hi=hi,
                    n_up=int(np.count_nonzero(u>1e-12)),n_down=int(np.count_nonzero(u< -1e-12)),**percent))
            if noise=='DL':
                def match(q):
                    return {(v['id'],v['noise'],v['rep'],v['mode']):v for v in modes if v['noise'] in noise and v['method']==q and int(v['hit'])}
                m1,m2=match(a),match(b)
                common=sorted(set(m1)&set(m2))
                for k in ['freq_abs','damping_pp']:
                    z=np.zeros((64,3))
                    for t in common:z[ix[t[0]]]+=[float(m1[t][k]),float(m2[t][k]),1]
                    A1,B1,n=z[boot].sum(1).T
                    l,h=ci((A1-B1)/n)
                    x,y,n=z.sum(0)
                    linked.append(dict(method=a,base=b,common=len(common),key=k,current=x/n,reference=y/n,
                        diff=(x-y)/n,lo=l,hi=h,gained=len(m1)-len(common),lost=len(m2)-len(common)))
                for t in sorted(set(m1)^set(m2)):
                    flips.append(dict(method=a,base=b,id=t[0],noise=t[1],rep=t[2],mode=t[3],hit=int(t in m1),
                                      fd=(m1[t] if t in m1 else m2[t])['fd']))
    table('summary',summary);table('strata',strata);table('by_parent',transfer);table('paired',pair)
    table('common',linked);table('changes',flips)
    primary=[r for r in pair if r['noise']=='DL' and r['method']=='Spectrum' and r['base']=='P1']
    met={r['key']:r for r in primary}
    passes=met['f1']['lo']>0 and met['mse']['difference']<=0 and met['frf']['difference']<=0
    dump('gate',dict(test='Spectrum minus P1 on DL',passed=bool(passes),paired=primary,
             replicates=10000,seed=[2026122117,90],source=sha(here/'stats.py'),scores=sha(src/'verification.json')))
    return summary,pair,strata

def plot(s,p,t):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    names=['P1','P4','P4C','Fraction','Swap','Spectrum']
    colors=['#707780','#375E85','#419AA3','#CC9144','#B16D68','#006D5B']
    vals={(r['noise'],r['method']):r for r in s}
    def one(ax,k,scale,title):
        y=np.arange(len(names))
        z=[scale*vals['DL',a][k] for a in names]
        ax.barh(y,z,color=colors,height=.6)
        for j,v in enumerate(z):ax.text(v+max(z)*.024,j,f'{v:.2f}',va='center',fontsize=9)
        ax.set(xlim=(0,max(z)*1.25),yticks=y,yticklabels=names,title=title)
        ax.invert_yaxis()
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    one(axs[0],'mse',1e3,'Waveform MSE  x 1000')
    one(axs[1],'frf',100,'Complex FRF error (%)')
    one(axs[2],'f1',100,'Modal F1 (%)')
    fig.suptitle('Two sensor spectra | 64 paired structures | 2 replicas',fontweight='bold')
    fig.savefig(out/'performance.png')
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,k,title in zip(axs,['mse','frf','f1'],['Waveform MSE (%)','FRF error (%)','Modal F1 (pp)']):
        for j,q in enumerate(names[:-1]):
            r=next(r for r in p if r['method']=='Spectrum' and r['noise']=='DL' and r['base']==q and r['key']==k)
            a,b,c=(100*np.array([r['difference'],r['lo'],r['hi']]) if k=='f1' else [r['change_pct'],r['lo_pct'],r['hi_pct']])
            ax.plot([b,c],[j,j],color=colors[j],lw=2)
            ax.scatter([a],[j],s=30,color=colors[j])
        ax.axvline(0,c='k',ls=':',lw=1)
        ax.set(yticks=range(5),yticklabels=names[:-1],title=title,ylim=(4.5,-.5))
        ax.grid(axis='x',alpha=.18)
    fig.suptitle('Spectrum minus comparator | paired 95% intervals',fontweight='bold')
    fig.savefig(out/'paired.png')
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for j,n in enumerate(names):
        ax.plot(range(4),[100*r['f1'] for r in t if r['method']==n],marker='o',label=n,c=colors[j],lw=2 if j==5 else 1)
    ax.legend(ncol=3,loc='lower left')
    ax.set(xticks=range(4),xticklabels=['1-2','3-6 separated','3-6 close','7-10'],ylabel='Modal F1 (%)',ylim=(0,101),
           title='Modal identification by number and spacing of modes (16 structures each)')
    ax.grid(axis='y',alpha=.25)
    fig.savefig(out/'strata.png')
if __name__=='__main__':plot(*stats())
