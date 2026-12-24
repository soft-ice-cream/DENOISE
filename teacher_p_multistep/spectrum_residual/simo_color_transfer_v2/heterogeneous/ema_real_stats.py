"""Aggregate within held-out strike, driver and configuration in that order."""
from crio import rows,tab,verify,write_ok,sha,TEACHER,read
from collections import defaultdict
from pathlib import Path
from itertools import product
import numpy as np
import sys,matplotlib.pyplot as plt
D=Path(__file__).resolve().parent/'artifacts'
out=D/sys.argv[1]
scalar=['joint_f1','f1','joint_recall','extra','frf','same_frf','same_band_nrmse','same_projected_nrmse']
poles=['fn_rel','mac','mpc','mpc_ref','dzpp','dz_signed_pp','dz_signed_rel']
agg=defaultdict(list);fits=defaultdict(list);hashes={}
nfe=0;same=0;diff=[];folds=0
def mean(x):
    z=[float(v) for v in x if v not in (None,'')]
    return float(np.mean(z)) if z else None
def scorekey(p):
    return tuple(p[k] for k in ['case','layout','spectrum','db','method','N'])
def detailkey(p):return (p['drive'],p['holdout'],p['rep'])
for j in range(6):
    a=D/f'F{j:02d}'
    m=verify(a)
    assert m['prior']==sha(D/f'L{j:02d}'/'OK.json') and m['teacher']==TEACHER and m['updates']==0
    assert m['control']['mismatch_min']>.001 and m['case'] not in hashes
    for key,h in m['source'].items():assert sha(D.parents[4]/key)==h,key
    hashes[m['case']]=sha(a/'OK.json')
    nfe+=m['nfe']
    replay=rows(a/'replay.csv')
    assert len(replay)==384
    same+=sum(int(q['bitwise']) for q in replay)
    diff.extend(abs(float(q['delta_frf'])) for q in replay)
    f=rows(a/'folds.csv');folds+=len(f)
    assert len(f)==990
    for p in f:
        assert p['holdout'] not in p['used'] and p['case']==m['case']
        agg[scorekey(p)].append(p)
    for p in rows(a/'links.csv'):
        fits[scorekey(p)].append(p)
assert nfe==13824 and max(diff)<1e-6
level=[]
for k,block in sorted(agg.items()):
    case,layout,sp,db,method,n=k
    assert len(block)==(3 if layout=='multi_ref' else 12)
    row=dict(case=case,layout=layout,spectrum=sp,db=db,method=method,N=n)
    for z in scalar:
        row[z]=mean([v[z] for v in block])
    eligible=defaultdict(list)
    for p in fits[k]:eligible[detailkey(p)].append(p)
    row.update(scored=len(eligible),possible=len(block)*(2 if n=='1' else 1),pairs=len(fits[k]))
    for z in poles:
        row[z]=mean([mean([p[z] for p in b]) for b in eligible.values()])
    level.append(row)
assert len(level)==792
tab(out/'configuration.csv',level)
def summarize(block):
    return {k:mean([q[k] for q in block]) for k in scalar+poles}
tags=['native','W','Mx','X','R','color']
macros=[];changes=[];per=[]
for scope,sp in product(('multi_ref','SIMO'),tags):
    for db in (['native'] if sp=='native' else ['0','5','both']):
        sums=defaultdict(dict)
        for case in hashes:
            sub=[q for q in level if q['case']==case and q['layout']==scope and
                 (q['db']==db or db=='both') and
                 (q['spectrum']==sp or (sp=='color' and q['spectrum'] in ('Mx','X','R')))]
            for name,n in product((['raw'] if sp=='native' else ['raw','MU','M','Wjoint']),['1','2']):
                s=[q for q in sub if q['method']==name and q['N']==n]
                assert len(s)==(3 if sp=='color' else 1)*(2 if db=='both' else 1)
                sums[name+n][case]=summarize(s)
        label=dict(layout=scope,spectrum=sp,db=db)
        for name,block in sums.items():
            macros.append(dict(label,arm=name,**summarize(block.values())))
        pairs=[('raw2','raw1')]
        if sp!='native':
            pairs.extend([(m+n,v+n) for m,v in [('M','raw'),('M','Wjoint'),('M','MU'),('MU','raw'),('Wjoint','raw')] for n in ('1','2')])
            pairs.extend([('M1','raw2'),('M2','M1'),('Wjoint1','raw2'),('M1','Wjoint2')])
        for a,b in pairs:
            deltas=[]
            for c in hashes:
                x,y=sums[a][c],sums[b][c]
                d={k:(x[k]-y[k] if x[k]!=None and y[k]!=None else None) for k in scalar+poles}
                deltas.append(d)
                if sp=='color':per.append(dict(label,first=a,second=b,case=c,**d))
            u=np.array([q['joint_f1'] for q in deltas])
            changes.append(dict(label,first=a,second=b,**summarize(deltas),better=int(sum(u>1e-12)),
                                ties=int(sum(abs(u)<=1e-12)),minimum=u.min(),maximum=u.max()))
tab(out/'means.csv',macros);tab(out/'contrasts.csv',changes);tab(out/'color_config_deltas.csv',per)
fig,axes=plt.subplots(1,2,figsize=(10.2,4.7),layout='constrained')
for ax,layout in zip(axes,('SIMO','multi_ref')):
    m=[r for r in macros if r['layout']==layout and r['db']=='both' and r['spectrum']=='color']
    for arm,col in zip(('raw','MU','M','Wjoint'),('#818299','#4476af','#007662','#d67022')):
        a=[next(q['joint_f1'] for q in m if q['arm']==arm+str(i)) for i in (1,2)]
        ax.plot([1,2],100*np.array(a),'-o',color=col,label=arm,linewidth=2)
    ax.set(xlim=(.9,2.1),xticks=[1,2],xlabel='Impacts per location',title='Each location separately' if layout=='SIMO' else 'Four reference locations jointly')
    ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.18)
    ax.set_ylabel('Joint F1 against held hit (%)')
axes[0].legend(frameon=False,ncol=2)
fig.suptitle('IPPT truss  /  Added color, 0 and 5 dB  /  Six configurations',fontsize=13,fontweight='bold')
fig.savefig(out/'few.png',dpi=147)
write_ok(out,nfe=0,upstream_nfe=nfe,updates=0,source=sha(Path(__file__)),configurations=hashes,
         equal_hashes=same,comparisons=len(diff),max_abs_frf_difference=max(diff),folds=folds)
