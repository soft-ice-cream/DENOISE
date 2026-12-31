"""D431 paired reductions. Internal arrays use NaN only for explicitly missing cells."""
import warnings
from vcommon import require, read, work, sha
from d431 import (A4, REST, IA, IS, IT, IH, FID, FIT, FIT_ARMS, INPUTS, PAIR,
                  ARMS, R4, LAYOUTS, fingerprint, verified)
import numpy as np
from geometry import modes
import references as rr

BASES=('Raw2','W-EBP','Wsingle','SC-Tune.s0')
METHODS=FIT_ARMS+('B11.mean','B01.mean','SC-Tune.mean','B00.mean','B10.mean')
POP=('all','complete4','both4')
GATES=(3,4)
MASK=np.ones(len(IA),bool)
FIDX={m:8*j+IS for j,m in enumerate(ARMS)}
FIDX['Raw2']=112+IT
for m in FIT_ARMS:
    require(all(FIT[z]==(('Raw',PAIR[t]) if m=='Raw2' else (m,(s,)))
                for s,t,z in zip(IS,IT,FIDX[m],strict=True)), ('index',m))
BASIC=('f1','loh','J','U','rejected','bad','n_pred','n_ref')
FIDELITY=('mac','angle','phase','amp','df_hz','df_bins','df_pct','dz_pp','dz_pct')
COMPS=[(f'B11.s{i}',b) for i in range(2)
       for b in ('Raw2','Raw','W-EBP','Wsingle',f'SC-Tune.s{i}',f'B01.s{i}',
                 'Init-EBP',f'B00.s{i}',f'B10.s{i}')]
SPAN=np.arange(len(IA))
EDGE=np.stack((IA,IS,IT,IH),-1)


def inputs(i,s):
    name=f'T{i:02}_{INPUTS[s]}'
    source=work()/'fits'
    with np.load(source/(name+'.npz'),allow_pickle=False) as bundle:
        d={k:bundle[k] for k in ('f','H','fit','native','power','held')}
    groups=read(source/(name+'.json'))
    require(d['fit'].shape==(2,140,6,len(d['f'])) and d['held'].shape==(8,6,len(d['f']))
            and len(groups)==2 and all(len(g)==140 for g in groups),'fit cache schema')
    require(all(np.isfinite(a).all() for a in d.values()),name)
    d['modes']=[[modes(x) for x in g] for g in groups]
    return d


def windows(i):
    lists=[rr.load(i,j) for j in (0,1)]
    for L in lists:
        require(len(L)==70 and [r['A'] for r in L]==[rr.event_key(a) for a in A4],i)
    refs=[[modes(r['modes']) for r in L] for L in lists]
    complete=[np.array([bool(r['quality']['complete4']) for r in L])[IA] for L in lists]
    masks=[dict(all=MASK,complete4=c,both4=complete[0]&complete[1]) for c in complete]
    return lists,refs,masks


def safe(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)>0)


def mean(x,axis=-1):
    return safe(np.nansum(x,axis=axis),np.isfinite(x).sum(axis=axis))


def maskmed(a):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered')
        return np.nanmedian(a,axis=1)


def number(x):
    if np.ndim(x)==0 and np.isnan(x):
        return None
    require(np.ndim(x)==0 and np.isfinite(x),('bad statistic',x))
    return float(x)


def weighted(x,mask=MASK):
    """Equal valid edges per pool, equal valid rotations within a Test, no zero imputation."""
    mat=np.where(mask,x,np.nan).reshape(280,6)
    cnt=np.isfinite(mat).sum(1)
    vals=safe(np.nansum(mat,axis=1),cnt)
    return number(mean(vals)),int((cnt>0).sum()),int(cnt.sum())


def fold_summary(values,mask=MASK):
    if not values:
        return {}
    keys=list(values)
    data=np.stack([values[k] for k in keys])
    require(data.shape==(len(keys),1680) and not np.isinf(data).any(),'invalid edge matrix')
    data=np.where(mask[None],data,np.nan).reshape(len(keys),280,6)
    n=np.isfinite(data).sum(2)
    avg=mean(safe(np.nansum(data,axis=2),n))
    totals=n.sum(1)
    nfolds=(n>0).sum(1)
    return {k:[number(v),int(t),int(g)] for k,v,t,g in zip(keys,avg,totals,nfolds,strict=True)}


def paired(x,y):
    ok=np.isfinite(x)&np.isfinite(y)
    return np.where(ok,x-y,np.nan)


def by_seed(values):
    """Score averages require both seeds at the individual pairing level."""
    for name in METHODS[len(FIT_ARMS):]:
        a,b=(values[name.replace('mean','s'+str(k))] for k in (0,1))
        values[name]={k:.5*(a[k]+b[k]) for k in a}
    return values


def ids(i,s,g,j,pop='all'):
    return dict(test=i,layout=LAYOUTS[i]['layout'],input=INPUTS[s],gate=g,
                reference=R4[j],population=pop)


def validate_fit_archive():
    from vcommon import RES,require_pass
    rr.check_snapshot()
    doc=require_pass(RES/'fits.json')
    require(len(doc['manifest'])==192 and doc['pLSCF']==26880 and doc['LSFD']==53760,'fits counts')
    for k,h in doc['manifest'].items():
        require(sha(work()/'fits'/(k+'.index.json'))==h,k)
        verified(work()/'fits',k,doc['version'])
    anchor=require_pass(RES/'gate_V1_0.json')
    require(sha(rr.folder()/'manifest.json')==anchor['manifest'],'reference manifest')
    for rec in read(rr.folder()/'manifest.json'):
        require(verified(rr.folder(),rec['key'],anchor['version'])==rec,rec['key'])
    return fingerprint(doc,anchor)
