"""Verification and paired aggregation. No model imports."""
from crio import verify,read,save,tab,rows,sha,write_ok,TEACHER
from ema_effects import parts
from collections import defaultdict
from itertools import product
from pathlib import Path
from numpy.linalg import norm
import numpy as np, csv, sys,gzip
A=Path(__file__).resolve().parent
D=A/'artifacts';old=A.parent/'artifacts'
out=D/sys.argv[1]
repo=A.parents[4]
def gz(path):
    with gzip.open(path,'rt',newline='') as f:yield from csv.DictReader(f)
def num(x):
    return float(x) if x not in (None,'') else np.nan
def clean(x):return float(x) if np.isfinite(x) else None
def avg(values):
    v=np.asarray([num(x) for x in values]);w=v[np.isfinite(v)]
    return np.mean(w) if len(w) else None
def means(a,cols):return {k:avg([r.get(k) for r in a]) for k in cols}
def checks(letter,n,expected_nfe,rid):
    prior=verify(D/'vectest');assert prior['updates']==0
    src={};ids=set();chks=[];ledger=[];hashes={}
    for i in range(n):
        d=D/f'{letter}{i:02d}'
        z=verify(d)
        assert z['operator']==sha(D/'vectest/OK.json')
        assert z['updates']==0 and z['teacher']==TEACHER and z['bs']=='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
        assert z['nfe']==expected_nfe
        if i==0:
            src=z['source']
            for s,h in src.items():assert sha(repo/s)==h,s
        assert src==z['source']
        hashes[d.name]=sha(d/'OK.json')
        source,run,base=(d/'source.txt').read_text().split()
        assert run==str(rid)
        ids.add(source)
        for path,h in z['files'].items():
            chks.append(dict(tag=d.name,filename=path,sha256=h,bytes=(d/path).stat().st_size))
        ledger.append(dict(part=d.name,source=source,run=run,head=base,nfe=z['nfe'],ok=hashes[d.name]))
    assert len(ids)==1
    tab(out/'manifest.csv',chks);tab(out/'jobs.csv',ledger)
    return dict(precheck=sha(D/'vectest/OK.json'),upstream=sum(x['nfe'] for x in ledger),source=src,jobs=hashes,
                updates=0,teacher=TEACHER,bs=z['bs'],nfe=0,stats=sha(A/'verify_common.py'))

# Counts are the same throughout all exact F1 identities.
def identity(a,b,x,y):
    counts=lambda r:[int(r[k]) for k in ('refs','reported','matched','joint')]
    data=parts(counts(a),counts(b),x,y)
    assert abs(100*(float(a['joint_f1'])-float(b['joint_f1']))-data['total_pp'])<1e-9
    return data
def crossed(bank,kind,met):
    u,m,a,b=bank['MU'],bank['M'],bank[kind[0]],bank[kind[1]]
    v,t,g,d=[float(r[met]) for r in (u,m,a,b)]
    first=((g-v)+(t-d))/2
    second=((d-v)+(t-g))/2
    assert abs(first+second-(t-v))<1.e-9
    return (first,second,t-g-d+v)
def ratio(X):
    return np.divide(X[...,0],X[...,1],out=np.full_like(X[...,0],np.nan),where=X[...,1]>0)
def boot(X,w):
    s=ratio(X.sum(0))
    views=ratio(X)
    v=ratio((w@X.reshape(len(X),-1)).reshape(len(w),-1,2))
    return s,views,v
def ci(v):
    y=v[np.isfinite(v)]
    lo,hi=map(float,np.percentile(y,[2.5,97.5])) if len(y) else (None,None)
    return {'low':lo,'high':hi,'valid':len(y)}
def count(y):
    t=y[np.isfinite(y)]
    return dict(higher=int(sum(t>1.e-10)),lower=int(sum(t< -1.e-10)),paired=len(t))
def ratios(group,v,columns,idx,parents,method):
    return dict(group=group,method=method,n=idx,parents=parents,**{k:clean(a) for k,a in zip(columns,v,strict=True)})
def boot_weights(ids,rng):
    w=np.zeros((4000,len(ids)))
    for l in range(8):
        g=np.flatnonzero(ids%8==l)
        if len(g):w[:,g]=rng.multinomial(len(g),np.full(len(g),1./len(g)),size=len(w))
    assert all(w.sum(1)==len(ids))
    return w
