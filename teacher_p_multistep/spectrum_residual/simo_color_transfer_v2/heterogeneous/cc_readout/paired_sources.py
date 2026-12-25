"""Frozen shot panels and provenance for the CC x LSFD experiment. Run on GitHub only."""
import os, json, sys, time, hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from numpy.linalg import norm
from collections import Counter
import sealed as old
from sealed import p,ippt,actual,tx,fr,sha,digest,save,get,csvfile,load,teacher,heads
from fixture import power

BASE=Path(__file__).resolve().parent
PRE=old.result
OUT=BASE/'artifacts'
TEMP=Path(os.environ['RUNNER_TEMP'])
LOCK='e54afc0bf7888161342f29191f5d118be7d7563a'
ORIGIN='9451f646e174355c93805f98709f4650d011eb0b'
PARTS=['T','F','SL','SR']
SP=['Mx','X','R']
BANKS=['MC','MI','MU','CC','M','Wjoint']
SIZES={'T':6,'F':16,'SL':24,'SR':24}
GROUP_NFE={'T':15552,'F':41472,'SL':55296,'SR':55296}
SEEDS={'T':293031,'F':293131,'S':293231}
SCHEDULE=[('O',5),('O',0),('V',5),('V',0)]
def versions(files):
    return {k:sha(BASE/k) for k in ['PROTOCOL.md','paired_sources.py']+files}
def histories():
    frozen=get(PRE/'hcexact/OK.json')
    assert frozen['source']['hcseal']=='609f6beaa3bd21a718a8deac1b759894d7feb6da5696b81b000e130f8a0180aa'
    for k,h in frozen['source'].items():
        assert sha(PRE/k/'OK.json')==h
        old.verify(PRE/k)
    assert old.audit()==get(PRE/'hcinputs/sources.json')
    assert get(PRE/'hcseal/verified.json')['branch']=='B'
    return frozen['source']
def cases(part):
    a=[]
    if part=='F':
        for j,state,pos,path,h,x,fd in fr.read_source():
            a.append(('F',j,state+f'_p{pos}',x[None],fd[None],None))
        assert sorted(t[1] for t in a)==list(range(16))
    else:
        for i in (range(6) if part=='T' else range(3) if part=='SL' else range(3,6)):
            site,F,fd,obs=ippt(i)
            if part=='T':
                a.append(('T',i,site,obs,fd,None))
                continue
            native=load(old.hist/f'A{i:02d}','physics')
            for cell in range(8):
                uid=i*8+cell;G=p.structure(i,cell)
                x,f,_,ck=p.response(F,G)
                r=native.loc[native.uid==uid].iloc[0]
                for k in ('clean','force','eigen','shape'):assert r[k]==ck[k],(k,uid)
                assert np.array_equal(fd,f)
                a.append(('S',uid,site,x,f,actual(G)))
    assert len(a)==SIZES[part]
    return a
def grid(pn):
    return np.arange(8,321) if pn=='F' else p.bins
def bundle(pn,uid,name,x,batch,db,w):
    prev='T' if pn=='S' else 'J'
    tag=old.status(pn,uid,name,batch,db,w)
    b=grid(pn);z=[]
    for (y,k),meta in old.tickets(pn,uid,name,x,prev,db,w):
        a=meta['drive'];h=meta['hit'];u=x[a,h]
        r=dict(tag,drive=a,hit=h,seed=meta['seed'],index=meta['index'],sd=meta['sd'],
               CSD=meta['CSD'],base=meta['base'],observation=meta['observation'],noise=meta['noise'])
        if batch=='V':
            s=SEEDS[pn];g=meta['index']
            if pn=='F':(y,k2),info=fr.expose(u,b,g,h,db,w,s)
            else:(y,k2),_,info=p.ip.perturb(u,b,g,3*a+h,w,db,s)
            assert np.array_equal(k,k2) and digest(y)!=r['observation']
            assert info['innovation']!=r['noise'] and info['sd']==r['sd']
            r.update(seed=s,observation=digest(y),noise=info['innovation'])
        else:assert batch=='O'
        assert digest(k)==r['CSD'] and digest(u)==r['base']
        r['actual_db']=10*np.log10(power(u,b)/power(y-u,b))
        z.append(((y,k),r))
    return tag,z
def check_inputs(logs):
    z=pd.DataFrame(logs)
    cols=['panel','uid','db','drive','hit']
    assert z.groupby(cols+['batch']).noise.nunique().eq(1).all()
    assert z.groupby(cols+['batch']).size().eq(3).all()
    assert z.groupby(cols+['spectrum']).CSD.nunique().eq(1).all()
    assert z.groupby(cols+['spectrum']).base.nunique().eq(1).all()
    a=z[z.batch.eq('O')];b=z[z.batch.eq('V')]
    assert a.noise.nunique()==b.noise.nunique()==len(b)//3 and len(a)==len(b)
    assert set(a.noise).isdisjoint(b.noise) and set(a.observation).isdisjoint(b.observation)
    assert set(b.noise).isdisjoint(load(PRE/'hcinputs','inputs').noise)
    assert z.observation.nunique()==len(z)
    return dict(new_innovations=b.noise.nunique(),replayed_innovations=a.noise.nunique(),rows=len(z))
def dump(d,stage,meta):
    a=dict(stage=stage,updates=0,origin=ORIGIN,preregistered=LOCK,teacher=teacher,heads=heads,
           files={p.name:sha(p) for p in d.iterdir() if p.is_file() and p.name not in ('console.log','OK.json')},**meta)
    save(d/'OK.json',a)
    return validate(d,stage)
def validate(d,stage):
    s=get(d/'OK.json')
    assert (s['teacher'],s['heads'],s['updates'],s['preregistered'],s['stage'])==(teacher,heads,0,LOCK,stage)
    for k,h in s['files'].items():assert sha(d/k)==h,k
    for k,h in s['code'].items():assert sha(BASE/k)==h,k
    return s
