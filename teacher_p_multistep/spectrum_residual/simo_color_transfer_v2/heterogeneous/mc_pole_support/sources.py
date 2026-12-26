"""Regenerate the new parents and check input identities before any experiment."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import mfdata as m
import qe_core as q
from mg_io import read, dump, sha
from cross_validation import controls

HERE = Path(__file__).resolve().parent
MG = HERE.parent / 'mc_guard'
GROUPS = range(80700,80712)

def parent(g,c):
    assert g in GROUPS and 0 <= c < 8
    G = m.p.structure(g,c)
    x,F,_,ck = m.p.response(m.force(g),G)
    ck.update(group=g,cell=c,uid=g*8+c)
    return 'Q',g*8+c,str(g),x,F,m.actual(G),ck

def baseline():
    doc=read(MG/'MANIFEST.json')
    assert doc['scores']==1145568 and doc['teacher_updates']==0
    for k,h in doc['sha256'].items():
        assert sha(MG/k)==h,k
    q.verify()
    return sha(MG/'MANIFEST.json')

def audit():
    hist=baseline()
    cache=read(m.ROOT/'mftrain/cache.json')
    assert len(cache)==256 and {i['group'] for i in cache}==set(range(80400,80432))
    keys=['force','clean','eigen','shape','noise','observation','base']
    old={k:set() for k in keys}
    for r in cache:
        for k in keys[:4]: old[k].add(r[k])
        for s in r['inputs']:
            for k in keys[4:]: old[k].add(s[k])
    for folder in ['SL','SR','DEV','T','F']+['Q'+str(i) for i in range(6)]:
        for name in ['systems','inputs']:
            files=list((m.ROOT/folder).glob(name+'*.csv.gz'))
            assert files,folder
            for f in files:
                df=pd.read_csv(f)
                for k in set(keys)&set(df.columns): old[k].update(df[k].dropna())
    print('Prior identities', {k:len(v) for k,v in old.items()})
    new={k:set() for k in keys}
    rows=[]
    for g in GROUPS:
        for c in range(8):
            _,uid,_,x,F,_,ck=parent(g,c)
            for k in keys[:4]: new[k].add(ck[k])
            shots=[]
            for b in 'OV':
                _,logs=m.expose(x,uid,b,5,'Mx')
                for s in logs:
                    for k in keys[4:]: new[k].add(s[k])
                    s['quiet_key']=q.quiet_key('Q',uid,s['drive'],s['hit'],b)
                shots+=logs
            rows.append(dict(ck,shots=shots))
    for k in keys:
        assert not old[k]&new[k],k
    counts={k:len(v) for k,v in new.items()}
    assert [counts[k] for k in keys]==[12,96,96,96,1536,1536,768],counts
    net,heads=q.models()
    q.modelcheck(net,heads)
    from mg_extension import new_heads
    weights=new_heads(heads,True,False)
    from mg_local import apply
    from mg_extension import soften
    jobs,_=m.expose(x,uid,'V',5,'W')
    sig,nfe,_=apply(net,weights,jobs,np.ones(8,bool),full=False,extra=soften)
    assert np.array_equal(sig['MC'],sig['A0']) and nfe==192
    report=dict(commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],
        history=hist,protocol=sha(HERE/'PROTOCOL.md'),teacher=m.ps.teacher,
        heads={k:q.tr.weight_hash(v) for k,v in weights.items()},
        seeds=[294001,277101,294002,294003,295001,294101,294102,297021],
        updates=0,nfe=nfe,controls=controls(),prior={k:len(v) for k,v in old.items()},
        unique=counts,parents=rows)
    print('Passed',counts,report['controls'])
    dump(HERE/'sources.json',report)

if __name__=='__main__': audit()
