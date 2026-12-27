"""Separate runner. Rebuild links from old root identities and verify paired intervals."""
from pathlib import Path
from collections import Counter
from itertools import product
import json
import hashlib
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

D=Path('results')
OLD=Path('../sc_reference_audit/results')
SC=Path('../sc_joint_ema/artifacts')
MODEL=['Ws','ST0','ST1']
SPEC=['Mx','X','R']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,path=D):
    p=path/(name+'.csv')
    return pd.read_csv(p if p.exists() else path/(name+'.csv.gz'),low_memory=False)
def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=True)

def archived():
    # The previous ledger contains every free endpoint, even with a paired predecessor.
    folds=table('folds',OLD)
    flows=table('flows',OLD)
    q=folds[(folds.contrast=='ST-Ws')&(folds.kind=='Probe')]
    assert len(q)==1152 and q.fid.is_unique
    g={k:t for k,t in flows[flows.fid.isin(q.fid)].groupby('fid')}
    E,overlap={},{}
    for row in q.itertuples():
        a=g.get(row.fid,flows.iloc[0:0])
        st='ST'+str(row.seed)
        key=(row.uid,row.spectrum,row.batch)
        b=set(a.loc[a.bExtra==1,'b'].astype(int))
        u=set(a.loc[a.uExtra==1,'u'].astype(int))
        assert len(b)==row.Bextra and len(u)==row.Uextra
        assert E.setdefault(key+('Ws',),b)==b
        E[key+(st,)]=u
        pairs={(int(x.b),int(x.u)) for x in a.itertuples() if x.bExtra and x.uExtra}
        assert len(pairs)==row.common
        overlap[key+(st,)]=pairs
    assert sum(map(len,overlap.values()))==90
    assert len(E)==1728
    return E,overlap

def match(a,b):
    d=np.abs(np.asarray(a)[:,None]-np.asarray(b)[None,:])
    d[d>8.0]=1000000.
    ix,jx=linear_sum_assignment(d)
    return {(int(i),int(j)) for i,j in zip(ix,jx) if d[i,j]<=8.0}

def proof():
    hashes=json.loads((D/'inputs.json').read_text())
    for path,h in hashes.items():assert sha(Path(path))==h,path
    ids=table('identity')
    assert len(ids)==288 and not ids.duplicated(['uid','spectrum']).any()
    assert ids.groupby('uid').truths.nunique().eq(1).all()
    assert ids.groupby('uid').truths.first().value_counts().to_dict()=={6:48,10:48}
    assert len(table('exceptions'))==288-ids.valid.sum()
    calls=table('calls')
    assert len(calls)==576
    E,overlap=archived()
    assert sum(len(v) for k,v in E.items() if k[-1]=='Ws')==584
    assert sum(len(v) for k,v in E.items() if k[-1]!='Ws')==1194
    assert (calls.ST0Free+calls.ST1Free).sum()==1196
    data=table('counts')
    pairs=table('pairs')
    roots=table('roots')
    links=table('links')
    repeated=table('repeat')
    assert len(pairs)==2016 and len(data)==2304
    assert len(roots)==1168+1194
    lk=['uid','spectrum','left','right']
    edges={key:set(zip(g.i,g.j)) for key,g in links.groupby(lk)}
    assert sum(map(len,edges.values()))==len(links)
    pk=['uid','spectrum','batch','model','compare']
    seen={k:dict(zip(t.j,t.cell)) for k,t in roots.groupby(pk)}
    assert sum(map(len,seen.values()))==len(roots)
    check=data.set_index(pk)
    assert check.index.is_unique
    expected=set()
    common=Counter()
    matched=0
    for uid,group in ids.groupby('uid'):
        base=SC/f'Q{uid//8-80700:02d}'/str(uid)
        original=table('calls',base).set_index('case')
        with np.load(base/'vectors.npz') as bank:
            for row in group.itertuples():
                w=row.spectrum
                a,b=original.loc[row.caseO],original.loc[row.caseV]
                assert (a.batch,b.batch,a.spectrum,b.spectrum)==('O','V',w,w)
                if row.valid:
                    assert a.Y==b.Y==a.raw==b.raw
                    assert (a.S==b.S)==(row.calibration=='equal')
                f={}
                for batch,m in product('OV',MODEL):
                    case=getattr(row,'case'+batch)
                    f[m+batch]=bank[f'{case}_{row.holdout}_{m}_p'][:,0]
                pairs0={}
                for x,y in ([(m+'O',m+'V') for m in MODEL]+
                            [('Ws'+t,m+t) for m,t in product(MODEL[1:],'OV')]):
                    links0=match(f[x],f[y])
                    assert edges.get((uid,w,x,y),set())==links0
                    matched+=len(links0)
                    new={(i,j) for i,j in links0 if i in E[uid,w,x[-1],x[:-1]] and j in E[uid,w,y[-1],y[:-1]]}
                    pairs0[x,y]=dict(new)
                    pairs0[y,x]={j:i for i,j in new}
                    if x[-1]==y[-1]:
                        assert new==overlap[uid,w,x[-1],y[:-1]]
                        common[w]+=len(new)
                for st in MODEL[1:]:
                    for i,j in pairs0[st+'O',st+'V'].items():
                        only=int(i not in pairs0[st+'O','WsO'] and j not in pairs0[st+'V','WsV'])
                        expected.add((uid,w,st,i,j,only))
                    for t,u in [('O','V'),('V','O')]:
                        for m,alt in [(st,'Ws'),('Ws',st)]:
                            key=uid,w,t,m,alt
                            z=check.loc[key]
                            target={i:'n'+str(int(i in pairs0[m+t,m+u]))+str(int(i in pairs0[m+t,alt+t]))
                                    for i in E[uid,w,t,m]}
                            assert seen.get(key,{})==target
                            assert z.D==len(target) and z.valid==row.valid
                            assert z.toBatch==len(E[uid,w,u,m]) and z.toMethod==len(E[uid,w,t,alt])
                            counts=Counter(target.values())
                            for k in ['n11','n10','n01','n00']:assert z[k]==counts[k]
    assert common=={'Mx':15,'X':40,'R':35}
    assert matched==len(links)
    assert len(expected)==len(repeated)
    assert expected==set(repeated[['uid','spectrum','model','jO','jV','exclusive']].itertuples(index=False,name=None))
    valid=repeated[repeated.valid==1]
    assert valid.groupby('model').exclusive.sum().to_dict()==read_branch()['exclusive']
    assert ids[ids.valid==1].calibration.value_counts().to_dict()==read_branch()['calibration']
    assert pairs.changedExtra.sum()==0 or read_branch()['branch']!='locate' or read_branch()['reverse_above']
    return dict(inputs=len(hashes),groups=len(ids),qualified=int(ids.valid.sum()),calls=len(calls),OV=864,
           cross=1152,links=matched,source_roots=len(roots),shared=dict(common),repeated=len(expected),
           exclusive=read_branch()['exclusive'],changed_full=int(pairs.changed.sum()),
           changed_extra=int(pairs.changedExtra.sum()),calibration=read_branch()['calibration'])

def read_branch():
    return json.loads((D/'decision.json').read_text())

def check_intervals():
    counts=table('counts')
    df=counts[counts.valid==1]
    c=table('intervals')
    draws=np.random.default_rng(298021).multinomial(12,[1/12]*12,4000)
    weights=np.concatenate([np.ones((1,12),dtype=np.int64),draws])
    err=0.
    total=0
    for (scope,model,batch,compare),rows in c.groupby(['scope','model','batch','compare']):
        x=df[(df.model==model)&(df.batch==batch)&(df['compare']==compare)]
        assert len(x)==len(df)//8,(scope,model,batch,compare)
        if scope=='available':x=x[(x.toBatch>0)&(x.toMethod>0)]
        if scope=='equalS':x=x[x.calibration=='equal']
        if scope=='changedS':x=x[x.calibration=='changed']
        v=[]
        for w in SPEC:
            t=x[x.spectrum==w]
            a=t.groupby('cluster')[['n10','n01','n11','n00','revR','revC']].sum().reindex(range(80700,80712),fill_value=0)
            n10,n01,n11,n00,revR,revC=(weights@a.to_numpy()).T
            denom=n10+n01+n11+n00
            with np.errstate(invalid='ignore'):
                R=100*(n11+n10)/denom
                C=100*(n11+n01)/denom
                v.append(np.array([R,C,R-C,100*revR/denom-100*revC/denom,100*revR/denom]))
        assert len(rows)==4
        for spec,arr in zip(SPEC+['equal'],v+[np.mean(v,axis=0)]):
            y=rows[rows.spectrum==spec].iloc[0]
            for name,a in zip(['R','C','delta','reverse','reverseR'],arr):
                keep=a[1:][np.isfinite(a[1:])]
                lo,hi=np.percentile(keep,[2.5,97.5]) if len(keep) else (np.nan,np.nan)
                close([a[0],lo,hi,len(keep)],[y[name],y[name+'_lo'],y[name+'_hi'],y[name+'_n']])
                if len(keep):
                    err=max(err,abs(hi-y[name+'_hi']),abs(lo-y[name+'_lo']))
                total+=1
    assert total==640
    z=c[(c.scope=='main')&(c.spectrum=='equal')&(c.model!='Ws')]
    assert len(z)==4
    rep=table('repeat')
    if read_branch()['branch']=='locate':
        assert (z.delta_lo>5).all() and (z.delta_n>=3800).all() and (z.coverage==12).all()
        assert set(rep[(rep.valid==1)&(rep.exclusive==1)].model)=={'ST0','ST1'}
        assert not read_branch()['control_sign_reversal']
    elif read_branch()['branch']=='low':
        assert (z.R_hi<=15).all() and (z.delta_lo>=-5).all() and (z.delta_hi<=5).all()
    return dict(interval_slots=total,max_quantile_error_pp=float(err),branch=read_branch()['branch'])

if __name__=='__main__':
    assert __debug__
    result=proof()
    result.update(check_intervals())
    print('::notice::Independent proof '+str(result),flush=True)
    files={str(p):sha(p) for p in sorted(D.iterdir())}
    code={str(p):sha(p) for p in [Path('PLAN.md'),*sorted(Path().glob('*.py')),
        Path('../../../../../.github/workflows/audit-spectrum-simoc2-ov.yml')]}
    seal=Path('SEAL.json')
    if sys.argv[1]=='release':
        assert not seal.exists()
        data=dict(run=os.environ['GITHUB_RUN_ID'],attempt=os.environ['GITHUB_RUN_ATTEMPT'],
            commit=os.environ['GITHUB_SHA'],teacher=0,forward=0,training=0,new_H1=0,plscf=0,lsfd=0,
            files=files,code=code,checks=result)
        seal.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    else:
        data=json.loads(seal.read_text())
        assert files==data['files'] and code==data['code'] and result==data['checks']
