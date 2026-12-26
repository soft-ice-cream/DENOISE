"""Shared, read-only mechanical evaluation. Only the scoring and audit functions see the reference."""
import os,sys,time,hashlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import multiprocessing as mp
import qe_core as q
from qe_data import shots,preparation
from mg_csd import native,build_cal
from mg_local import apply
from mg_phys import measure
from mg_score import score,setup
from mg_control import RULES
from mg_io import *
KEY=['kind','db','spectrum','batch','cal']
M0=['raw','MC','Wjoint','A0','A1']
def conditions(w):
    if w=='W':return [(5,'K','Added'),(5,'L4','Added'),(0,'L4','Added'),(30,'L16','Added')]
    return ([(db,k,'Added') for db in (5,0) for k in ('K','L4')]
            +[(db,k,'Added') for db in (10,20,30) for k in ('K','L16')]
            +[(30,k,'Probe') for k in ('K','L16')]+[(20,'L16','Probe')])

def compare(dest,part,uid,book,columns=M0,base=OLD):
    calls=csv(base/part/('calls_'+str(uid)+'.csv.gz')).set_index(KEY)
    new=pd.DataFrame(book['calls']).set_index(KEY)
    assert calls.index.is_unique and new.index.is_unique
    ref=calls.loc[new.index]
    checks={}
    for k in ['Y','K_used',*[m for m in columns if m!='raw']]:
        checks[k]=int((new[k]!=ref[k]).sum())
    assert checks['Y']==checks['K_used']==0,checks
    keys=KEY+['method','gate','holdout']
    t=csv(base/part/('scores_'+str(uid)+'.csv.gz')).set_index(keys)
    z=pd.DataFrame(book['scores'])
    z=z[z.method.isin(columns)].set_index(keys)
    assert z.index.is_unique and t.index.is_unique
    u=t.index.intersection(z.index)
    assert len(u)>0
    vals=['R','P','paired','J','f1','frf','forecast','modal_frf','wave_nmse']
    err=(z.loc[u,vals]-t.loc[u,vals]).abs()
    assert np.isfinite(err).all().all()
    assert err.R.max()==0
    # Preserve all numerical discrepancies. Do not select architecture or runner on performance.
    dev=err[err.max(axis=1)>1e-7].reset_index()
    if len(dev):write(dest,'numerical_'+str(uid),dev)
    return dict(hashes=checks,matched=len(u),above=int(len(dev)),maxima=err.max().to_dict(),
                count_changed=int((err[['P','paired','J']].max(axis=1)>0).sum()))

def process(data,net,heads,dest,parts,extra=None,paired=None,smoke=False):
    t=time.time();pn,uid,site,x,force,modal,ck=data
    part,stage=parts
    stress=stage=='stress'
    small=stage!='guard'
    initial=read(OLD/part/'ledger.json')
    old=next(v for v in initial if v['uid']==uid)
    assert (old['raw'],old['force'])==(q.ps.digest(x),q.ps.digest(force))
    prep=setup(pn,x,force,modal)
    book=defaultdict(list)
    root=dict(panel=pn,uid=uid,cluster=ck['group'],site=site)
    base=x[:,:2] if pn=='Q' else x
    raw=base.reshape(-1,x.shape[-2],2048)
    bins=q.ps.grid(pn)
    nfe=0
    def evaluate(tag,jobs,active,delta):
        nonlocal nfe
        sub=2 if pn=='F' else 8
        chunks=[];stats=[]
        for j in range(0,len(jobs),sub):
            p,n,info=apply(net,heads,jobs[j:j+sub],active[j:j+sub],full=not small,soft_L=4 if (not small and tag['cal']=='L4') else 0,extra=extra)
            chunks.append(p);nfe+=n;stats.extend(info)
        sig={m:np.concatenate([r[m] for r in chunks]) for m in chunks[0]}
        if tag['spectrum']=='W' and tag['cal']=='K':
            assert all(np.array_equal(sig['MC'],sig[m]) for m in ('A0','A1'))
        if not small:
            measure(tag,book,sig,raw,delta,bins,('Guard','Local','Cap','Bound','Dead'))
        elif extra is not None:
            measure(tag,book,sig,raw,delta,bins,('Guard','Tune'))
        for i,u in enumerate(stats):book['drive'].append(dict(tag,impact=i,**u))
        sig={m:b.reshape(base.shape) for m,b in sig.items()}
        book['calls'].append(dict(tag,Y=q.ps.digest(sig['raw']),K_used=q.ps.digest(np.stack([k for y,k in jobs])),
             **{m:q.ps.digest(v) for m,v in sig.items() if m!='raw'}))
        score(tag,book,sig,x,prep,delta)
    if pn=='F' and not stress:
        pairs,info,dec=native(uid,x)
        book['native'].append(dict(info,**dec))
        evaluate(dict(root,kind='Native',db=-1,batch='Z',spectrum='Real',cal='Pre'),pairs,np.full(len(pairs),dec['active']),np.zeros_like(raw))
    for w in (['W','R'] if smoke else q.TAGS):
        for b in ('O' if smoke else 'OV'):
            J,log=shots(pn,uid,site,x,b,5,w)
            cals,details=build_cal(pn,uid,b,J,log,stress)
            mark=dict(root,batch=b,spectrum=w)
            book['calibration'].extend(dict(mark,**t) for t in details)
            assert [(v['drive'],v['hit']) for v in log]==[(a,h) for a in range(len(base)) for h in range(base.shape[1])]
            e=np.stack([y for y,K in J])-raw
            J0,_=shots(pn,uid,site,x,b,0,w)
            plan=paired(w) if stress else conditions(w)
            if smoke:plan=[(5,'L4','Added'),(0,'K','Added'),(30,'L16','Added'),(30,'L16','Probe')]
            for db,cal,kind in plan:
                tag=dict(mark,db=db,kind=kind,cal=cal)
                E,active=cals[cal]
                if db in [0,5]:
                    v=10**((5-db)/10)
                    j=J if db==5 else J0
                    pairs=j if cal=='K' else [(y,K*v) for (y,_),K in zip(j,E,strict=True)]
                    delta=np.stack([y for y,k in pairs])-raw
                else:
                    a=10**((5-db)/20)
                    delta=e*a
                    y=raw+delta if kind=='Added' else raw
                    pairs=[(u,K*a*a) for u,K in zip(y,E,strict=True)]
                evaluate(tag,pairs,active,delta)
    count=len(book['calls'])
    z=pd.DataFrame(book['scores'])
    assert not z.duplicated(KEY+['method','holdout','gate']).any()
    assert np.isfinite(z[['f1','forecast','frf','wave_nmse','modal_frf']]).all().all()
    assert z.groupby(KEY).gate.nunique().eq(2).all()
    assert np.max(abs(z.f1-2*z.J/(z.P+z.R)))<1e-12
    check={}
    if not stress:
        assert count==(8 if smoke else 86)+int(pn=='F'),count
        check=compare(dest,part,uid,book)
    for k,v in book.items():
        if v:write(dest,k+'_'+str(uid),v)
    r=dict(root,raw=old['raw'],force=old['force'],nfe=nfe,inference=count,replication=check,
           rows={k:len(v) for k,v in book.items()},seconds=time.time()-t)
    print('scored',stage,pn,uid,count,len(z),nfe,round(r['seconds'],2),flush=True)
    return r

def worker(args):
    data,dest,part,smoke=args
    net,heads=q.models();q.modelcheck(net,heads)
    r=[process(v,net,heads,dest,(part,'guard'),smoke=smoke) for v in data]
    q.modelcheck(net,heads)
    return r

def run(part):
    dest=OUT/part
    checkprev();q.verify();verify_stage('mgcontrol')
    smoke=part=='mgsmoke'
    if smoke:
        inputs=[([preparation(n)[1 if n=='F0' else 0]],dest,n,True) for n in ['Q00','T0','F0']]
    else:
        verify_stage('mgsmoke')
        assert part in q.PARTS
        data=preparation(part)
        assert len(data)==dict(Q=8,T=3,F=4)[part[0]]
        inputs=[(data[i::4],dest,part,False) for i in range(min(4,len(data)))]
    with ProcessPoolExecutor(len(inputs),mp_context=mp.get_context('spawn')) as pool:
        r=sum(pool.map(worker,inputs),[])
    assert len({(v['panel'],v['uid']) for v in r})==len(r)
    dump(dest/'ledger.json',r)
    seal(dest,RULES+['mg_control.py','mg_panel.py'],controls=sha(OUT/'mgcontrol/OK.json'),
        preliminary=None if smoke else sha(OUT/'mgsmoke/OK.json'),updates=0,nfe=sum(v['nfe'] for v in r),
        n=len(r),teacher=q.ps.teacher,scores=sum(v['rows']['scores'] for v in r))
if __name__=='__main__':run(sys.argv[1])
