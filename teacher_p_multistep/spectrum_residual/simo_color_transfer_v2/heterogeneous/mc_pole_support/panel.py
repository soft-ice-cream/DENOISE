"""Paired frozen inference, then two-hit estimation and held-out diagnostics."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os, sys, time
import numpy as np
from sources import HERE, MG, read, sha, dump, parent, q
from mg_extension import new_heads,soften
from mg_local import apply,combination
from mg_csd import build_cal
from mg_io import write,csv,files
from qe_data import preparation,shots
from diagnose import fold
from cross_validation import err

OUT=HERE/'artifacts'
ps=q.ps

def conditions(w):
    if w=='W':return [(5,'K','Added'),(5,'L4','Added')]
    return [(5,'L4','Added'),(20,'L16','Added'),(30,'L16','Added'),
            (30,'L16','Probe'),(30,'L4','Added'),(30,'Hot','Added')]

def infer(net,weights,jobs,active,chunk):
    out=defaultdict(list)
    nfe=0
    for k in range(0,len(jobs),chunk):
        sel=slice(k,k+chunk)
        signals,n,_=apply(net,weights,jobs[sel],active[sel],full=False,extra=soften)
        for i in '01':
            signals['Dead'+i]=combination(signals['raw'],signals['A'+i],signals['MC'],active[sel])
        assert len(signals)==13
        for name,s in signals.items():out[name].append(s)
        nfe+=n
    return {k:np.concatenate(v) for k,v in out.items()},nfe

def replay(part,uid,book):
    # All field inputs and overlapping aggregate counts against published scores.
    idx=['kind','db','spectrum','batch','cal']
    changes=[]
    for stage,which in [('U',False),('S',True)]:
        d=MG/'artifacts'/(stage+part)
        for table in ['calls','scores']:
            keys=idx+(['method','gate','holdout'] if table=='scores' else [])
            z=q.pd.DataFrame(book[table])
            stress=(z.db==30)&z.cal.isin(['L4','Hot'])
            z=z.loc[stress==which]
            if table=='scores':z=z[~z.method.str.contains('@')]
            old=csv(d/(table+'_'+str(uid)+'.csv.gz')).set_index(keys)
            new=z.set_index(keys)
            u=new.index.intersection(old.index)
            if table=='calls':
                assert len(u)==len(new)
                for k in ['Y','K_used']:assert (old.loc[u,k]==new.loc[u,k]).all(),k
            else:
                assert len(u)>0
                diff=(old.loc[u,['P','J','paired']]-new.loc[u,['P','J','paired']]).abs()
                changes.append(dict(stage=stage,n=len(u),changed=int((diff.max(axis=1)>0).sum()),
                    forecast_max=float((old.loc[u,'forecast']-new.loc[u,'forecast']).abs().max())))
    return changes

def run_one(item,net,weights,dest,part,smoke):
    start=time.time()
    pn,uid,site,x,force,modal,ck=item
    sim=pn=='Q'
    bins=ps.grid(pn)
    freq=bins*(.25 if pn=='F' else 4.)
    tol=.5 if pn=='F' else 8.
    base=x[:,:2] if sim else x
    raw=base.reshape(-1,x.shape[-2],2048)
    X=ps.tx(x,bins)
    F=ps.tx(force,bins)
    book=defaultdict(list)
    store={}
    nfe=case=0
    for w in q.TAGS:
        for batch in 'OV':
            if smoke and (w not in ['W','R'] or batch!='O'):continue
            jobs,log=shots(pn,uid,site,x,batch,5,w)
            cals,calrows=build_cal(pn,uid,batch,jobs,log,True)
            book['calibration'].extend(dict(v,spectrum=w,batch=batch) for v in calrows if v['cal'] in ('L4','L16','K','Hot'))
            e=np.stack([y for y,k in jobs])-raw
            for db,cal,kind in conditions(w):
                E,active=cals[cal]
                a=10**((5-db)/20)
                delta=e*a
                obs=np.stack([y for y,k in jobs]) if db==5 else raw+delta if kind=='Added' else raw
                pairs=[(u,K*a*a) for u,K in zip(obs,E,strict=True)]
                sig,n=infer(net,weights,pairs,active,2 if pn=='F' else 8)
                nfe+=n
                tag=dict(case=case,kind=kind,db=db,spectrum=w,batch=batch,cal=cal)
                case+=1
                book['calls'].append(dict(tag,Y=ps.digest(obs),K_used=ps.digest(np.stack([k for y,k in pairs])),
                    active=int(active.sum()),**{m:ps.digest(v) for m,v in sig.items()}))
                Z=ps.tx(delta.reshape(base.shape),bins)
                spectra={m:ps.tx(v.reshape(base.shape),bins) for m,v in sig.items()}
                for i,j,h in (ps.p.folds[:1] if sim else ps.p.folds):
                    ids=[i,j]
                    hz={m:ps.p.weighted(v,F,ids) for m,v in spectra.items()}
                    target=ps.p.weighted(X,F,ids)
                    held=ps.p.weighted(X,F,[h])
                    metrics={m:dict(err_energy=np.sum(abs(v[:,ids]-X[:,ids])**2),
                        paired_energy=np.sum(abs(Z[:,ids])**2),wave_nmse=err(v[:,ids],X[:,ids])**2)
                        for m,v in spectra.items()}
                    fold(dict(tag,holdout=h),hz,metrics,freq,tol,F[:,h,None,:],X[:,h],
                         target,held,modal[0] if sim else None,book,store)
    assert case==(8 if smoke else 40)
    checked=[] if sim or smoke else replay(part,uid,book)
    path=dest/str(uid)
    path.mkdir()
    for name,rows in book.items():
        if rows:write(path,name,rows)
    np.savez_compressed(path/'complex.npz',**store)
    ledger=dict(panel=pn,uid=uid,site=site,cluster=ck['group'],raw=ps.digest(x),force=ps.digest(force),
                cases=case,nfe=nfe,rows={k:len(v) for k,v in book.items()},replay=checked,seconds=time.time()-start)
    dump(path/'ledger.json',ledger)
    print('Completed',ledger,flush=True)
    return nfe

def worker(args):
    items,part,smoke=args
    src=read(HERE/'sources.json')
    net,heads=q.models()
    q.modelcheck(net,heads)
    weights=new_heads(heads,True,False)
    total=0
    for item in items:
        if isinstance(item,int):
            g=80700+(0 if smoke else int(part[1:]))
            item=parent(g,item)
            ck=src['parents'][item[1]-80700*8]
            for k in ('force','clean','shape','eigen'):assert ck[k]==item[-1][k],k
        total+=run_one(item,net,weights,OUT/part,part,smoke)
    q.modelcheck(net,heads)
    assert src['heads']=={k:q.tr.weight_hash(v) for k,v in weights.items()}
    return total

def run(part):
    path=OUT/part
    path.mkdir(parents=True)
    smoke=part=='smoke'
    src=read(HERE/'sources.json')
    assert src['commit']==os.environ['GITHUB_SHA'] and src['protocol']==sha(HERE/'PROTOCOL.md')
    assert src['history']==sha(MG/'MANIFEST.json')
    items=[4] if smoke else list(range(8)) if part.startswith('Q') else preparation(part)
    if smoke: nfe=worker((items,part,True))
    else:
        n=min(len(items),4)
        with ProcessPoolExecutor(n,mp_context=mp.get_context('spawn')) as pool:
            nfe=sum(pool.map(worker,[(items[i::n],part,False) for i in range(n)]))
    assert nfe==(1536 if smoke else len(items)*40*(192 if part.startswith('Q') else 288))
    dump(path/'OK.json',dict(head=src['commit'],source=sha(HERE/'sources.json'),part=part,
         updates=0,nfe=nfe,files=files(path),run=os.environ['GITHUB_RUN_ID']))
if __name__=='__main__': run(sys.argv[1])
