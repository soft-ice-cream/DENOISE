"""Reconstruct only registered input cells and replay identical paired estimators."""
from book import *
from sources import parent
from panel import preparation,shots,build_cal
from experiments import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys

import book as archive
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts'
q=ext.q
ps=q.ps
def run(item,net,heads,d,smoke):
    pn,uid,site,x,force,modal,ck=item
    sim=pn=='Q'
    book=defaultdict(list);arr={}
    path=d/str(uid);path.mkdir()
    ledger=read(OLD/'artifacts'/('Q00' if smoke else d.name)/str(uid)/'ledger.json')
    old=OLD/'artifacts'/('Q00' if smoke else d.name)/str(uid)
    assert ledger['raw']==ps.digest(x) and ledger['force']==ps.digest(force)
    calls=load(old,'calls')
    basex=x[:,:2] if sim else x
    base=basex.reshape(-1,x.shape[-2],2048)
    bins=ps.grid(pn);f=bins*(.25 if pn=='F' else 4.)
    X=ps.tx(x,bins);F=ps.tx(force,bins)
    nfe=0;tic=time.time()
    for w in ['Mx','X','R']:
        for b in 'OV':
            if smoke and (w!='R' or b!='O'):continue
            db,kind,cal=(30,'Probe','L16') if sim else (5,'Added','L4')
            row,=calls.loc[(calls.spectrum==w)&(calls.batch==b)&(calls.kind==kind)&(calls.db==db)&(calls.cal==cal)].to_dict('records')
            case=row['case']
            J,log=shots(pn,uid,site,x,b,5,w)
            cals,_=build_cal(pn,uid,b,J,log,True)
            E,active=cals[cal]
            a=10**((5-db)/20)
            obs=base if sim else np.stack([y for y,k in J])
            jobs=[(u,K*a*a) for u,K in zip(obs,E,strict=True)]
            assert row['Y']==ps.digest(obs) and row['K_used']==ps.digest(np.stack([k for y,k in jobs]))
            tag=dict(panel=pn,site=site,uid=uid,cluster=ck['group'],case=case,spectrum=w,batch=b)
            out=defaultdict(list)
            for k in range(0,len(jobs),2 if pn=='F' else 8):
                sl=slice(k,k+(2 if pn=='F' else 8))
                s,n,_=ext.apply(net,heads,jobs[sl],active[sl],full=False,extra=extended)
                nfe+=n
                for i in '01':s['Dead'+i]=combination(s['raw'],s['A'+i],s['MC'],active[sl])
                for name,z in s.items():out[name].append(z)
            sig={k:np.concatenate(y) for k,y in out.items()}
            sig={m:sig[m] for m in (['raw','MC','Tune0','Tune1','Wjoint'] if sim else ['Wjoint','Tune0','Tune1'])}
            spectra={m:ps.tx(z.reshape(basex.shape),bins) for m,z in sig.items()}
            for m,z in sig.items():
                stamp=ps.digest(z)
                book['hashes'].append(dict(tag,method=m,Y=row['Y'],K=row['K_used'],output=stamp,
                    match=int(stamp==row[m]) if m in row else None))
            folds=ps.p.folds[:1] if sim else ps.p.folds
            for i,j,h in folds:
                ids=[i,j]
                H={m:ps.p.weighted(z,F,ids) for m,z in spectra.items()}
                if sim:
                    for m,v in H.items():arr[f'{case}_{m}']=v
                    arr.update(f=f,heldX=X[:,h],heldF=F[:,h,None,:],holdout=h)
                    arr['weak']=np.array([v.get('weak',0) for v in modal[0]])
                else:
                    from fieldgrid import run_fold
                    run_fold(old,dict(tag,holdout=h),H,f,X[:,h],F[:,h,None,:],book,arr)
    for k,v in book.items():save(path,k,v)
    file=path/('input.npz' if sim else 'fits.npz')
    np.savez_compressed(file,**arr)
    assert file.stat().st_size<95000000
    return dict(uid=uid,nfe=nfe,seconds=time.time()-tic,cpu=time.process_time(),bytes=file.stat().st_size,
                hashes=sum(v['match']==1 for v in book['hashes']))

def worker(args):
    items,part,smoke=args
    net,orig=q.models()
    q.modelcheck(net,orig)
    heads=ext.new_heads(orig,True,False)
    src=read(OLD/'sources.json')
    assert src['heads']=={k:q.tr.weight_hash(v) for k,v in heads.items()}
    results=[]
    for item in items:
        if isinstance(item,int):
            item=parent(80700+(0 if smoke else int(part[1:])),item)
            old=src['parents'][item[1]-645600]
            for k in ['clean','force','eigen','shape']:assert old[k]==item[-1][k]
        results.append(run(item,net,heads,OUT/part,smoke))
    q.modelcheck(net,orig)
    assert src['heads']=={k:q.tr.weight_hash(v) for k,v in heads.items()}
    return results

def main(part):
    identity()
    dest=OUT/part
    dest.mkdir(parents=True)
    smoke=part=='smoke'
    if smoke:
        from cross_validation import controls
        print(controls())
        rows=worker(([4],part,True))
    else:
        items=list(range(8)) if part[0]=='Q' else preparation(part)
        n=min(4,len(items))
        with ProcessPoolExecutor(n,mp_context=mp.get_context('spawn')) as pool:
            rows=sum(pool.map(worker,[(items[i::n],part,False) for i in range(n)]),[])
    nfe=sum(k['nfe'] for k in rows)
    assert nfe==(192 if smoke else len(rows)*6*(192 if part[0]=='Q' else 288))
    archive.BASE=ROOT
    seal(dest,ledger=rows,nfe=nfe)
if __name__=='__main__':main(sys.argv[1])
