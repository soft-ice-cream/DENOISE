"""Load two immutable SL/SR prediction banks, seal provenance and dispatch zero-inference analysis."""
import sys,os,time,json,hashlib,shutil
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
import score_bank as b
import separate_poles as sp

base=Path(__file__).resolve().parent
old=b.BASE
shelf=old/'artifacts/crscores'
source='d56da308132baf289527c708fb195019874af034'
lock='41c87c780f07401514512352b3027d639bbf004f'
def csv(path,rows):
    pd.DataFrame(rows).to_csv(path,index=False,float_format='%.13g',compression=dict(method='gzip',mtime=0))
def work(arg):
    part,i,records=arg
    out=b.TEMP/'piout'/part
    out0=shelf/part
    m=b.data(b.ind,'banks.csv').set_index('group')
    book=b.data(b.ind,'inputs.csv.gz').set_index(['group','drive','hit'])
    cats=defaultdict(lambda:defaultdict(list))
    for r in b.data(out0,f'catalogs{i}.csv.gz').itertuples():
        assert r.j==len(cats[r.group][r.method])
        cats[r.group][r.method].append(r)
    prior=defaultdict(dict)
    for r in b.data(out0,f'scores{i}.csv.gz').itertuples():
        prior[r.group][r.method]=r
    refs=b.data(out0,f'references{i}.csv.gz')
    indices={k:g.sort_values('mode') for k,g in refs.groupby('group')}
    with np.load(out0/f'matrices{i}.npz',allow_pickle=False) as mm:
        matrices={k:mm[k] for k in ['ref','fixed_CC','fixed_Wjoint','fixed_raw','free_CC','free_CC_W','free_CC_raw']}
    logs=defaultdict(list);mats=defaultdict(list);sp.checks.clear()
    start=time.time()
    for pn,uid,site,x,F,(ref,R) in records:
        bins=b.grid(pn);X=b.tx(x,bins);J=b.tx(F,bins)
        assert np.array_equal(sp.freq,bins*4.) and pn=='S'
        clean=b.p.weighted(X,J,[0,1])
        direct,Z=sp.truths(uid,ref,R)
        baseh=(clean,direct,Z)
        for key,q in [('continuous',direct),('FOH',Z),('clean',clean)]:
            sp.table_modes(q,ref,R,key,dict(uid=uid,site=site),logs['controls'])
        # Closure of the FOH transfer minus the final state correction is
        # checked in known_system.response, called once by cases().
        for batch,db in b.SCHEDULE:
            for spectrum in b.SP:
                tag,shots=b.bundle(pn,uid,site,x,batch,db,spectrum)
                k=tag['group']; anchor=indices[k]
                assert (anchor.holdout==2).all() and list(anchor['mode'])==list(range(len(ref)))
                arrays={c:z[anchor.vector_idx.to_numpy()] for c,z in matrices.items()}
                bank=b.attach(tag,x,F,bins,shots,m,book)
                sp.audit_entry(tag,bank,baseh,ref,R,X,J,cats[k],prior[k],arrays,logs,mats)
        print('done',part,i,uid,len(logs['swaps']),round(time.time()-start,2),flush=True)
    for k,rows in logs.items():csv(out/f'{k}{i}.csv.gz',rows)
    a={k:np.asarray(v,dtype=np.complex128) for k,v in mats.items()}
    assert len(a['fit'])*4==len(logs['swaps']) and all(np.isfinite(v).all() for v in a.values())
    np.savez_compressed(out/f'vectors{i}.npz',**a)
    return dict(piece=i,parents=len(records),items={k:len(z) for k,z in logs.items()},errors=dict(sp.checks))
def run(part):
    assert part in ('SL','SR')
    mark=time.time()
    original=shelf/part
    prev=b.validate(original,'score_'+part)
    summary=b.get(old/'artifacts/crsummary/OK.json')
    assert summary['scores'][part]==b.sha(original/'OK.json') and summary['status']=='STOP'
    assert prev['bank']==b.sha(b.ind/'OK.json')==b.sha(original/'bank_OK.json')
    bank=b.validate(b.ind,part)
    assert bank['inputs']==b.histories()
    assert bank['count']==len(list(b.pred.glob('*.npz')))==288
    assert (b.ind/'source.txt').read_text().split()==['553484bf65980b93560da4819711d0b5660d0546',b.bank_id,part]
    dst=b.TEMP/'piout'/part;dst.mkdir(parents=True)
    (dst/'source.txt').write_text(os.environ['GITHUB_SHA']+' '+os.environ['GITHUB_RUN_ID']+' '+part+'\n')
    a=b.cases(part)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        stats=list(pool.map(work,[(part,i,a[i::4]) for i in range(4)]))
    count={k:sum(u['items'][k] for u in stats) for k in ('tracks','controls','swaps')}
    assert count['tracks']==2304*7 and count['controls']==192*3
    matches=int(b.concat(original,'scores').query("method=='CC'").paired.sum())
    assert count['swaps']==matches*4*5
    meta=dict(updates=0,nfe=0,parents=24,old=source,plan=lock,part=part,score=summary['scores'][part],
              cache=prev['bank'],cached_groups=bank['count'],rows=count,workers=stats,
              fit_designs=matches*3+2*bank['count'],matched=matches,seconds=time.time()-mark,
              code={k:b.sha(base/k) for k in ['PROTOCOL.md','separate_poles.py','audit_archive.py']},
              files={p.name:b.sha(p) for p in dst.iterdir()})
    (dst/'OK.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('VERIFIED',part,count,meta['fit_designs'],round(time.time()-mark,2))
if __name__=='__main__':run(sys.argv[1])
