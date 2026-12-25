"""Sealed sources and multichannel input panels. No outcome table is used to generate candidates."""
from pathlib import Path
import sys,os,json,hashlib,time,subprocess
import numpy as np
from numpy.linalg import norm
import pandas as pd
from bench_wh import fr,ippt,actual,p,tx
from store_wh import sha,digest,save,get,verify as verify_old,D as hist,repo,teacher,heads,checkpast,table
from statistics_wh import load
from functools import lru_cache

base=Path(__file__).resolve().parent
result=base/'artifacts'
temp=Path(os.environ['RUNNER_TEMP'])/'hccache'
origin='712d7c147f0403c9920714bd87e781e05ae26e5b'
registry_hash='affd102257d0830aa21f84b3858e95ff06a3b5aa679e7a79475df5b78ff78b71'
assert base.parent==hist.parents[1]
def finish(folder,code,**v):
    scripts={f:sha(base/f) for f in ['PROTOCOL.md']+list(code)}
    files={x.name:sha(x) for x in sorted(folder.iterdir()) if x.is_file() and x.name not in ('OK.json','console.log')}
    assert 'source.txt' in files and len(files)>1
    save(folder/'OK.json',dict(files=files,code=scripts,origin=origin,updates=0,teacher=teacher,heads=heads,**v))
    return verify(folder)
def verify(folder):
    u=get(folder/'OK.json')
    assert (u['origin'],u['updates'],u['teacher'],u['heads'])==(origin,0,teacher,heads)
    for f,s in u['code'].items():assert sha(base/f)==s,f
    for f,s in u['files'].items():assert sha(folder/f)==s,f
    return u
def audit():
    book=hist/'whrelease'/'registry.json'
    assert sha(book)==registry_hash
    rel=verify_old(hist/'whrelease')
    control=hist.parent/'controls'
    for sub in ('out','ties','matched','paired'):
        d=control/sub;v=verify_old(d)
        entry=dict(out='roundoff',ties='tie',matched='matched',paired='paired')[sub]
        assert sha(control/(entry+'_wh.py'))==v['program']
    z=get(book)
    for name,w in z['records'].items():
        assert sha(hist/name/'OK.json')==w['manifest']
        verify_old(hist/name)
    a=get(hist/'whprep/sources.json')
    for f,k in a['files'].items():assert sha(repo/f)==k,f
    for n,k in a['archives'].items():assert checkpast(n)==k
    assert p.TEACHER==teacher and p.bsh==heads
    # Also pin all common local Python modules to the previous commit where available.
    return dict(registry=registry_hash,files=rel['verified_files'],archives=len(z['records']),
                modules=a['files'],old_inputs=a['archives'],paired=sha(control/'paired/OK.json'),
                source=sha(hist/'whrelease/OK.json'))
def csvfile(out,name,rows):
    a=pd.DataFrame(rows)
    assert len(a)
    ext='.csv.gz' if name.endswith('.gz') else '.csv'
    path=out/(name.removesuffix('.gz')+ext)
    a.to_csv(path,index=False,float_format='%.13g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
def key(s,u,b,d,w):return f'{s}{u:02d}_{b}_{d}_{w}'
def status(s,u,case,b,db,w):
    return dict(group=key(s,u,b,db,w),panel=s,uid=u,site=case,batch=b,db=db,spectrum=w)
def sources():
    pool=[[] for _ in range(4)]
    for i in range(6):
        case,force,fd,z=ippt(i)
        pool[i%4].append(('T',i,case,z,fd,None))
        prior=load(hist/f'A{i:02d}','physics')
        for c in range(8):
            uid=i*8+c;G=p.structure(i,c);x,f,_,ck=p.response(force,G)
            row=prior.loc[prior.uid==uid].iloc[0]
            for m in ('clean','force','eigen','shape'):assert ck[m]==row[m],(m,uid)
            assert np.array_equal(fd,f)
            pool[(uid+2)%4].append(('S',uid,case,x,f,actual(G)))
    frs=[]
    for i,state,pos,path,fh,y,fd in fr.read_source():
        frs.append(i)
        pool[(i+2)%4].append(('F',i,state+f'_p{pos}',y[None],fd[None],None))
    assert sorted(frs)==list(range(16))
    assert sum(map(len,pool))==70
    return pool

def schedules(panel):
    if panel=='S':
        yield 'T',5,'W'
        return
    for b in 'JLN':
        if panel=='T':yield b,0,'W'
        yield b,5,'W'
    yield 'N5',5,'W'
    if panel=='T':yield 'N0',0,'W'
    for w in ('Mx','X','R'):yield 'J',5,w
    yield 'H',5,'W'

@lru_cache(None)
def indexed(fname):
    u=load(hist/fname,'inputs')
    return u[u.domain=='native'].set_index(['uid','batch','db','spectrum','drive','hit'])
def tickets(panel,uid,name,x,batch,db,sp):
    frame=panel=='F';sim=panel=='S'
    bins=np.arange(8,321) if frame else p.bins
    refbatch='J' if batch.startswith('N') and len(batch)>1 else batch
    if sim:idx,seed=17200+uid,277121
    elif batch=='H':idx,seed=((69500+uid,292131) if frame else (69400+uid,292031))
    else:
        j='JLN'.index(refbatch)
        idx=(37100 if frame else 19100)+100*j+uid
        seed=(281431 if frame else 281331)+200*j
    unc=batch in ('N0','N5')
    fname=(f'B{uid%4:02d}' if frame else f'A{(uid//8 if sim else uid):02d}')
    tab=indexed(fname)
    for a in range(len(x)):
        for h in range(2 if sim else 3):
            r=x[a,h]
            if frame:(y,k),info=fr.expose(r,bins,idx,h,db,sp,seed)
            else:(y,k),_,info=p.ip.perturb(r,bins,idx,3*a+h,sp,db,seed)
            if batch!='H':
                v=tab.loc[(uid,refbatch,db,sp,a,h)]
                assert v['u']==digest(r) and v['Y']==digest(y) and v['K']==digest(k)
                assert v.innovation==info['innovation']
            else:
                assert digest(y) not in set(tab['Y']) and info['innovation'] not in set(tab.innovation)
            use=r if unc else y
            tag=status(panel,uid,name,batch,db,sp)
            tag.update(drive=a,hit=h,seed=seed if not unc else -1,index=idx if not unc else -1,sd=info['sd'],
                       added=not unc,observation=digest(use),CSD=digest(k),base=digest(r),
                       noise='none' if unc else info['innovation'],matched_arm='scale' if unc else 'new' if batch=='H' else 'replay')
            yield (use,k),tag
def jobs(s,u,case,x):
    for b,d,m in schedules(s):
        yield status(s,u,case,b,d,m),list(tickets(s,u,case,x,b,d,m))
