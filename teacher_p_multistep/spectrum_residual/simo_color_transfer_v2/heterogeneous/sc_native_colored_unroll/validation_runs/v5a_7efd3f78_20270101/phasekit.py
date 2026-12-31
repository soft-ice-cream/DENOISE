"""Shared control plane for the four approved zero-training stages. Standard library only."""
from collections import Counter
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone

HOME=Path(__file__).resolve().parent
DIR=HOME.parent
B=DIR.parent
H=B.parent
ROOT=B.parents[4]
ETH=B/'eth_multi_sensor'
PLAN=B/'validation_plan_20261231'
ROAD=B/'post_v1_roadmap_20261231'
V=DIR/'v01_d38d028d_20261231'
P=DIR/'v3b_7efd3f78_20270101'
A=Path(sys.argv[0]).resolve().parent
CACHE=Path(os.environ.get('PHASE_CACHE','.')).resolve()
V1C=Path(os.environ.get('V01_CACHE','.')).resolve()
V3C=Path(os.environ.get('V3B_CACHE','.')).resolve()
PHASES=['v5a_7efd3f78_20270101','v4_qtf_7efd3f78_20270101','v2b_7efd3f78_20270101','v5c_closeout_20270101']
PIN='d38d028d46479fe63d2c90649469a1200508a432'
V1='04ac6dc7948c0581e8ce6133e0b5e46803c95521'
ROADMAP='7efd3f7885cbd0e0fb459aa4b77d5fd414009846'
V3='dcdb0e55a45c9be01144b061e350225d9b81d702'
SCOPE=dict(training=0,model_updates=0,strict_single_channel=True,third_specimen_sealed=True,
           third_specimen_accessed=False,plan=PIN,route=ROADMAP,v1=V1,v3b=V3)
END=datetime(2027,1,1,1,0,0,tzinfo=timezone.utc).timestamp()
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
sys.path[1:1]=list(map(str,[V,ETH,PLAN,B/'research_review_20261231',B,B/'eb_calib',H/'sc_sigma_decouple_probe']))


def need(ok,*why):
    if not ok:
        raise RuntimeError(str(why))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def raw(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def git(*args):
    return raw(*args).decode().strip()


def check(folder,items):
    for k,h in items.items():
        p=(folder/k).resolve()
        need(p.is_relative_to(folder) and p.is_file(),'required',k)
        value=sha(p)
        need(h==value,'SHA-256',k,h,value)


def read(p):
    return json.loads(Path(p).read_bytes(),parse_constant=lambda v:need(False,'nonfinite',v))


def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(p,b):
    p=Path(p).resolve()
    need(p.is_relative_to(CACHE) or (p.parent==A and p.suffix in ('.md','.json','.csv')
         and len(b)<5_000_000),'output boundary',p.name,len(b))
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(b)
    tmp.replace(p)


def encoded(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2,
                       default=lambda x:x.item())+'\n').encode()


def save(p,val):
    write(p,encoded(val))


def table(p,items):
    items=list(items)
    need(items,'empty table',p.name)
    s=io.StringIO()
    writer=csv.DictWriter(s,fieldnames=list(items[0]),lineterminator='\n')
    writer.writeheader()
    for r in items:
        need(r.keys()==items[0].keys(),'table key',p.name,list(r))
        need(all(not isinstance(x,float) or math.isfinite(x) for x in r.values()),'nonfinite table',p.name)
        writer.writerow(r)
    write(p,s.getvalue().encode('utf-8'))


def npz(p,**data):
    import numpy as np
    buf=io.BytesIO()
    need(all(not np.asarray(v).dtype.hasobject for v in data.values()),'object arrays')
    np.savez_compressed(buf,**data)
    write(p,buf.getvalue())


def sha_array(a):
    import numpy as np
    return digest(np.ascontiguousarray(a).tobytes())


def thread_setup():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(298021)


class TimeLimit(Exception):
    pass


def remaining():
    return END-time.time()


def time_check(reserve=180):
    if remaining()<reserve:
        raise TimeLimit('Beijing 09:00 hard stop, retaining sealed shards')


def gate(stage,fn):
    need(A.parent==DIR and A.name in PHASES and not (A/'HOLD.json').exists(),'stage or previous HOLD')
    try:
        need(__debug__ and os.environ.get('PHASE_CACHE') and CACHE.name==A.name and
             not CACHE.is_relative_to(ROOT) and not any((d/'.git').exists() for d in [CACHE,*CACHE.parents]),
             'external path')
        CACHE.mkdir(parents=True,exist_ok=True)
        time_check()
        return fn()
    except BaseException as e:
        def sanitize(x):
            for p,lab in [(ROOT,'ROOT'),(CACHE,'CACHE'),(V1C,'V1'),(V3C,'V3b'),(Path.home(),'HOME')]:
                x=x.replace(str(p),'<'+lab+'>').replace(p.as_posix(),'<'+lab+'>')
            return x
        timed=isinstance(e,TimeLimit)
        info=dict(**SCOPE,stage=stage,reason='time_limit' if timed else 'technical',
                  error=sanitize(str(e)),trace=sanitize(traceback.format_exc()),
                  at_utc=datetime.now(timezone.utc).isoformat())
        save(A/('STOP.json' if timed else 'HOLD.json'),info)
        raise


def pin():
    from importlib.metadata import version
    import platform
    before={}
    for d,ref in [(PLAN,PIN),(ROAD,ROADMAP),(V,V1),(P,V3)]:
        name=rel(d)
        h=git('rev-parse',ref+':'+name)
        need(h==git('rev-parse','HEAD:'+name),'historical tree',d.name)
        before[name]=h
    need(sha(V/'SEAL.json')=='65fe58e760d4d2b72b85e53380403b45c50df460052aa850c5ad8d8222ad8456'
         and sha(P/'SEAL.json')=='aa04ea28f48536cd40dcb37ef4b3f8992b9456cb0dd685c352b080623697001d','anchors')
    for directory in [V,P,*[DIR/name for name in PHASES[:PHASES.index(A.name)]]]:
        r=read(directory/'SEAL.json')
        need(r['training']==0 and not r['third_specimen_accessed'] and r['third_specimen_sealed']
             and r['strict_single_channel'],'scope',directory.name)
        check(directory,r['sha256'])
        check(ROOT,r.get('workflow_sha256',{}))
    src=read(P/'SEAL.json')
    check(ROOT,src['frozen_sha256'])
    from integrity import verify_sources
    proof,_,_=verify_sources()
    need(proof['matched_weights']==src['weights'] and proof['seals_sha256']==src['input_seals'],'lineage')
    env=dict(python=platform.python_version(),device='cpu',
             **{k:version(k) for k in ('numpy','torch','scipy','pandas')})
    need(env==src['environment']['software'],'versions',env)
    allowed=[rel(A)+'/', '.github/workflows/closed-evidence-20270101.yml']
    lines=git('status','--porcelain','--untracked-files=all')
    need(not lines or all(any(x[3:].startswith(k) for k in allowed) for x in lines.splitlines()),
         'unexpected changes',lines[:400])
    return dict(**SCOPE,environment=env,trees=before,host=platform.processor(),
                reference_shas={d.name:sha(d/'SEAL.json') for d in [V,P,*[DIR/n for n in PHASES[:PHASES.index(A.name)]]]},
                previous=git('rev-parse','HEAD'),proof=proof,passed=True)


def lock():
    z=read(A/'snapshot.json')
    check(A,z['code'])
    check(ROOT,z.get('dependencies',{}))
    need(z['training']==0 and z['third_specimen_accessed'] is False,'stage lock')
    return z


def receipt(label,idx):
    return CACHE/label/(str(idx)+'.receipt.json')


def lookup(label,idx):
    p=receipt(label,idx)
    if not p.exists():
        return None
    r=read(p)
    need(r['stage_snapshot']==sha(A/'snapshot.json') and r['id']==idx and r['part']==label,'stale shard',idx)
    check(CACHE,r['files'])
    return r


def commit_shard(label,idx,files,**info):
    r=dict(part=label,id=idx,stage_snapshot=sha(A/'snapshot.json'),
           files={p.relative_to(CACHE).as_posix():sha(p) for p in files},**info)
    save(receipt(label,idx),r)
    return r


def run_shards(label,fn,ids,n,init=None):
    """Never call an estimator for a completed, validated shard."""
    lock()
    start=time.monotonic()
    seen={}
    todo=[]
    for i in ids:
        old=lookup(label,i)
        if old is not None:
            seen[i]=old
        else:
            todo.append(i)
    print('release',label,'existing',len(seen),'new',len(todo),'workers',n,flush=True)
    if todo:
        time_check()
        context=mp.get_context('spawn')
        with context.Pool(n,initializer=init) as pool:
            it=pool.imap_unordered(fn,todo,chunksize=1)
            for _ in todo:
                try:
                    row=it.next(timeout=max(0.1,min(900,remaining()-180)))
                except mp.TimeoutError:
                    time_check(181)
                    raise
                need(row['id'] in todo and row['id'] not in seen,'duplicate shard')
                seen[row['id']]=row
                if len(seen)%max(1,len(ids)//16)==0 or len(seen)==len(ids):
                    print(label,len(seen),'/',len(ids),'seconds',round(time.monotonic()-start,2),flush=True)
                time_check()
    out=[lookup(label,i) for i in ids]
    need(all(r==seen[i] for i,r in zip(ids,out,strict=True)),'receipt mismatch',label)
    return out


def finish(stage,expected,counts,additional=None):
    z=lock()
    need(not (A/'HOLD.json').exists() and not (A/'SEAL.json').exists(),'publication state')
    need(counts==expected,'invocations',counts,expected)
    req={'REPORT.md','decision.json','flightcheck.json','snapshot.json','provenance.json'}
    files=sorted(A.iterdir())
    need(req.issubset({p.name for p in files}) and all(p.is_file() and not p.is_symlink()
         and p.stat().st_size<5_000_000 and p.suffix in ('.py','.csv','.md','.json') for p in files),
         'light delivery')
    d=read(A/'decision.json')
    need(all(d[k]==v for k,v in SCOPE.items()) and read(A/'flightcheck.json')['passed'],'boundary')
    proof=read(A/'provenance.json')
    save(A/'SEAL.json',dict(**SCOPE,stage=stage,counts=counts,environment=proof['environment'],
         upstream=proof['reference_shas'],weights=proof['proof']['matched_weights'],
         input_seals=proof['proof']['seals_sha256'],dependencies=z.get('dependencies',{}),
         sha256={p.name:sha(p) for p in files},extra=additional or {}))
    check(A,read(A/'SEAL.json')['sha256'])
    print('SEALED',stage,sha(A/'SEAL.json'),counts,flush=True)
