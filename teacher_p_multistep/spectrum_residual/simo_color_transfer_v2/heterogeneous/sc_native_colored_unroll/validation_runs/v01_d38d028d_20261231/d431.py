"""Immutable D431 indices and external, input-addressed checkpoints (indices are 0-based)."""
from __future__ import annotations
import itertools
import json
import numpy as np
from vcommon import PLAN, RUN, PIN, rows, read, require, save, sha, digest, work, write
import design

P = read(PLAN/'protocol.json')['planned']['contrasts']
ARMS = tuple(P['full_arms'])
SEEDS = (None, 20261230, *P['fresh_noise_seeds'])
INPUTS = ('native', 'history', 'fresh1', 'fresh2', 'fresh3', 'fresh4')
TESTS = tuple(range(1,33))
LAYOUTS = {int(r['test']):r for r in rows(PLAN/'design/eth_layouts.csv')}
EVENTS = tuple(range(8))
A4 = list(itertools.combinations(EVENTS,4))
PAIR = list(itertools.combinations(EVENTS,2))
FIT = [(m,(i,)) for m in ARMS for i in EVENTS] + [('Raw', t) for t in PAIR]
FID = {k:i for i,k in enumerate(FIT)}
FIT_ARMS = ARMS+('Raw2',)
R4 = ('R4_short','R4_long')
ALPHA = float(np.log(10.)/20.48)
CACHE_FORMAT = 'V01-D431-v1'
D431 = [row for row in rows(PLAN/'design/eth_splits.csv') if row['design']=='D431']


def event_key(t):
    return ''.join(str(i+1) for i in t)


def event_index(s):
    return tuple(int(i)-1 for i in s.split())


def edges():
    out = []
    for r in D431:
        a,c,h = [event_index(r[k]) for k in ('ref_hits','candidate_pool','held_hits')]
        require(set(a+c+h)==set(EVENTS) and tuple(map(len,(a,c,h)))==(4,3,1), r)
        for s,t in design.nested(c,1,2):
            out.append((A4.index(a),s[0],PAIR.index(t),h[0]))
    data=np.array(out,dtype=np.int16).T
    require(data.shape==(4,1680) and len(set(out))==1680, 'D431 edge count')
    return data


IA,IS,IT,IH = edges()
REST = [tuple(i for i in EVENTS if i not in a) for a in A4]
NONOVERLAP = np.array([[set(h).isdisjoint(a) for _,h in FIT] for a in A4])
require(len(FID)==140 and (NONOVERLAP.sum(1)==62).all(),'fit whitelist')


def fit_id(method,hits):
    require((method,hits) in FID, ('undeclared fit',method,hits))
    return FID[method,hits]


def fingerprint(*parts):
    """Include dtype, shape, array bytes and scalar identity, with lengths."""
    import hashlib
    h=hashlib.sha256()
    for p in parts:
        if isinstance(p,np.ndarray):
            require(p.dtype != object,'unsupported hash')
            b=repr((p.dtype.str,p.shape)).encode()+b'\0'+p.tobytes()
        else:
            b=json.dumps(p,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
        h.update(len(b).to_bytes(8,'little'))
        h.update(b)
    return h.hexdigest()


def stamp(step,identity,sources):
    manifest=read(RUN/'run_manifest.json')
    return fingerprint(CACHE_FORMAT, PIN, step, identity, manifest['matched_weights'],
        manifest['python_environment'],manifest['protocol_sha256'],manifest['threads'],
        {k:sha(RUN/k) for k in ('vcommon.py','d431.py',*sources)})


def packed(path,**data):
    import io
    buf=io.BytesIO()
    for k,x in data.items():
        require(not np.asarray(x).dtype.hasobject,('object array',k))
    np.savez_compressed(buf,**data)
    write(path,buf.getvalue())


def seal_shard(folder,key,version,files,details):
    index=dict(key=key,version=version,files={p.name:sha(p) for p in files},details=details)
    require(len(index['files'])==len(files)>0 and all(p.parent==folder for p in files),key)
    save(folder/(key+'.index.json'),index)
    return index


def verified(folder,key,version):
    index=read(folder/(key+'.index.json'))
    require((index['key'],index['version'])==(key,version), ('wrong checkpoint',key))
    require(index['files'], ('no files',key))
    for name,h in index['files'].items():
        path=folder/name
        require(path.parent==folder and path.is_file() and sha(path)==h, ('shard checksum',key,name))
    return index


def assemble(records,keys,version):
    found={}
    for rec in records:
        k=rec['key']
        require(k in keys, ('unexpected key',k))
        require(k not in found, ('duplicate key',k))
        require(rec['version']==version, ('cache version',k))
        found[k]=rec
    require(len(found)==len(keys) and set(found)==set(keys),('missing shard',sorted(set(keys)-set(found))))
    return [found[k] for k in keys]


def pool_map(worker,jobs,nproc,stage,progress=1):
    """On a worker error, stop dispatch and terminate active numerical workers."""
    import multiprocessing as mp
    import time
    start=time.monotonic()
    results=[]
    with mp.get_context('spawn').Pool(nproc) as pool:
        for rec in pool.imap_unordered(worker,jobs,chunksize=1):
            results.append(rec)
            if len(results)%progress==0 or len(results)==len(jobs):
                print(stage,len(results),'/',len(jobs),rec['key'],round(time.monotonic()-start,1),'s',flush=True)
    return results
