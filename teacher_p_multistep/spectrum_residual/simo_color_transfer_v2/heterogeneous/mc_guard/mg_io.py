"""Source identities and append-only stage manifests."""
from pathlib import Path
import os,sys,json,hashlib,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts'
PRE=ROOT.parent/'mc_quiet'
OLD=PRE/'artifacts'
HIST='f15e61483018927b7e136d4ec7e14accbdfe147a5d7560497b9063ec4b5d06ea'
BASE='7c09bcbaebb4f841a24f625efbcc463247380ec2'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def dump(p,v):
    assert not p.exists(),p
    def convert(x):
        if isinstance(x,Path):return str(x)
        return x.tolist()
    p.write_text(json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False,default=convert)+'\n')
def files(dir):
    return {p.relative_to(dir).as_posix():sha(p) for p in sorted(dir.rglob('*')) if p.is_file() and p.name not in ('OK.json','console.log')}
def checkprev():
    assert sha(PRE/'MANIFEST.json')==HIST
    doc=read(PRE/'MANIFEST.json')
    assert len(doc['sha256'])==809 and doc['updates']==0
    for k,v in doc['sha256'].items():assert sha(PRE/k)==v,k
    return doc
def seal(dest,scripts,**kw):
    files0=files(dest)
    dump(dest/'OK.json',dict(part=dest.name,head=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],
        base=BASE,previous=HIST,code={k:sha(ROOT/k) for k in ['DIAGNOSTIC_PLAN.md','mg_io.py',*scripts]},files=files0,**kw))
    print('Verified outputs',dest.name,len(files0),flush=True)
def verify_stage(name):
    d=OUT/name
    v=read(d/'OK.json')
    assert v['base']==BASE and v['previous']==HIST and v['part']==name
    for k,h in v['code'].items():assert sha(ROOT/k)==h,k
    assert files(d)==v['files'],name
    return v
def write(d,n,frame,gzip=True):
    f=pd.DataFrame(frame)
    assert len(f) and not np.isinf(f.select_dtypes(include='number').to_numpy()).any(),n
    p=d/(n+'.csv'+('.gz' if gzip else ''))
    assert not p.exists(),p
    f.to_csv(p,index=False,float_format='%.13g',compression=dict(method='gzip',compresslevel=5,mtime=0) if gzip else None)
    return f
def csv(p):return pd.read_csv(p,keep_default_na=False,na_values=[''],low_memory=False)
