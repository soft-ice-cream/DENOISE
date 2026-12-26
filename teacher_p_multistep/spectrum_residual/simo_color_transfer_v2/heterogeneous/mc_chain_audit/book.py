from pathlib import Path
import hashlib,json,os,time
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/'mc_pole_support'
OUT=BASE/'artifacts'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def dump(f,x):
    assert not f.exists()
    f.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False,default=lambda z:z.tolist())+'\n')
def save(d,n,rows):
    pd.DataFrame(rows).to_csv(d/(n+'.csv.gz'),index=False,float_format='%.14g',compression={'method':'gzip','mtime':0,'compresslevel':5})
def load(d,n):return pd.read_csv(d/(n+'.csv.gz'),low_memory=False)
def seal(d,**info):
    dump(d/'OK.json',dict(commit=os.environ['GITHUB_SHA'],run=os.environ['GITHUB_RUN_ID'],updates=0,
        files={f.relative_to(d).as_posix():sha(f) for f in sorted(d.rglob('*')) if f.is_file()},
        code={f.name:sha(f) for pat in ('*.py','PLAN.md','PROTOCOL.md','INPUTS.json') for f in BASE.glob(pat)},**info))
def check(d):
    m=read(d/'OK.json')
    assert not m['updates']
    for k,v in m['files'].items():assert sha(d/k)==v,k
    for k,v in m['code'].items():assert sha(BASE/k)==v,k
    return m
def identity():
    ids=read(BASE/'INPUTS.json')
    for f,k in [(BASE/'PLAN.md','plan_blob'),(OLD/'MANIFEST.json','manifest_blob'),(OLD/'sources.json','source_blob')]:
        b=f.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==ids[k]
    assert read(OLD/'sources.json')['teacher']==ids['teacher']
    return ids
