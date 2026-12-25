"""Experiment-local manifests. Historical directories are read-only."""
from features_xh import digest,sha,get,save,repo,table
from pathlib import Path
import sys,os,time,json,csv,gzip
import numpy as np
here=Path(__file__).resolve().parent
D=here/'artifacts'
old=here.parent/'crosshammer'
teacher='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
heads='28a6193c4018206eb5432ed5bd81e8ed9801b61b6689f645cf4099c02a88a1d2'
def checkpast(tag):
    d=old/'artifacts'/tag
    doc=get(d/'OK.json')
    for k,v in doc['files'].items():assert sha(d/k)==v,(tag,k)
    for k,v in doc['code'].items():assert sha(old/k)==v,(tag,k)
    assert doc['updates']==0 and doc['teacher']==teacher and doc['heads']==heads
    return sha(d/'OK.json')
def finish(out,**k):
    scripts=[*here.glob('*.py'),*here.glob('*PROTOCOL*.md')]
    code={p.name:sha(p) for p in sorted(scripts)}
    fs={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ['OK.json','console.log']}
    assert len(fs)>1 and 'source.txt' in fs
    save(out/'OK.json',dict(updates=0,teacher=teacher,heads=heads,code=code,files=fs,**k))
def verify(d):
    o=get(d/'OK.json')
    assert o['updates']==0 and o['teacher']==teacher and o['heads']==heads
    assert set(o['files'])=={f.name for f in d.iterdir() if f.name not in ['OK.json','console.log']}
    for k,v in o['files'].items():assert sha(d/k)==v,(d,k)
    for k,v in o['code'].items():assert sha(here/k)==v,k
    return o
