"""Table I/O and paired stratified resampling for predeclared groups."""
import numpy as np
from pathlib import Path
import csv,hashlib,json,gzip
root=Path(__file__).resolve().parent
out=root/'artifacts'
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,allow_nan=False,ensure_ascii=False,indent=1,default=lambda v:v.tolist())+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def tab(p,rs):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rs for k in row)))
        w.writeheader();w.writerows(rs)
def verify(p):
    d=read(p/'OK.json')
    for k,v in d['files'].items():assert sha(p/k)==v
    return d
def write_ok(d,**kw):
    save(d/'OK.json',dict(**kw,files={p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file() and p.name!='OK.json' and p.suffix!='.log'}))
def unique(ps,hist):
    for field in ['id','geometry','clean']:
        s={r[field] for r in ps}
        assert len(s)==len(ps) and not s & {r[field] for r in hist},field
archive=root.parent/'p1_simo_validation_v1'
prevroot=root.parent/'p1_white_simo_v1'
def source():
    return {v:sha(root/v) for v in ['five.py','dbio.py','PROTOCOL.md']}
def dest(tag):
    return out/tag
BASE='dc437ada49171206c3d9aab9f5a1600e4cf2d5da'
TEACHER='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
arm=['R00','WK','WE']
SPLIT=272201
