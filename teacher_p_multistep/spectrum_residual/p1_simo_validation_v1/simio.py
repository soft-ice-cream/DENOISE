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
def source():
    return {v:sha(root/v) for v in ['simulate.py','evaluate.py','simio.py','PROTOCOL.md','joint.py']}
def dest(tag):
    return out/tag
BASE='12da720afe423c2047aa125d18142bec39c06f46'
TEACHER='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
arm=['R00','WK','WE']
SPLIT=272201
