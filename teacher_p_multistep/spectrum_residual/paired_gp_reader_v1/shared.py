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
def matrix(n,seed):
    g=np.random.default_rng(seed)
    return np.hstack([g.multinomial(n,np.full(n,1/n),10000) for _ in range(4)]).astype(float)
def interval(v,M,den=None):
    if den is None:den=np.ones_like(v)
    if den.sum()<=0:return [None]*3
    dn=M@den;ratio=(M@v)[dn>0]/dn[dn>0]
    return [float(v.sum()/den.sum()),*np.quantile(ratio,[.025,.975]).tolist()]
def add(row,key,t):
    for suffix,a in zip(['','_lo','_hi'],t):row[key+suffix]=a
def done(dst,**kw):
    save(dst/'OK.json',dict(**kw,files={p.name:sha(p) for p in dst.iterdir() if p.suffix in ('.csv','.png','.json','.gz','.npz') and p.name!='OK.json'}))
