"""New force sources; exact same 12-DOF propagator as historical known-system controls."""
import os, json, hashlib, sys, time, csv
from pathlib import Path
import numpy as np
from numpy.linalg import norm
import torch
import paired_sources as ps
from paired_sources import p,tx,actual
from fixture import power,spectrum,draw
from marginal_noise import avg
import train as tr
BASE=Path(__file__).resolve().parent
ROOT=BASE/'artifacts'
TEMP=Path(os.environ['RUNNER_TEMP'])/'mfcache'
BINS=p.bins
SEEDS=(294101,294102)
CAL_N=16
BASE_FILES=['PROTOCOL.md','THEORY.md','mfdata.py','mfops.py','mfmodel.py','preflight.py']
def sha(fn):return hashlib.sha256(Path(fn).read_bytes()).hexdigest()
def dump(fn,u):
    def cast(x):
        if isinstance(x,Path):return str(x)
        if isinstance(x,set):return sorted(x)
        return x.tolist()
    Path(fn).write_text(json.dumps(u,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False,default=cast)+'\n')
def read(fn):return json.loads(Path(fn).read_text())
def seal(path,code,**other):
    assert not (path/'OK.json').exists()
    dump(path/'OK.json',dict(code={k:sha(BASE/k) for k in code},
         files={k.relative_to(path).as_posix():sha(k) for k in sorted(path.rglob('*')) if k.is_file() and k.name!='console.log'},
         teacher=ps.teacher,legacy=ps.heads,head=os.environ['GITHUB_SHA'],**other))
def check(path):
    m=read(path/'OK.json')
    assert ps.teacher==m['teacher'] and ps.heads==m['legacy']
    for k,v in m['code'].items():assert sha(BASE/k)==v,k
    for k,v in m['files'].items():assert sha(path/k)==v,k
    return m
def force(group):
    r=np.random.default_rng([294001,group]);t=np.arange(16384)/65536.
    du=r.uniform(.00022,.00049,(4,3,1));on=r.uniform(.005,.018,(4,3,1))
    z=np.clip((t-on)/du,0.,1.)
    pulse=np.maximum(np.sin(np.pi*z),0.)**r.uniform(1.15,1.8,(4,3,1))
    return (pulse*(1+r.uniform(-.42,.42,(4,3,1))*(z-.5))*r.uniform(50,250,(4,3,1))
            *r.choice([-1.,1.],(4,1,1))*(z>0)*(z<1))
def simulate(group,cell):
    assert group in (*range(80400,80432),80500,80501,*range(80600,80612))
    G=p.structure(group,cell)
    X,F,_,ck=p.response(force(group),G)
    return X,F,actual(G),dict(ck,group=group,uid=group*8+cell,cell=cell)
def templates(uid,dv,hit,kind):
    _,d,l=tr.shapes()
    r=np.random.default_rng([294002,uid,dv,hit])
    f=np.arange(1025)*4.
    if kind=='W':return np.ones((3,1025)),0.
    if kind=='Train':
        t=r.uniform(0,1,(3,1))
        base=np.exp(t*np.log(d)+(1-t)*np.log(l)+r.uniform(-.32,.32,(3,1))*np.log(np.maximum(f,80)/900))
        a=r.uniform(.65,1.,(3,1))
        v=(1-a)+a*base/avg(base)[:,None]
    elif kind=='Mx':
        v=np.array([d,l,d] if r.integers(2) else [l,d,l])[r.permutation(3)]
    else:
        assert kind in ('X','R')
        v=.32+.68*r.uniform(95,210,(3,1))/np.maximum(f,32)
        for lo,hi in [(195,600),(685,1180)]:
            centers=r.uniform(lo,hi,(3,1))
            v=v+r.uniform(12,27,(3,1))*np.exp(-.5*((f-centers)/r.uniform(8,22,(3,1)))**2)
    return v/avg(v)[:,None],.55 if kind=='R' else 0.
def expose(x,uid,batch,db,kind):
    q=[];log=[]
    for a in range(4):
        for h in range(2):
            v=x[a,h];d,rho=templates(uid,a,h,kind)
            sd=np.sqrt(power(v,BINS)*10**(-db/10)/(2*d[:,BINS].sum()))
            e=np.random.default_rng([294003,uid,a,h,'OV'.index(batch)]).standard_normal((4,2048))
            y=v+sd*draw(d,e,rho)
            K=sd**2*spectrum(d,rho)
            ex=10*np.log10(power(v,BINS)/(2*np.trace(K[BINS].real,axis1=1,axis2=2).sum()))
            assert abs(ex-db)<1e-10
            q.append((y,K))
            log.append(dict(drive=a,hit=h,db=db,batch=batch,spectrum=kind,uid=uid,actual_db=10*np.log10(power(v,BINS)/power(y-v,BINS)),
                 base=ps.digest(v),noise=ps.digest(e),CSD=ps.digest(K),observation=ps.digest(y)))
    return q,log
def train_case(index):
    assert 0<=index<256
    group=80400+index//8;cell=index%8
    x,F,(ref,_),ck=simulate(group,cell)
    db=[5,0][(cell+group)%2]
    pairs=[expose(x,ck['uid'],b,db,'Train') for b in 'OV']
    assert all(i['CSD']==j['CSD'] and i['noise']!=j['noise'] for i,j in zip(pairs[0][1],pairs[1][1],strict=True))
    return x[:,:2],F[:,:2],ref,pairs[0][0]+pairs[1][0],dict(ck,db=db,index=index,inputs=pairs[0][1]+pairs[1][1])
