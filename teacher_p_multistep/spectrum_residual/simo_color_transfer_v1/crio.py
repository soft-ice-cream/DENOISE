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
prevroot=root.parent/'p1_white_5db_v1'
TEACHER='63e57da0f39f9443a00bd1f30a9e4657f5aad1bedda87b3ed976afcd0b116a8f'
def source(*names):
    items=[root/k for k in names]+[root/'crio.py',root/'methods.py',archive/'joint.py']
    items += [root.parent/k for k in ('mechanical.py','stable.py','reader.py','train.py','infer.py','templates.json')]
    return {str(v.relative_to(root.parent)):sha(v) for v in items}

import sys,reader as rd,mechanical as mech,joint
from concurrent.futures import ProcessPoolExecutor
def worker(item):
    p,a=item
    info=rd.setup(*(u*p['impulse'] for u in mech.acquisition()[7:9]))
    mask=info['mask'];t=a['clean'].astype(float)
    def frf(x):return np.stack([rd.conform(c,info) for c in x])
    T=frf(t);rec=[];chains=[];matches=[]
    def assess(y,n,rep,method):
        h=frf(y);H=h[:,mask]
        row=dict(id=p['id'],st=p['stratum'],order=p['order'],spectrum=n,rep=rep,method=method,
          mse=np.mean((y-t)**2),frf=mech.relative(H,T[:,mask]),
          snr=20*np.log10(np.linalg.norm(t)/np.linalg.norm(y-t)),nmse=np.sum((y-t)**2)/np.sum(t*t),
          active=int(a['active']),sigma=a['sd'])
        def score(q,rule):
            single=rule=='SISO'
            assert all(np.isfinite([c['fd'],c['score'],c['alpha']]).all() for c in q)
            z,links,goals,use=rd.score_modes(p,q,mask,'full',rd.HISTORICAL_CUT)
            z.update(f1=2*z['hits']/(z['n_eligible']+z['reported']),
                targets='|'.join(map(str,sorted(k for k,_ in links))),nullwin=int(z['extra_near_removed']>0))
            m=0
            for i,j in links:
                mac=None
                if not single:
                    v=q[j]['shape_re']+1j*q[j]['shape_im'];u=np.asarray(p['shape'][i])
                    mac=float(abs(np.vdot(u,v))**2/max(np.vdot(u,u)*np.vdot(v,v).real,1e-250))
                    assert 0<=mac<=1+1.e-10
                    m+=int(mac>=.8)
                matches.append(dict(row,rule=rule,mode=i,chain=j,mac=mac,df=abs(q[j]['fd']-p['fd_hz'][i]),
                    dzpp=100*abs(q[j]['zeta']-p['zeta'][i])))
            if not single:z.update(mac80=m,shape_f1=2*m/(z['n_eligible']+z['reported']))
            rec.append(dict(row,rule=rule,**z))
            chains.append(dict(row,rule=rule,q=q,selected=use,pairs=links))
        W=joint.weights(info,np.ones(H.shape))
        assert np.allclose(W,info['w'][None,:])
        score(joint.detect(H,W,info),'R00')
    for (n,method),v in a['waves'].items():assess(v.astype(float),n,a.get('rep',0),method)
    return rec,chains,matches


def assess_all(d,data,save_chains=False):
    rec=[];ma=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(part,chains,mat) in enumerate(pool.map(worker,data)):
            rec.extend(part);ma.extend(mat)
            if save_chains:
                with gzip.open(d/'chains.jsonl.gz','at') as fh:
                    for c in chains:fh.write(json.dumps(c,allow_nan=False,default=lambda a:a.tolist())+'\n')
            if i%8==7:print('assessed',i+1,len(rec),flush=True)
    tab(d/'records.csv',rec);tab(d/'matched.csv',ma)
    return rec

def init():
    import torch,train
    from teacher_p import load_model
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(273001)
    net=load_model('cpu')
    assert train.weight_hash(net)==TEACHER and not net.training
    assert sha(archive/'joint.py')=='07d9a47f399849b08feed7c3d5c98201e30ed13781efebbfb00053c704025e2e'
    return net

def noise_domain(s):
    from teacher_p.model import SIGMA_MIN,SIGMA_MAX
    return (s.astype('f4')>=SIGMA_MIN)&(s.astype('f4')<=SIGMA_MAX)

def load_shard(tag):
    a=archive/'artifacts'/tag;b=prevroot/'artifacts'/tag
    for h in (a,b):
        assert read(h.parent/'summary'/'OK.json')['inputs'][tag]==sha(h/'OK.json')
        verify(h)
    assert read(b/'OK.json')['reference']==sha(a/'OK.json')
    ps=read(a/'parents.json')[:32]
    with np.load(a/'waves.npz') as f,np.load(b/'predictions.npz') as g:
        ix=g['offsets']
        assert np.array_equal(ix,f['offsets'][:33]) and ix[-1]==88
        assert [p['id'] for p in ps]==g['ids'].tolist()==f['ids'][:32].tolist()
        x=f['clean'][:ix[-1]].astype(float)
        sig=g['sigma']
        assert len(sig)==32
        data={k:g[k] for k in ['D0raw','L0raw','D0P1','L0P1']}
        k={l:f[l+'k'] for l in 'DL'}
        assert all(sha_bytes(x[i:j].astype('<f4'))==p['clean'] for i,j,p in zip(ix,ix[1:],ps))
    hashes={str(h.relative_to(root.parent)):sha(h/'OK.json') for h in (a,b)}
    return x,ps,ix,np.repeat(sig,np.diff(ix)),data,k,hashes

def sha_bytes(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
