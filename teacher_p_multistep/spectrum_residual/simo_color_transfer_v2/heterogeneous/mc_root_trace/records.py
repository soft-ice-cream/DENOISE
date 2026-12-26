from pathlib import Path
import hashlib,json,os,time
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment as hungarian
B=Path(__file__).resolve().parent
A=B.parent/'mc_chain_audit'
P=B.parent/'mc_pole_support'
D=B/'results'
def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def blob(f):
    b=f.read_bytes()
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
cfg=read(B/'INPUTS.json')
def csv(d,n):return pd.read_csv(d/(n+'.csv.gz'),low_memory=False)
def save(name,x,small=False):
    d=D/(name+('.csv' if small else '.csv.gz'))
    assert not d.exists()
    pd.DataFrame(x).to_csv(d,index=False,float_format='%.16g',compression=None if small else dict(method='gzip',mtime=0,compresslevel=4))
def put(f,data):
    assert not f.exists()
    f.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n')
def pair(a,b,lim):
    df=abs(np.subtract.outer(a,b))
    return {i:j for i,j in zip(*hungarian(np.where(df<=lim,df,1e6))) if df[i,j]<=lim}
def inputs():
    assert blob(B/'PLAN.md')==cfg['plan_blob']
    info=[];keys=[];dims=[]
    for d in [A,P]:
        f=d/'MANIFEST.json'
        assert blob(f)==cfg[d.name]
        m=read(f)
        info.append(dict(file=str(f.relative_to(B.parent)),sha=sha(f)))
        for part,b in m['blocks'].items():
            root=d/'artifacts'/part
            file=root/'OK.json';s=read(file)
            assert sha(file)==(b['sha256'] if d==A else b)
            assert not s['updates']
            for key,h in s['files'].items():assert sha(root/key)==h,key
            if d==A:
                for key,h in s['code'].items():assert sha(d/key)==h,key
            elif part in cfg['parts']:
                for f in sorted(root.glob('*/ledger.json')):
                    v=read(f);uid=v['uid'];pn=part[0]
                    assert str(uid)==f.parent.name and v['panel']==pn
                    r=A/'artifacts'/part/str(uid)
                    assert (r/'roots.npz').exists()
                    keys.append(dict(part=part,uid=uid,site=v['site'],cluster=v['cluster']))
                    with np.load(r/'roots.npz') as t,np.load(f.parent/'complex.npz') as u:
                        assert len(t.files)==len(set(t.files)) and len(u.files)==len(set(u.files))
                        cross=[k for k in u.files if '@' in k]
                        dims.append(dict(part=part,uid=uid,roots=len(t.files),vectors=len(u.files),cross=len(cross),
                            root_keys=sha(r/'roots.npz'),vector_keys=sha(f.parent/'complex.npz')))
                        assert not cross,'Check unexpected cross-fit vectors before proceeding'
        if d==A:
            for k,h in m['tables'].items():assert sha(d/'summary'/k)==h
    assert len(keys)==118 and len({(x['part'][0],x['uid']) for x in keys})==118
    save('objects',keys,True);save('inventory',dims,True);save('sources',info,True)
    print('::notice::Checked both ledgers, all hashes and 118 paired objects',flush=True)
    return keys
