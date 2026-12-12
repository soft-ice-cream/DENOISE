"""CPU-only analysis utilities: deliberately no torch/model/sampler imports."""
import ast,os,sys,json,math,time,uuid,errno,hashlib,datetime,csv
from pathlib import Path
from typing import Any
import numpy as np
D=Path(__file__).resolve().parent;RUN=D.parent;P=RUN.parents[1]
STAGE=P/'experiments/continuous_modal_broad_v1_controlled'
STRESS=P/'diagnostics/frozen_prior_mismatch_stress_v1';OLD=P/'diagnostics/observation_reverse_sde_multirecord_v1';BENCH=P/'diagnostics/random_modal_gaussian_mixture'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def ah(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes());return h.hexdigest()
def extract(path,names,env):
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names or isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env
extract(P/'train_score.py',['write_json'],globals())
def write(name,obj):write_json(D/name,obj)
def archive(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    for j in range(5):
        try:os.replace(tmp,path);return
        except OSError as exc:
            if j==4 or getattr(exc,'winerror',None) not in (5,32,33):raise
            time.sleep(.05*2**j)
def csvout(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
env=extract(STRESS/'common.py',['mechanical','MECH_NAMES'],{'np':np});mechanical,MECH_NAMES=env['mechanical'],env['MECH_NAMES']
def axes_names():
    z=np.load(RUN/'test_functions.npz');axes=np.concatenate([np.eye(256)[z['coordinates']],z['directions']])
    names=[f'coordinate_{j}' for j in z['coordinates']]+[f'random_projection_{j}' for j in range(8)]+['energy_per_point','negative_log_likelihood']+MECH_NAMES
    return axes,names
def quantities(x,y,axes):
    x=np.asarray(x,dtype=np.float64);return np.concatenate([x@axes.T,np.mean(x*x,axis=-1)[...,None],(np.sum((x-y)**2,axis=-1)/.02)[...,None],mechanical(x)],axis=-1)
def name_indices(names,requested):
    if len(names)!=len(set(names)):raise ValueError('Duplicate function names')
    missing=set(requested)-set(names)
    if missing:raise KeyError('Missing named quantities: '+repr(missing))
    return [names.index(n) for n in requested]
def verify_sources():
    for path,h in read(D/'PROTECTED_BEFORE.json')['files'].items():
        if sha(path)!=h:raise ValueError('Protected asset changed: '+path)
