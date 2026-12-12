import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,json,math,time,copy,ast,hashlib,traceback,importlib.util
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
D=Path(__file__).resolve().parent;P=D.parents[1]
sys.path.insert(0,str(P/'diagnostics/modal_mixture_dsm_pilot'))
from pilot_common import core,sha,read,write,atomic_checkpoint,exclusive,state_hash,same_state,finite_state,rng_state,restore_rng
# All trial modules are loaded by absolute file path, never by a colliding legacy name.
def module(name,path=None):
 path=D/(name+'.py') if path is None else Path(path);spec=importlib.util.spec_from_file_location('rb_trial_'+name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
utils=module('frozen_functions',P/'diagnostics/broad_modal_v1_posterior_ab/analysis_repair_v1/common.py')
archive,ah,quantities,axes_names=utils.archive,utils.ah,utils.quantities,utils.axes_names
SOURCE=P/'diagnostics/u_budget_posterior_comparison_v1'
EXPECTED='d82ea862cd3c62d3d112cd7c6bf5c2f379ce7fb6f9e87874eca55030faf5a23a'
ORIGINAL=np.array([.003,.01,.03,.1,.3,1.,3.,10.]);SIGMAS=np.sort(np.r_[ORIGINAL,np.sqrt(ORIGINAL[:-1]*ORIGINAL[1:])]).tolist()
def save(name,obj):write(D/name,obj)
def load_laws():
 env={'np':np,'torch':torch,'copy':copy,'math':math,'core':core,'read':read,'PROB':np.array([.1875,.375,.1875,.125,.0625,.0625]),'array_hash':lambda *xs:hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in xs)).hexdigest()}
 def take(path,names):
  for node in ast.parse(path.read_text(encoding='utf-8')).body:
   if isinstance(node,ast.ClassDef) and node.name in names:exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
 take(P/'experiments/continuous_modal_local_v1/data_continuous.py',['Law']);env['LocalLaw']=env['Law'];take(P/'experiments/continuous_modal_broad_v1_controlled/data_law.py',['GlobalLaw','Streams']);return env
LAWS=load_laws()
def verify():
 for p,h in read(D/'SOURCE_IDENTITY.json')['protected_files'].items():assert sha(p)==h,p
def cfg():return read(D/'config.json')
def net_from(weights,device='cuda'):
 c=cfg();n=core.PreconditionedScore(c,c['meta']['sigma_data']).to(device).eval();n.load_state_dict(weights,strict=True);assert finite_state(n.state_dict());return n
def source_weights():
 src=read(D/'SOURCE_IDENTITY.json');assert sha(src['frozen_package'])==src['package_sha256'];ck=torch.load(src['frozen_package'],map_location='cpu',weights_only=False);assert state_hash(ck['ema'])==EXPECTED;return ck['ema']
def setting():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(False);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
 assert torch.cuda.is_available(),'No local GPU; stop, no CPU formal training fallback'
def charge(kind,n=1):
 counts=read(D/'COMPUTE_ACCOUNTING.json') if (D/'COMPUTE_ACCOUNTING.json').exists() else {}
 caps={'optimizer_STD':10000,'optimizer_RB':10000,'posterior_path_record_forwards':16777216}
 value=counts.get(kind,0)+n
 if kind in caps and value>caps[kind]:raise RuntimeError('Hard consumed budget exhausted: '+kind)
 counts[kind]=value;save('COMPUTE_ACCOUNTING.json',counts)
def failed(name,exc):
 original={'phase':name,'error':repr(exc),'traceback':traceback.format_exc(),'time':time.time(),'automatic_restart':False}
 try:save('ERROR_'+name+'.json',original)
 except Exception as secondary:print(json.dumps({'original':original,'diagnostic_write_failure':repr(secondary)}),file=sys.stderr,flush=True)
def dataset(purpose):
 dm=read(D/'DATA_MANIFEST.json')[purpose];assert sha(dm['path'])==dm['sha256'];return dict(np.load(dm['path']))
def csvwrite(name,rows):
 import csv
 with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows([{k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows])
def table(headers,rows):
 fmt=lambda x:'null' if x is None else f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
 return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(fmt(x) for x in r)+'|' for r in rows])
def ci(x,idx):
 x=np.asarray(x,float);lo,hi=np.quantile(x[idx].mean(1),[.025,.975]);return {'mean':float(x.mean()),'low':float(lo),'high':float(hi)}
def cs(v):return f"{v['mean']:.7g} [{v['low']:.7g}, {v['high']:.7g}]"
