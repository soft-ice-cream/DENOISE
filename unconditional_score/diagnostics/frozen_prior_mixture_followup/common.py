"""Read-only source access and atomic outputs for the frozen-mixture follow-up."""
from __future__ import annotations
import csv, hashlib, importlib.util, json, os, sys, time, uuid
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
OLD=ROOT/'diagnostics/reference_impulse_campaign_v2'
sys.path.insert(0,str(OLD))
import campaign as C

def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path)
 out=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(out)
 return out

E=module(OLD/'evaluate.py','frozen_campaign_evaluate')
O=module(OLD/'posterior.py','frozen_campaign_posterior')

SEED=731262113
N=2048
TAU=.05
JREF=C.JREF
SCALE=C.read(OLD/'CAMPAIGN_PROTOCOL.json')['scale_v2']
REF_LABELS=('R0_REF_10000','R1_REF_10000')
ALL_LABELS=('RAW','R0_CONT_4000','R0_REF_4000','R0_CONT_10000','R0_REF_10000','R1_CONT_10000','R1_REF_10000')
REPORT_SHA='17a4dd0e44f47283de15a1d9b06032a40a3ee8dc6002082c676676136568694c'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def rng(purpose,*identity):
 return np.random.default_rng(np.random.SeedSequence([SEED,purpose,*identity]))

def write_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 t=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
 try:
  for attempt in range(5):
   try:os.replace(t,path);return
   except OSError as exc:
    if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33) or attempt==4:raise
    time.sleep(.05*(2**attempt))
 finally:
  if t.exists():t.unlink()

def write_npz(path,**values):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 t=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**values)
 try:
  for attempt in range(5):
   try:os.replace(t,path);return sha(path)
   except OSError as exc:
    if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33) or attempt==4:raise
    time.sleep(.05*(2**attempt))
 finally:
  if t.exists():t.unlink()

def read_csv(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows):
 rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:raise ValueError('empty CSV '+str(path))
 fields=list(dict.fromkeys(k for row in rows for k in row))
 t=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  with t.open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
  for attempt in range(5):
   try:os.replace(t,path);return
   except OSError as exc:
    if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33) or attempt==4:raise
    time.sleep(.05*(2**attempt))
 finally:
  if t.exists():t.unlink()

def verify_source():
 assert sha(OLD/'REFERENCE_PRIOR_CAMPAIGN_REPORT.md')==REPORT_SHA
 seals=C.read(OLD/'SEALED_DATA_MANIFEST.json')['sha256']
 for k,n in [('P_REF_TEST','P_REF_TEST.npz'),('P_RAND_TEST','P_RAND_TEST.npz'),('FRF','FRF_STRUCTURES_OBSERVATIONS_AND_FUSIONS.npz')]:
  assert sha(OLD/n)==seals[k],n
 ident=E.identity();assert ident['groups']['ALIGN_R0']['REFERENCE_J']['step']==10000
 assert ident['groups']['ALIGN_R1']['REFERENCE_J']['step']==10000
 assert C.read(OLD/'POSTERIOR_MODULE_ELIGIBILITY.json')['state']=='formal_complete'
 return {'source_report_sha256':REPORT_SHA,'sealed_data_sha256':seals,'final_checkpoint':{g:ident['groups'][g]['REFERENCE_J'] for g in ('ALIGN_R0','ALIGN_R1')},'modal_evaluator_sha256':ident['source']['modal_evaluator_sha256'],'scale_v2':SCALE,'J_ref':JREF}

def start_clock():
 p=D/'COMPUTE_ACCOUNTING.json'
 if p.exists():return C.read(p)
 a={'start_time':time.time(),'wall_cap_seconds':10800,'report_reserve_seconds':600,'new_training_steps':0,'new_structures':0,'new_observations':0,'new_modal_fits':0,'grid_extra_score_forwards':0,'grid_extra_cap':98304,'main_new_score_forwards':0,'main_new_cap':4194304,'endpoint_D_forwards':0,'endpoint_D_cap':8192,'D_z_forwards':0,'D_z_cap':128,'completed_global_observations':0}
 write_json(p,a);return a

def budget(update=None):
 a=C.read(D/'COMPUTE_ACCOUNTING.json')
 if update:
  for k,v in update.items():a[k]+=v
  assert a['grid_extra_score_forwards']<=a['grid_extra_cap']
  assert a['main_new_score_forwards']<=a['main_new_cap']
  assert a['endpoint_D_forwards']<=a['endpoint_D_cap']
  assert a['D_z_forwards']<=a['D_z_cap']
  assert time.time()-a['start_time']<a['wall_cap_seconds']-a['report_reserve_seconds']
  write_json(D/'COMPUTE_ACCOUNTING.json',a)
 return a
