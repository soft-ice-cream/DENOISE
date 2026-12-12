"""Shared sealed assets for frozen low-noise Score and moment diagnosis."""
from __future__ import annotations
import importlib.util,sys,time,json
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
PREV=ROOT/'diagnostics/frozen_prior_mixture_followup'
OLD=ROOT/'diagnostics/reference_impulse_campaign_v2'
def module(p,name):
 spec=importlib.util.spec_from_file_location(name,p);x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x);return x

sys.path.insert(0,str(OLD))
K=module(PREV/'common.py','mixture_followup_common')
C=K.C
R=C.R
N=2048;FS=512;TAU=.05;JREF=C.JREF;SCALE=K.SCALE
LABELS=K.REF_LABELS
def check():
 K.verify_source();assert C.read(PREV/'PANEL_STATUS.json')['state']=='formal_complete'
 m=C.read(PREV/'POSTERIOR_PANEL_MANIFEST.json');assert len(m['records'])==64 and m['mixture_weights']=={'local':.5,'global':.5}
 assert K.sha(PREV/'PANEL_INPUTS.npz')==m['panel_inputs_sha256']
 assert K.sha(PREV/'BRIDGE_TRUTHS_AND_PROVENANCE.npz')==m['bridge_truths_sha256']
 assert K.sha(PREV/'FROZEN_PRIOR_FULL_MIXTURE_DIAGNOSTIC_REPORT.md')
 return m

def write(p,z):K.write_json(p,z)
def save(p,**kw):return K.write_npz(p,**kw)
def csv(p,rows):K.write_csv(p,rows)
def readcsv(p):return K.read_csv(p)
def sha(p):return K.sha(p)
def rng(root,purpose,*keys):return np.random.default_rng(np.random.SeedSequence([root,purpose,*keys]))

def ledger():
 p=D/'COMPUTE_ACCOUNTING.json'
 if not p.exists():
  write(p,{'start_time':time.time(),'new_training':0,'new_SDE_paths':0,'new_modal_fits':0,'new_physical_FRF_observations':0,'new_direct_score_forwards':0,'direct_score_cap':18432,'old_endpoint_probe_forwards':0,'endpoint_probe_cap':1024,'new_D_forwards':0,'new_D_cap':128,'total_forward_cap':20000})
 return C.read(p)

def account(field,count):
 a=ledger();a[field]+=count
 assert a['new_direct_score_forwards']<=a['direct_score_cap']
 assert a['old_endpoint_probe_forwards']<=a['endpoint_probe_cap']
 assert a['new_D_forwards']<=a['new_D_cap']
 assert a['new_direct_score_forwards']+a['old_endpoint_probe_forwards']+a['new_D_forwards']<=a['total_forward_cap']
 write(D/'COMPUTE_ACCOUNTING.json',a)
 return a
