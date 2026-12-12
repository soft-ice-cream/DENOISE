"""Frozen paired DSM/FM experiment. Phases: seal, math, train-pair, score, report."""
from __future__ import annotations
import argparse,copy,csv,hashlib,json,math,os,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

D=Path(__file__).resolve().parent;ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'diagnostics/unconditional_segmented_marginal_v1'))
import segmented as S
import train_score as core
C=S.C;M=C.M;N=2048;CFG=M.B.P.MODELCFG
SOURCE=C.CK;SOURCE_SHA=C.SHA;EMA_SHA=C.EMA_SHA
SEED=731270101;SIGMAS=(.003,.005,.01,.025,.05,.0931541,.1,.3,1.)
ARMS=('DSM_MATCHED','FM_MATCHED')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def write(path,obj):
 p=D/path;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,p)
def read(path):return json.loads((D/path).read_text(encoding='utf8'))
def csvout(path,rows):
 if not rows:return
 p=D/path;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 os.replace(tmp,p)
def logrow(path,row):
 p=D/path;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
_backend_initialized=False
def backend():
 global _backend_initialized
 if not _backend_initialized:
  torch.set_num_threads(1);torch.set_num_interop_threads(1);_backend_initialized=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU unavailable; no long CPU training')
 return {'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'memory_total':torch.cuda.get_device_properties(0).total_memory,
  'precision':'FP32; no autocast; TF32 off; MATH attention'}
def rng(seed,purpose):return np.random.default_rng(np.random.SeedSequence([SEED,seed,purpose]))
def stream(seed):
 z=M.Stream();z.r=rng(seed,20);z.s=rng(seed,21);z.e=rng(seed,22);z.updates=0;return z
def model(arm,seed):
 torch.manual_seed(int(np.random.SeedSequence([SEED,seed,10]).generate_state(1)[0]))
 if arm=='DSM_MATCHED':n=core.PreconditionedScore(CFG,1.)
 elif arm=='FM_MATCHED':n=core.WaveUNet(CFG)
 else:raise ValueError(arm)
 return n
def q_model(n,arm,u,sigma):
 if arm=='DSM_MATCHED':
  f=n.raw(u,sigma);a=sigma[:,None,None].square()+1
  return -sigma[:,None,None]*u/a+f/a.sqrt()
 t=1/(1+sigma);z=t[:,None,None]*u;v=n(z,sigma)
 return t[:,None,None]*(v-u)
def loss_model(n,arm,x,sigma,eps,u):
 if arm=='DSM_MATCHED':
  a=sigma[:,None,None].square()+1;f=n.raw(u,sigma)
  target=(sigma[:,None,None]*x-eps)/a.sqrt()
  return ((f-target).square()/a).mean()
 t=1/(1+sigma);z=t[:,None,None]*u;v=n(z,sigma);target=x-eps
 return (t[:,None,None].square()*(v-target).square()).mean()
def seal():
 assert not (D/'PROTOCOL.json').exists(),'directory already sealed'
 assert sha(SOURCE)==SOURCE_SHA and C.source()['step']==20000
 assert M.B.B.L.R.parameter_hash(C.source()['ema'])==EMA_SHA
 assert abs(float(M.SCALE)-.4650187711726629)<1e-14
 devx,devb,devt=S.clean(128,601);testx,testb,testt=S.clean(512,602);obsx,obsb,obst=S.clean(32,603)
 de=rng(0,611).standard_normal((128,2,N),dtype=np.float32)
 te=rng(0,612).standard_normal((512,2,N),dtype=np.float32)
 oe=rng(0,613).standard_normal((32,N),dtype=np.float32)
 assert np.all(devx[:,0]==0) and np.all(testx[:,0]==0)
 assert np.all(devb[:64]=='local') and np.all(testb[:256]=='local')
 np.savez_compressed(D/'DEV_PANEL.npz',x=devx,branch=devb,truth_json=devt,epsilon_pair=de)
 np.savez_compressed(D/'TEST_PANEL.npz',x=testx,branch=testb,truth_json=testt,epsilon_pair=te)
 np.savez_compressed(D/'OBS_PANEL.npz',x=obsx,branch=obsb,truth_json=obst,epsilon=oe)
 code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'train_score.py',ROOT/'diagnostics/fixed_mechanical_metric_dsm_v1/metric_common.py',ROOT/'diagnostics/unconditional_segmented_marginal_v1/segmented.py']}
 protocol={'state':'sealed','source_checkpoint_sha256':SOURCE_SHA,'source_EMA_sha256':EMA_SHA,'scale':float(M.SCALE),
  'distribution':'pure mechanical ideal impulse JREF*h(theta), local/global 1/2, N2048 fs512',
  'generator':'metric_common.Stream original continuous local/global law; log-uniform sigma [.003,1]',
  'model':CFG,'sigma_data':1.,'train_seeds':[0,1],'root_seed':SEED,'stream_purposes':{'clean_theta_Q':20,'sigma':21,'epsilon':22,'model_init':10},
  'arms':list(ARMS),'matched_train':{'updates_each_seed_arm':8000,'total_update_cap':32000,'batch':8,'micro':2,
   'lr':1e-4,'warmup':100,'betas':[.9,.999],'adam_eps':1e-8,'weight_decay':0,'clip_grad':1.,'EMA_lerp':.005,
   'save_steps':[0,2000,4000,8000],'same_paired_stream':True},
  'matched_loss':'DSM mean((F-(sigma*x-eps)/sqrt(1+sigma²))²/(1+sigma²)); FM mean(t²*(v-(x-eps))²); both equal scaled score DSM risk',
  'FM_matched':'z=t*u, t=1/(1+sigma); WaveUNet(z,sigma) predicts v; q=t*(v-u)',
  'evaluation':{'sigmas':SIGMAS,'dev_parent':128,'test_parent':512,'eps_pairs_per_parent':2,'antithetic':True,
   'primary':'sigma .003 interior q+epsilon risk and B; matched parent bootstrap2000, local/global stratified, Bonferroni2',
   'test_never_selects_checkpoint':True},
  'panels_sha256':{k:sha(D/f'{k}_PANEL.npz') for k in ('DEV','TEST','OBS')},
  'full_generation':{'FM_FULL_and_DSM_WIDE_update_cap':16000,'state':'pending_stage1'},
  'total_training_update_cap':48000,'code_sha256':code,'no_old_weight_initialization':True}
 write('PROTOCOL.json',protocol)
 write('MODEL_AND_DATA_IDENTITIES.json',{'source_checkpoint':str(SOURCE),'source_sha256':SOURCE_SHA,'source_ema_sha256':EMA_SHA,
  'scale':float(M.SCALE),'code_sha256':code,'panels_sha256':protocol['panels_sha256']})
 write('COMPUTE_ACCOUNTING.json',{'state':'sealed','training_updates':0,'training_update_cap':48000,'training_clean_instances':0,
  'dev_forward_equivalents':0,'test_forward_equivalents':0,'path_forward_equivalents':0,'gpu_train_seconds':0.,'peak_gpu_bytes':0,
  'not_run':['matched_training','score_test','marginal','posterior','FM_FULL','DSM_WIDE']})
 print(json.dumps({'sealed':True,'source_sha256':SOURCE_SHA,'panel_sha256':protocol['panels_sha256']}),flush=True)
def mathcheck():
 assert (D/'PROTOCOL.json').exists() and not (D/'EQUIVALENCE_TESTS.json').exists()
 hw=backend();rg=np.random.default_rng(731270199);x=rg.standard_normal((8,N)).astype(np.float32);e=rg.standard_normal((8,N)).astype(np.float32)
 sigs=(.003,.01,.05,.1,.3,1.,2.3);records=[]
 for sigma in sigs:
  s=np.float32(sigma);u=(x+s*e).astype(np.float32);t=np.float32(1/(1+sigma));z=t*u;label=x-e
  qlabel=t*label-z
  vpred=rg.standard_normal((8,N)).astype(np.float32);q=t*(vpred-u)
  Ld=np.mean((q+e)**2,axis=1);Lf=np.mean((t*t)*(vpred-label)**2,axis=1)
  records.append({'sigma':sigma,'q_label_plus_eps_max_abs':float(np.max(abs(qlabel+e))),
   'q_residual_identity_max_abs':float(np.max(abs((q+e)-t*(vpred-label)))),
   'loss_max_abs':float(np.max(abs(Ld-Lf)))})
 torch.manual_seed(10);net=model('FM_MATCHED',0).cuda();inp=torch.as_tensor(x[:2,None],device='cuda');tt=torch.tensor([.003,1.],device='cuda');ez=torch.as_tensor(e[:2,None],device='cuda');u=inp+tt[:,None,None]*ez
 with sdpa_kernel(SDPBackend.MATH):
  loss=loss_model(net,'FM_MATCHED',inp,tt,ez,u);loss.backward()
 grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf')))
 assert np.isfinite(grad) and grad>0
 # EDM algebra with non-unit sd, independent of train instance.
 al=[]
 for sd in (.7,1.,2.3):
  for sigma in sigs:
   a=sigma*sigma+sd*sd;f=rg.standard_normal((8,N));u64=x.astype(np.float64)
   d=sd*sd/a*u64+sigma*sd/math.sqrt(a)*f
   score=-u64/a+sd/(sigma*math.sqrt(a))*f
   q=-sigma*u64/a+sd/math.sqrt(a)*f
   al.append(float(np.max(abs(d-(u64+sigma*q)))));al.append(float(np.max(abs(q-sigma*score))))
 assert max(v['loss_max_abs'] for v in records)<3e-6 and max(v['q_label_plus_eps_max_abs'] for v in records)<3e-6
 write('EQUIVALENCE_TESTS.json',{'passed':True,'sigmas':records,'EDM_nonunit_sigma_data_max_abs':max(al),'gradient_norm':grad,'hardware':hw,
  'same_sample_loss':'all coordinate q DSM risk and t² FM velocity loss'});print(json.dumps({'math_passed':True,'max_loss_diff':max(v['loss_max_abs'] for v in records),'FM_grad':grad}),flush=True)
def ckpath(arm,seed,step):return D/'CHECKPOINTS'/f'{arm}_seed{seed}_step{step:05d}.pt'
def train_one(arm,seed):
 assert read('EQUIVALENCE_TESTS.json')['passed'];hw=backend();out=D/'TRAIN'/f'{arm}_seed{seed}';out.mkdir(parents=True,exist_ok=True)
 net=model(arm,seed).cuda();ema=copy.deepcopy(net).eval().requires_grad_(False)
 opt=torch.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0)
 st=stream(seed);status=out/'status.json';step=0;elapsed=0.
 if status.exists():
  z=json.loads(status.read_text());assert z['state'] in ('running','resource_limited')
  p=Path(z['checkpoint']);assert sha(p)==z['checkpoint_sha256']
  ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['arm']==arm and ck['seed']==seed and ck['protocol_sha256']==sha(D/'PROTOCOL.json')
  net.load_state_dict(ck['model'],strict=True);ema.load_state_dict(ck['ema'],strict=True);opt.load_state_dict(ck['optimizer']);st.load(ck['stream'])
  torch.set_rng_state(ck['torch_cpu_rng']);torch.cuda.set_rng_state_all(ck['torch_cuda_rng']);step=ck['step'];elapsed=ck['elapsed_seconds']
 else:
  assert not any(D.glob(f'CHECKPOINTS/{arm}_seed{seed}_*.pt'))
 torch.cuda.reset_peak_memory_stats();t0=time.perf_counter();last_account_time=t0
 def checkpoint(k,state):
  p=ckpath(arm,seed,k)
  obj={'arm':arm,'seed':seed,'step':k,'seen':k*8,'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),
   'stream':st.state_dict(),'torch_cpu_rng':torch.get_rng_state(),'torch_cuda_rng':torch.cuda.get_rng_state_all(),
   'protocol_sha256':sha(D/'PROTOCOL.json'),'elapsed_seconds':elapsed+time.perf_counter()-t0,'state':state}
  digest=M.B.atomic_torch(p,obj);check=torch.load(p,map_location='cpu',weights_only=False)
  assert check['step']==check['stream']['updates']==k and all(torch.isfinite(v).all() for v in check['model'].values() if torch.is_floating_point(v))
  if k:assert len(check['optimizer']['state'])==len(list(net.parameters())) and all(int(v['step'])==k for v in check['optimizer']['state'].values())
  write(status.relative_to(D),{'state':state,'step':k,'seen':k*8,'checkpoint':str(p),'checkpoint_sha256':digest,'time':time.time(),'pid':os.getpid()})
  return digest
 if step==0:checkpoint(0,'running')
 try:
  with sdpa_kernel(SDPBackend.MATH):
   for k in range(step+1,8001):
    x,s,e,u,_=st.draw();assert st.updates==k
    net.train();opt.zero_grad(set_to_none=True);lr=1e-4*min(1.,k/100)
    for g in opt.param_groups:g['lr']=lr
    ll=[]
    for j in range(0,8,2):
     xx=torch.as_tensor(x[j:j+2,None],device='cuda');ss=torch.as_tensor(s[j:j+2],device='cuda');ee=torch.as_tensor(e[j:j+2,None],device='cuda');uu=torch.as_tensor(u[j:j+2,None],device='cuda')
     loss=loss_model(net,arm,xx,ss,ee,uu)
     if not bool(torch.isfinite(loss)):raise FloatingPointError(f'nonfinite loss step {k}')
     (loss/4).backward();ll.append(float(loss))
    grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
    if not math.isfinite(grad):raise FloatingPointError(f'nonfinite grad step {k}')
    opt.step()
    with torch.no_grad():
     for a,p in zip(ema.parameters(),net.parameters()):a.lerp_(p,.005)
    if k<=2 or k%100==0:
     logrow(f'TRAIN/{arm}_seed{seed}/train.jsonl',{'step':k,'seen':k*8,'loss_q_equivalent':float(np.mean(ll)),'grad_preclip':grad,'lr':lr,
      'input_sha256':arrsha(u),'sigma_sha256':arrsha(s),'elapsed_seconds':elapsed+time.perf_counter()-t0})
    if k%500==0 or k==8000:
     digest=checkpoint(k,'completed' if k==8000 else 'running')
     account=read('COMPUTE_ACCOUNTING.json');account['training_updates']+=500
     account['training_clean_instances']+=4000;account['gpu_train_seconds']+=time.perf_counter()-last_account_time
     account['peak_gpu_bytes']=max(account['peak_gpu_bytes'],torch.cuda.max_memory_allocated())
     assert account['training_updates']<=32000
     write('COMPUTE_ACCOUNTING.json',account)
     last_account_time=time.perf_counter()
     print(json.dumps({'arm':arm,'seed':seed,'step':k,'elapsed':round(elapsed+time.perf_counter()-t0,1),'checkpoint_sha256':digest}),flush=True)
  return
 except Exception as exc:
  write(f'TRAIN/{arm}_seed{seed}/error.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),'last_healthy_status':json.loads(status.read_text()),'time':time.time()})
  raise
def train_pair(seed):
 for arm in ARMS:
  status=D/'TRAIN'/f'{arm}_seed{seed}'/'status.json'
  if status.exists() and json.loads(status.read_text())['state']=='completed':
   z=json.loads(status.read_text());p=Path(z['checkpoint'])
   assert z['step']==8000 and z['seen']==64000 and sha(p)==z['checkpoint_sha256']
   ck=torch.load(p,map_location='cpu',weights_only=False)
   assert ck['arm']==arm and ck['seed']==seed and ck['step']==8000 and ck['state']=='completed' and ck['protocol_sha256']==sha(D/'PROTOCOL.json')
   print(json.dumps({'arm':arm,'seed':seed,'already_completed':True,'checkpoint_sha256':z['checkpoint_sha256']}),flush=True)
  else:train_one(arm,seed)
 for k in (1,2,*range(100,8001,100)):
  h=[]
  for arm in ARMS:
   p=D/'TRAIN'/f'{arm}_seed{seed}'/'train.jsonl';r=[json.loads(s) for s in p.read_text().splitlines() if s]
   row=next((x for x in reversed(r) if x['step']==k),None)
   if row:h.append(row['input_sha256'])
  assert len(h)==2 and h[0]==h[1],(seed,k)
 write(f'TRAIN/seed{seed}_pair_check.json',{'state':'passed','steps_with_paired_input_hash':82,'terminal_step':8000})
def main():
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=('seal','math','train-pair'));q.add_argument('--seed',type=int,choices=(0,1));a=q.parse_args()
 if a.phase=='seal':seal()
 elif a.phase=='math':mathcheck()
 else:
  if a.seed is None:raise ValueError('--seed 0 or 1 required')
  train_pair(a.seed)
if __name__=='__main__':main()
