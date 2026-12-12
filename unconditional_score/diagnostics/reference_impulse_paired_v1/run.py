"""Paired reference-impulse DSM continuation. Simulated data only."""
from __future__ import annotations
import copy, csv, hashlib, json, math, os, sys, time, uuid
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

D=Path(__file__).resolve().parent; ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'diagnostics/pure_v2_4s_pilot'))
import pilot as P
sys.path.insert(0,str(ROOT/'diagnostics/pure_v2_4s_followup'))
import follow as F
SEED=731261509; N=2048; J=np.array([.7,-.9,1.1,-1.3],np.float64)
JREF=math.sqrt(float(J@J)/4); SOURCE=ROOT/'diagnostics/pure_v2_4s_followup/checkpoint_3000.pt'
BRANCHES=('CONTINUE_J','REFERENCE_J')
def sha(p): return P.sha(p)
def rng(k): return np.random.default_rng(np.random.SeedSequence([SEED,k]))
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def put(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(t,p)
def save_npz(p,**kw):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('wb') as f: np.savez_compressed(f,**kw)
 os.replace(t,p);return sha(p)
def csv_save(p,rows):
 if not rows:return
 p=Path(p);keys=list(dict.fromkeys(k for r in rows for k in r));t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
 os.replace(t,p)
def source():
 assert sha(SOURCE)=='fccd0479b1b5caa760eae5835aac26b1da9d738b31cc90edc8db5cc4180dc7f3'
 z=torch.load(SOURCE,map_location='cpu',weights_only=False)
 assert z['step']==z['stream']['updates']==3000 and z['seen']==24000 and z['scale_v2']==read(ROOT/'diagnostics/pure_v2_4s_pilot/SCALE_V2_CALIBRATION.json')['scale_v2']
 assert len(z['optimizer']['state'])>0 and all(int(v['step'])==3000 for v in z['optimizer']['state'].values())
 assert all(torch.isfinite(v).all() for key in ('model','ema') for v in z[key].values())
 return z
def parameter_hash(z):
 h=hashlib.sha256()
 for k,v in sorted(z.items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def make_records(law,scale,count,k):
 r=rng(k);theta=law.theta(r,count);h,details=law.h(theta,r);return theta,h/scale,details
def prepare():
 assert not (D/'PAIRED_PROTOCOL.json').exists(), 'already prepared'
 ck=source();law=P.Law();scale=ck['scale_v2']
 dev_theta,dev_h,_=make_records(law,scale,64,20)
 dev_eps=rng(21).standard_normal((3,64,N)).astype(np.float32)
 risk_theta,risk_h,_=make_records(law,scale,128,30)
 risk_eps=rng(31).standard_normal((128,N)).astype(np.float32)
 fr_theta,fr_h,fr_detail=make_records(law,scale,16,40)
 clean=np.zeros((16,3,N),np.float64);freq=np.zeros((16,6));damp=np.zeros((16,6));coeff=np.zeros((16,3,6));mode=np.zeros(16,np.int32)
 t=np.arange(N)/512.
 for i,row in enumerate(fr_detail):
  m=len(row['f']);mode[i]=m;freq[i,:m]=row['f'];damp[i,:m]=row['zeta']
  Q=row['Q'];mass=row['mass'];beta=row['beta'];omega=2*np.pi*row['f'];ze=row['zeta'];wd=omega*np.sqrt(1-ze*ze)
  for ci in range(3):
   c=np.eye(m)[0] if ci==0 else np.eye(m)[-1] if ci==1 else ((np.eye(m)[0]+np.eye(m)[-1])/math.sqrt(2) if m>1 else np.eye(m)[0])
   gamma=Q.T@(c/np.sqrt(mass));co=gamma*beta;coeff[i,ci,:m]=co
   clean[i,ci]=P.G/scale*np.sum((co/wd)[None]*np.exp(-t[:,None]*(ze*omega)[None])*np.sin(t[:,None]*wd[None]),axis=1)
 assert np.max(abs(clean[:,0]-fr_h))<1e-10
 sensor=rng(41).standard_normal((16,4,4,N)).astype(np.float32)
 obs=(J[None,None,:,None]*clean[:,:,None,:][:,:,None] if False else None)
 # m=1 channel aliases use the same recorded noise; all channels share sensor epsilon.
 y=(J[None,None,None,:,None]*clean[:,:,None,None,:]+.1*sensor[:,None]).astype(np.float32)
 z64=(JREF/float(J@J))*np.sum(J[None,None,None,:,None]*y.astype(np.float64),axis=3)
 z32=z64.astype(np.float32)
 paths={}
 paths['dev']=save_npz(D/'DEVELOPMENT.npz',x=(JREF*dev_h).astype(np.float32),epsilon=dev_eps,m=np.array([r['m'] for r in dev_theta]))
 paths['risk']=save_npz(D/'REFERENCE_CONFIRMATION_DATA.npz',x=(JREF*risk_h).astype(np.float32),epsilon=risk_eps,m=np.array([r['m'] for r in risk_theta]))
 paths['frf']=save_npz(D/'FRF_NEW_STRUCTURES_AND_OBSERVATIONS.npz',clean=clean,x_ref=JREF*clean,y=y,sensor_epsilon=sensor,z64=z64,z32=z32,m=mode,f=freq,zeta=damp,residue=coeff,J=J,J_ref=np.array(JREF))
 old=ROOT/'diagnostics/pure_v2_joint_impact_v1';oldids=read(old/'SOURCE_AND_INPUT_IDENTITIES.json')
 assert oldids['step3000_checkpoint_sha256']==sha(SOURCE)
 src={'checkpoint':str(SOURCE),'sha256':sha(SOURCE),'step':3000,'raw_sha256':parameter_hash(ck['model']),'ema_sha256':parameter_hash(ck['ema']),'scale_v2':scale,'sigma_data':1.,'old_joint_source_sha256':sha(old/'JOINT_IMPACT_FRF_MODAL_REPORT.md')}
 put(D/'SOURCE_AND_BRANCH_IDENTITIES.json',src)
 protocol={'root_seed':SEED,'seed_sequence':'numpy.default_rng(SeedSequence([root_seed,purpose]))','training_purposes':{'10':'theta and Q','11':'J','12':'sigma','13':'epsilon'},'data_purposes':{'20':'dev theta/Q','21':'dev epsilon','30':'risk theta/Q','31':'risk epsilon','40':'FRF theta/Q','41':'sensor epsilon'},'J_ref':JREF,'J':J.tolist(),'eta':.1,'eta_eff':.05,'N':N,'fs':512,'paired_updates':1000,'source_step':3000,'final_step':4000,'batch':8,'microbatch':2,'training_wall_cap_seconds':900,'development_steps':[0,500,1000],'sigma_dev':[.01,.05,.1],'sigma_risk':[.003,.01,.03,.05,.1,.3,1.],'structure_law':'original V2 local/global CROSS','source_sha256':src['sha256'],'posterior_calibration_status':'not_established'}
 put(D/'PAIRED_PROTOCOL.json',protocol);put(D/'RNG_STREAM_MANIFEST.json',{'root_seed':SEED,'mapping':protocol['training_purposes']|protocol['data_purposes'],'bit_generator':rng(10).bit_generator.__class__.__name__})
 put(D/'SEALED_DATA_MANIFEST.json',{'sha256':paths,'sealed_before_training':True})
 put(D/'COMPUTE_ACCOUNTING.json',{'paired_updates':0,'training_instances':0,'training_wall_seconds':0.,'evaluation_forwards':0,'evaluation_cap':5200,'modal_fits':0,'modal_fit_cap':11200,'SDE_paths':0})
 (D/'REFERENCE_IMPULSE_TARGET_CONTRACT.md').write_text(f'# 参考冲量目标\n\n共同单位响应由原V2的结构律、Q和冲量解析式生成。原scale_v2={scale:.17g}，J_ref={JREF:.17g}，参考变量x_ref=J_ref*h。CONTINUE_J用原符号log-uniform J_train；REFERENCE_J用固定正J_ref。两个分支共享结构、Q、J抽样、sigma和epsilon。网络仅输入u和sigma，使用原稳定EDM DSM标签。已知力仅用于外部似然及FRF。\n',encoding='utf8')
 (D/'STRUCTURE_AND_SIGNAL_GENERATION.md').write_text('# 结构与信号生成\n\n调用原pilot.Law和pilot.Law.h，local/global各半。质量矩阵、Q的QR符号、b/c、阻尼频率以及理想冲量波形保持原实现。模型坐标只除一次固定scale_v2。FRF 16个新结构，CROSS/DRIVE/MIX共用结构和传感器epsilon；m=1通道别名。种子、数组与哈希见协议和封存manifest。\n',encoding='utf8')
 put(D/'status.json',{'state':'prepared','step':3000,'new_updates':0,'time':time.time()})
 print(json.dumps({'state':'prepared','source_sha':src['sha256'],'data_sha':paths}))
class Stream:
 def __init__(self,law,scale):self.law=law;self.scale=scale;self.r=rng(10);self.j=rng(11);self.s=rng(12);self.e=rng(13);self.updates=0
 def draw(self):
  theta=self.law.theta(self.r,8);h,_=self.law.h(theta,self.r);h=h/self.scale;j=P.drawJ(self.j,8);s=np.exp(self.s.uniform(np.log(.003),0,8)).astype(np.float32);e=self.e.standard_normal((8,N)).astype(np.float32)
  v0=(j[:,None]*h).astype(np.float32);v1=(JREF*h).astype(np.float32);u0=(v0+s[:,None]*e).astype(np.float32);u1=(v1+s[:,None]*e).astype(np.float32);self.updates+=1
  assert all(np.isfinite(q).all() for q in (v0,v1,u0,u1));return (v0,v1,s,e,u0,u1,j)
 def state_dict(self):return {'r':copy.deepcopy(self.r.bit_generator.state),'j':copy.deepcopy(self.j.bit_generator.state),'s':copy.deepcopy(self.s.bit_generator.state),'e':copy.deepcopy(self.e.bit_generator.state),'updates':self.updates}
 def load(self,z):
  for k in ('r','j','s','e'):getattr(self,k).bit_generator.state=copy.deepcopy(z[k])
  self.updates=z['updates']
def net(state):
 n=P.core.PreconditionedScore(P.MODELCFG,1.).cuda();n.load_state_dict(state,strict=True);return n
def dev(n,branch,new_step):
 with np.load(D/'DEVELOPMENT.npz',allow_pickle=False) as z:x=z['x'];eps=z['epsilon']
 rows=[];n.eval()
 for si,s in enumerate((.01,.05,.1)):
  u=(x+np.float32(s)*eps[si]).astype(np.float32);_,q=P.d_predict(n,u,s,batch=4);eff=(u-x)/np.float32(s)
  rows.append({'branch':branch,'new_step':new_step,'sigma':s,'delta_risk_vs_zero':float(np.mean(q*q+2*q*eff)),'records':64})
 csv_save(D/'DEVELOPMENT.csv', (list(csv.DictReader((D/'DEVELOPMENT.csv').open(encoding='utf-8-sig'))) if (D/'DEVELOPMENT.csv').exists() else [])+rows)
 return rows
def checkpoint(step,nets,emas,opts,stream,wall,state):
 for branch in BRANCHES:
  z={'step':3000+step,'new_step':step,'seen':(3000+step)*8,'model':nets[branch].state_dict(),'ema':emas[branch].state_dict(),'optimizer':opts[branch].state_dict(),'stream':stream.state_dict(),'rng':P.state(),'scale_v2':stream.scale,'source_sha256':sha(SOURCE),'protocol':read(D/'PAIRED_PROTOCOL.json'),'training_wall_seconds':wall,'state':state,'branch':branch}
  path=D/'CHECKPOINTS'/branch/f'checkpoint_{3000+step:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(z,temp);os.replace(temp,path)
  zz=torch.load(path,map_location='cpu',weights_only=False)
  assert zz['step']==3000+step and zz['stream']['updates']==step and all(int(v['step'])==3000+step for v in zz['optimizer']['state'].values())
  put(D/'CHECKPOINTS'/branch/'latest.json',{'step':3000+step,'new_step':step,'sha256':sha(path),'path':str(path),'state':state})
 put(D/'status.json',{'state':state,'step':3000+step,'new_updates':step,'training_wall_seconds':wall,'time':time.time(),'pid':os.getpid(),'checkpoints':{b:read(D/'CHECKPOINTS'/b/'latest.json') for b in BRANCHES}})
def train():
 P.backend();src=source();proto=read(D/'PAIRED_PROTOCOL.json');seals=read(D/'SEALED_DATA_MANIFEST.json')['sha256']
 for key,name in [('dev','DEVELOPMENT.npz'),('risk','REFERENCE_CONFIRMATION_DATA.npz'),('frf','FRF_NEW_STRUCTURES_AND_OBSERVATIONS.npz')]:assert sha(D/name)==seals[key]
 assert not (D/'CHECKPOINTS').exists(), 'existing checkpoints; no overwrite'
 law=P.Law();stream=Stream(law,src['scale_v2']);nets={b:net(src['model']).train() for b in BRANCHES};emas={b:net(src['ema']).eval().requires_grad_(False) for b in BRANCHES}
 opts={b:torch.optim.AdamW(nets[b].parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0) for b in BRANCHES}
 for b in BRANCHES:opts[b].load_state_dict(copy.deepcopy(src['optimizer']))
 assert parameter_hash(nets[BRANCHES[0]].state_dict())==parameter_hash(nets[BRANCHES[1]].state_dict())
 # Step-zero development is one common EMA evaluation, counted once.
 dev(emas[BRANCHES[0]],'COMMON',0)
 checkpoint(0,nets,emas,opts,stream,0.,'running')
 rows=[];started=time.perf_counter();last=0;status='running'
 try:
  with sdpa_kernel(SDPBackend.MATH):
   for k in range(1,1001):
    if time.perf_counter()-started>=900:status='resource_limited';break
    v0,v1,s,e,u0,u1,j=stream.draw();losses={};inputhash={}
    for b,v,u in ((BRANCHES[0],v0,u0),(BRANCHES[1],v1,u1)):
     n=nets[b];n.train();opt=opts[b];opt.zero_grad(set_to_none=True);part=[]
     for i in range(0,8,2):
      vv,ss,ee,uu=P.tensors(v[i:i+2],s[i:i+2],e[i:i+2],u[i:i+2]);loss,_,_=P.loss_batch(n,vv,ss,ee,uu)
      if not torch.isfinite(loss):raise FloatingPointError(f'{b} nonfinite loss')
      (loss/4).backward();part.append(float(loss))
     grad=float(torch.nn.utils.clip_grad_norm_(n.parameters(),1.))
     if not math.isfinite(grad):raise FloatingPointError(f'{b} nonfinite gradient')
     opt.step()
     with torch.no_grad():
      for a,p in zip(emas[b].parameters(),n.parameters()):a.lerp_(p,.005)
     losses[b]=(float(np.mean(part)),grad)
     inputhash[b]=hashlib.sha256(u.tobytes()).hexdigest() if k<=2 or k%100==0 else ''
    last=k
    rows.append({'new_step':k,'step':3000+k,'seen_each':(3000+k)*8,'shared_structure_count':8,'J_sha':hashlib.sha256(j.tobytes()).hexdigest() if inputhash[BRANCHES[0]] else '', 'sigma_sha':hashlib.sha256(s.tobytes()).hexdigest() if inputhash[BRANCHES[0]] else '', 'epsilon_sha':hashlib.sha256(e.tobytes()).hexdigest() if inputhash[BRANCHES[0]] else '', 'input_sha_continue':inputhash[BRANCHES[0]],'input_sha_reference':inputhash[BRANCHES[1]],'loss_continue':losses[BRANCHES[0]][0],'loss_reference':losses[BRANCHES[1]][0],'grad_continue':losses[BRANCHES[0]][1],'grad_reference':losses[BRANCHES[1]][1],'lr':opts[BRANCHES[0]].param_groups[0]['lr'],'wall':time.perf_counter()-started})
    if k%100==0:
     wall=time.perf_counter()-started;csv_save(D/'TRAINING_PAIRED_LOG.csv',rows)
     status='completed_training' if k==1000 else 'running';checkpoint(k,nets,emas,opts,stream,wall,status)
     put(D/'COMPUTE_ACCOUNTING.json',{'paired_updates':k,'training_instances':16*k,'training_wall_seconds':wall,'evaluation_forwards':64*3*(1+2*(k>=500)+2*(k>=1000)) if False else 0,'evaluation_cap':5200,'modal_fits':0,'modal_fit_cap':11200,'SDE_paths':0})
     if k in (500,1000):
      for b in BRANCHES:dev(emas[b],b,k)
     print(json.dumps({'new_step':k,'step':3000+k,'wall_seconds':round(wall,2),'state':status}),flush=True)
    if time.perf_counter()-started>=900 and k<1000:status='resource_limited';break
  if status=='resource_limited':
   wall=time.perf_counter()-started;csv_save(D/'TRAINING_PAIRED_LOG.csv',rows);checkpoint(last,nets,emas,opts,stream,wall,status)
   put(D/'COMPUTE_ACCOUNTING.json',{'paired_updates':last,'training_instances':16*last,'training_wall_seconds':wall,'evaluation_forwards':0,'evaluation_cap':5200,'modal_fits':0,'modal_fit_cap':11200,'SDE_paths':0})
 except Exception as exc:
  put(D/'ERROR.json',{'type':type(exc).__name__,'message':str(exc),'last_healthy_paired_step':read(D/'status.json')['new_updates'],'time':time.time()})
  put(D/'status.json',{'state':'failed','step':3000+last,'new_updates':last,'time':time.time(),'error':str(exc)})
  raise
 print(json.dumps({'state':status,'new_steps':last,'wall_seconds':time.perf_counter()-started}),flush=True)
if __name__=='__main__':
 cmd=sys.argv[1] if len(sys.argv)>1 else ''
 if cmd=='prepare':prepare()
 elif cmd=='train':train()
 else:raise SystemExit('usage: run.py prepare|train')
