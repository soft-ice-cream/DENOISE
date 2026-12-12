"""Single 4 s pure mechanical clean DSM pilot. No old weights or posterior paths."""
import os,sys,math,json,time,csv,copy,hashlib,traceback,uuid
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from torch import nn
from torch.nn.attention import sdpa_kernel,SDPBackend
from scipy.linalg import expm
ROOT=Path(__file__).resolve().parents[2];D=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));import train_score as core
sys.path.insert(0,str(ROOT/'experiments/rb_dsm_target_trial_v1'));import trial_common as T
sys.path.insert(0,str(ROOT/'diagnostics/frf_length_noise_tradeoff_v1'));import analyze as FR
OLD=ROOT/'diagnostics/frf_length_noise_tradeoff_v1';SPEC=ROOT/'diagnostics/simulation_path_replication_v1/PV1_GENERATION_SPEC.json'
CFG=ROOT/'diagnostics/posterior_path_weighting_control_v1/config.json'
N=2048;FS=512.;DT=1/FS;G=FR.G;ETA=.1;ROOTSEED=731261104;J4=np.array([.7,-.9,1.1,-1.3]);SIG=np.array([.003,.01,.03,.1,.3,1.]);MODELCFG={'model':json.loads(CFG.read_text())['model']}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rng(purpose):return np.random.default_rng(np.random.SeedSequence([ROOTSEED,purpose]))
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def js(name,obj):
 path=D/name;tmp=D/(name+'.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,path)
def npz(name,**kw):
 path=D/name;tmp=D/(name+'.'+uuid.uuid4().hex+'.tmp');
 with tmp.open('wb') as f:np.savez_compressed(f,**kw)
 os.replace(tmp,path);return sha(path)
def csvrows(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def model_hash(net):
 h=hashlib.sha256()
 for k,v in sorted(net.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def state():return {'np':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all()}
def restore(z):np.random.set_state(z['np']);torch.set_rng_state(z['torch_cpu']);torch.cuda.set_rng_state_all(z['torch_cuda'])
def backend():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 if not torch.cuda.is_available():raise RuntimeError('GPU unavailable; no formal CPU fallback')
 return {'torch':torch.__version__,'device':torch.cuda.get_device_name(),'total_memory':torch.cuda.get_device_properties(0).total_memory,'precision':'FP32, no autocast, TF32 disabled','attention':'MATH'}

class Law:
 def __init__(self):
  c=read(CFG);self.local=T.LAWS['LocalLaw'](c);self.global_law=T.LAWS['GlobalLaw'](c)
 def theta(self,r,count):
  nlocal=count//2;n_global=count-nlocal
  aa=self.local.theta(r,nlocal);bb=self.global_law.theta(r,n_global)
  return [{'source':'local' if i<nlocal else 'global','m':int((aa if i<nlocal else bb)['mode_count'][i if i<nlocal else i-nlocal]),'f':(aa if i<nlocal else bb)['f'][i if i<nlocal else i-nlocal].copy(),'zeta':(aa if i<nlocal else bb)['zeta'][i if i<nlocal else i-nlocal].copy(),'latent':{k:np.asarray(v[i if i<nlocal else i-nlocal]).tolist() for k,v in (aa if i<nlocal else bb).items()}} for i in range(count)]
 def h(self,theta,r):
  result=[];qs=[]
  for row in theta:
   m=row['m'];f=row['f'][:m];ze=row['zeta'][:m];q,rr=np.linalg.qr(r.standard_normal((m,m)));q=q@np.diag(np.where(np.diag(rr)<0,-1.,1.))
   M=1+.2*np.arange(m);beta=q.T@(np.eye(m)[-1]/np.sqrt(M));gamma=q.T@(np.eye(m)[0]/np.sqrt(M));omega=2*np.pi*f;alpha=ze*omega;wd=omega*np.sqrt(1-ze*ze);t=np.arange(N)*DT
   basis=(G*(gamma*beta/wd)[None,:]*np.exp(-t[:,None]*alpha[None,:])*np.sin(t[:,None]*wd[None,:]))
   result.append(basis.sum(1));qs.append({'Q':q,'mass':M,'beta':beta,'gamma':gamma,'basis':basis,'f':f,'zeta':ze})
  return np.stack(result),qs
def drawJ(r,n):return np.where(r.random(n)<.5,-1.,1.)*np.exp(r.uniform(np.log(.7),np.log(1.3),n))
def scale_and_seal(law):
 r=rng(10);theta=law.theta(r,1024);h,details=law.h(theta,r);ej2=(1.3**2-.7**2)/(2*np.log(1.3/.7));scale=float(np.sqrt(ej2*np.mean(h*h)))
 assert np.isfinite(scale) and scale>0
 js('SCALE_V2_CALIBRATION.json',{'structures':1024,'E_J_squared':ej2,'mean_unit_response_energy':float(np.mean(h*h)),'scale_v2':scale,'gain':G,'eta_model':ETA,'eta_raw':ETA*scale,'no_per_record_normalization':True,'seeds':{'calibration_structure':ROOTSEED,'purpose':10}})
 return scale
def records(law,scale,count,purpose):
 r=rng(purpose);theta=law.theta(r,count);h,detail=law.h(theta,r);j=drawJ(r,count);v=(j[:,None]*h/scale).astype(np.float32)
 assert np.isfinite(v).all();meta={'source':np.array([x['source'] for x in theta]),'m':np.array([x['m'] for x in theta]),'f':np.stack([x['f'] for x in theta]),'zeta':np.stack([x['zeta'] for x in theta]),'J':j,'h':h,'theta_latent_json':np.array([json.dumps(x['latent']) for x in theta])}
 return v,meta,detail
def fixed_frf(scale):
 clean=[];names=[]
 for name,f,z,c in FR.SYSTEMS:
  t=np.arange(N)*DT;f=np.array(f);z=np.array(z);w=2*np.pi*f;wd=w*np.sqrt(1-z*z);h=G*np.sum(np.array(c)[None,:]/wd[None,:]*np.exp(-t[:,None]*(z*w)[None,:])*np.sin(t[:,None]*wd[None,:]),axis=1)/scale
  clean.append(J4[:,None]*h[None]);names.append(name)
 return np.stack(clean).astype(np.float32),np.array(names)
def dataset(law,scale):
 dv,dm,_=records(law,scale,128,30);pv,pm,pdetail=records(law,scale,128,40)
 dev_eps=rng(31).standard_normal((len(SIG),128,N)).astype(np.float32);risk_eps=rng(41).standard_normal((len(SIG),128,N)).astype(np.float32)
 x,meta,r_detail=records(law,scale,8,50);random_clean=np.stack([J4[:,None]*meta['h'][i][None]/scale for i in range(8)]).astype(np.float32)
 modal_coeff=np.zeros((8,6),dtype=np.float64)
 for i,row in enumerate(r_detail):modal_coeff[i,:len(row['f'])]=row['beta']*row['gamma']
 fixed_clean,ids=fixed_frf(scale);random_noise=rng(51).standard_normal((8,4,4,N)).astype(np.float32);fixed_noise=rng(60).standard_normal((6,4,4,N)).astype(np.float32)
 dsha=npz('V2_DEVELOPMENT.npz',v=dv,epsilon=dev_eps,**dm)
 H=np.zeros((128,N,6),dtype=np.float32);Q=np.zeros((128,6,6),dtype=np.float32)
 for i,row in enumerate(pdetail):
  m=len(row['f']);H[i,:,:m]=(row['basis']/scale).astype(np.float32);Q[i,:m,:m]=row['Q'].astype(np.float32)
 psha=npz('V2_MATCHED_CONFIRMATION.npz',v=pv,epsilon_risk=risk_eps,epsilon_meas=rng(42).standard_normal((128,N)).astype(np.float32),H_true_for_evaluation=H,Q_physical_for_evaluation=Q,**pm)
 fsha=npz('V2_FRF_CONFIRMATION.npz',random_clean=random_clean,random_noise=random_noise,random_m=meta['m'],random_f=meta['f'],random_zeta=meta['zeta'],random_modal_coeff=modal_coeff,random_theta_latent_json=meta['theta_latent_json'],fixed_clean=fixed_clean,fixed_noise=fixed_noise,fixed_system_id=ids,J=J4)
 js('RNG_STREAM_MANIFEST.json',{'root':ROOTSEED,'mapping':{'10':'calibration theta, Q','20':'training theta, Q','21':'training J','22':'training sigma','23':'training epsilon','24':'model init','30':'development theta, Q, J','31':'development epsilon','40':'matched P2 theta, Q, J','41':'risk epsilon','42':'measurement epsilon','50':'FRF theta, Q, J','51':'FRF noise','60':'fixed systems noise'},'sealed_before_training':True,'data_sha':{'development':dsha,'matched':psha,'FRF':fsha}})
 return {'dev':dsha,'matched':psha,'FRF':fsha}
class Stream:
 def __init__(self,law,scale):self.law=law;self.scale=scale;self.r=rng(20);self.j=rng(21);self.s=rng(22);self.e=rng(23);self.updates=0
 def draw(self):
  theta=self.law.theta(self.r,8);h,_=self.law.h(theta,self.r);v=(drawJ(self.j,8)[:,None]*h/self.scale).astype(np.float32)
  sigma=np.exp(self.s.uniform(np.log(.003),np.log(1.),8)).astype(np.float32);eps=self.e.standard_normal((8,N)).astype(np.float32);u=v+sigma[:,None]*eps;self.updates+=1
  assert np.isfinite(u).all();return v,sigma,eps,u
 def state_dict(self):return {'r':copy.deepcopy(self.r.bit_generator.state),'j':copy.deepcopy(self.j.bit_generator.state),'s':copy.deepcopy(self.s.bit_generator.state),'e':copy.deepcopy(self.e.bit_generator.state),'updates':self.updates}
 def load(self,z):
  for k in ['r','j','s','e']:getattr(self,k).bit_generator.state=copy.deepcopy(z[k])
  self.updates=z['updates']
def tensors(v,s,e,u,device='cuda'):return [torch.as_tensor(q,device=device,dtype=torch.float32) for q in [v,s,e,u]]
def loss_batch(net,v,s,e,u):
 a=s[:,None,None].square()+1.;F=net.raw(u[:,None],s);target=s[:,None,None]/a.sqrt()*v[:,None]-e[:,None]/a.sqrt();loss=((F-target).square()/a).mean();return loss,F,target
def preflight(law,scale,be):
 torch.manual_seed(int(np.random.SeedSequence([ROOTSEED,24]).generate_state(1)[0]));net=core.PreconditionedScore(MODELCFG,1.).cuda().train();stream=Stream(law,scale);v,s,e,u=stream.draw();torch.cuda.reset_peak_memory_stats();net.zero_grad(set_to_none=True);losses=[]
 with sdpa_kernel(SDPBackend.MATH):
  for j in range(0,8,2):
   vv,ss,ee,uu=tensors(v[j:j+2],s[j:j+2],e[j:j+2],u[j:j+2]);loss,F,target=loss_batch(net,vv,ss,ee,uu);assert torch.isfinite(loss) and torch.isfinite(F).all();(loss/4).backward();losses.append(float(loss))
   q=-ss[:,None,None]*uu[:,None]/(ss[:,None,None].square()+1.)+F/(ss[:,None,None].square()+1.).sqrt();qt=-ee[:,None];assert torch.isfinite(q).all()
   check=-ss[:,None,None]*uu[:,None]/(ss[:,None,None].square()+1.)+target/(ss[:,None,None].square()+1.).sqrt();assert float((check-qt).abs().max())<2e-5
  grad=torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf'));assert torch.isfinite(grad)
 peak=torch.cuda.max_memory_allocated();available=torch.cuda.get_device_properties(0).total_memory
 js('MODEL_PREFLIGHT_AND_RESOURCE.json',{'state':'passed','equivalent_records':8,'formal_updates':0,'losses':losses,'gradient_norm':float(grad),'peak_gpu_bytes':peak,'total_gpu_bytes':available,'backend':be,'model_initial_sha':model_hash(net),'math_target_max_error':'<2e-5','device':'cuda'})
 return net
def recovery_control():
 backend();law=Law();scale=read(D/'SCALE_V2_CALIBRATION.json')['scale_v2'];torch.manual_seed(int(np.random.SeedSequence([ROOTSEED,24]).generate_state(1)[0]));net=core.PreconditionedScore(MODELCFG,1.).cuda();assert model_hash(net)==read(D/'MODEL_PREFLIGHT_AND_RESOURCE.json')['model_initial_sha']
 opt=torch.optim.AdamW(net.parameters(),lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=0);ema=copy.deepcopy(net).eval().requires_grad_(False);stream=Stream(law,scale)
 def one(net,opt,ema,stream):
  v,s,e,u=stream.draw();opt.zero_grad(set_to_none=True)
  with sdpa_kernel(SDPBackend.MATH):
   for j in range(0,8,2):
    vv,ss,ee,uu=tensors(v[j:j+2],s[j:j+2],e[j:j+2],u[j:j+2]);loss,_,_=loss_batch(net,vv,ss,ee,uu);(loss/4).backward()
  torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  with torch.no_grad():
   for a,b in zip(ema.parameters(),net.parameters()):a.lerp_(b,.005)
  return hashlib.sha256(u.tobytes()).hexdigest()
 one(net,opt,ema,stream)
 path=D/'ISOLATED_RECOVERY_CONTROL.pt';tmp=D/(path.name+'.'+uuid.uuid4().hex+'.tmp');torch.save({'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'stream':stream.state_dict(),'rng':state(),'updates':1},tmp);os.replace(tmp,path)
 ck=torch.load(path,map_location='cpu',weights_only=False);assert ck['updates']==ck['stream']['updates']==1
 net2=core.PreconditionedScore(MODELCFG,1.).cuda();net2.load_state_dict(ck['model']);ema2=copy.deepcopy(net2).eval().requires_grad_(False);ema2.load_state_dict(ck['ema']);opt2=torch.optim.AdamW(net2.parameters(),lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=0);opt2.load_state_dict(ck['optimizer']);stream2=Stream(law,scale);stream2.load(ck['stream'])
 first=one(net,opt,ema,stream);second=one(net2,opt2,ema2,stream2)
 maxdiff=max(float((a-b).abs().max()) for a,b in zip(net.parameters(),net2.parameters()))
 assert first==second and maxdiff<1e-5 and stream.updates==stream2.updates==2
 js('RECOVERY_CONTROL.json',{'state':'passed','isolated_updates_total':3,'formal_updates':0,'checkpoint_sha':sha(path),'next_batch_hash_match':True,'max_raw_parameter_difference':maxdiff,'EMA_state_saved':True,'optimizer_saved':True,'stream_saved':True,'torch_rng_saved':True})
 print('recovery_control_passed',flush=True)
def checkpoint(net,ema,opt,stream,step,elapsed,state_name):
 ck={'step':step,'seen':step*8,'model':net.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'stream':stream.state_dict(),'rng':state(),'scale_v2':stream.scale,'elapsed_train_wall_seconds':elapsed,'state':state_name,'config':read(D/'V2_PROTOCOL.json')}
 path=D/f'checkpoint_{step:04d}.pt';temp=D/(path.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(ck,temp);os.replace(temp,path)
 got=torch.load(path,map_location='cpu',weights_only=False);assert got['step']==got['stream']['updates']==step and got['seen']==step*8 and got['model'].keys()==ck['model'].keys()
 manifest=read(D/'CHECKPOINT_MANIFEST.json') if (D/'CHECKPOINT_MANIFEST.json').exists() else {'checkpoints':[]};manifest['checkpoints'].append({'step':step,'path':str(path),'sha256':sha(path),'seen':step*8,'state':state_name,'optimizer_saved':True,'EMA_saved':True,'all_rng_saved':True});js('CHECKPOINT_MANIFEST.json',manifest)
 js('status.json',{'state':state_name,'step':step,'seen':step*8,'target_steps':1000,'latest_checkpoint':str(path),'pid':os.getpid(),'time':time.time()});return path
def eval_dev(net,step):
 data=np.load(D/'V2_DEVELOPMENT.npz');net.eval();rows=[]
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for i,sigma in enumerate(SIG):
   qall=[]
   for j in range(0,128,4):
    u=data['v'][j:j+4]+sigma*data['epsilon'][i,j:j+4];tt=torch.as_tensor(u[:,None],device='cuda');ss=torch.full((len(u),),float(sigma),device='cuda');F=net.raw(tt,ss);a=ss[:,None,None].square()+1.;q=-ss[:,None,None]*tt/a+F/a.sqrt();qall.append(q[:,0].cpu().numpy())
   q=np.concatenate(qall);eps=data['epsilon'][i];delta=float(np.mean(q*q+2*q*eps));rows.append({'step':step,'sigma':sigma,'delta_risk_vs_q0':delta,'records':128,'model':'EMA'})
 csvrows('DEVELOPMENT_METRICS.csv',(list(csv.DictReader((D/'DEVELOPMENT_METRICS.csv').open(encoding='utf-8-sig'))) if (D/'DEVELOPMENT_METRICS.csv').exists() else [])+rows)
 return rows
def train(law,scale,net):
 ema=copy.deepcopy(net).eval().requires_grad_(False);opt=torch.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0);stream=Stream(law,scale);start=0;prior=0.
 if '--resume' in sys.argv:
  manifest=read(D/'CHECKPOINT_MANIFEST.json');p=Path(manifest['checkpoints'][-1]['path']);assert sha(p)==manifest['checkpoints'][-1]['sha256'];ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['config']==read(D/'V2_PROTOCOL.json') and ck['scale_v2']==scale;net.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['optimizer']);stream.load(ck['stream']);restore(ck['rng']);start=ck['step'];prior=ck['elapsed_train_wall_seconds']
 else:eval_dev(ema,0);checkpoint(net,ema,opt,stream,0,0.,'running')
 log=list(csv.DictReader((D/'TRAINING_LOG.csv').open(encoding='utf-8-sig'))) if (D/'TRAINING_LOG.csv').exists() else [];t0=time.time();net.train()
 with sdpa_kernel(SDPBackend.MATH):
  for step in range(start+1,1001):
   if prior+time.time()-t0>=1800:checkpoint(net,ema,opt,stream,step-1,prior+time.time()-t0,'resource_limited');return net,ema,step-1,'resource_limited'
   v,s,e,u=stream.draw();opt.zero_grad(set_to_none=True);lr=1e-4*min(1.,step/100.)
   for group in opt.param_groups:group['lr']=lr
   previous=[p.detach().clone() for p in net.parameters()];before=math.sqrt(sum(float(torch.sum(p*p)) for p in previous))
   losses=[]
   for j in range(0,8,2):
    vv,ss,ee,uu=tensors(v[j:j+2],s[j:j+2],e[j:j+2],u[j:j+2]);loss,_,_=loss_batch(net,vv,ss,ee,uu);assert torch.isfinite(loss);(loss/4).backward();losses.append(float(loss))
   grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.));assert math.isfinite(grad);opt.step()
   with torch.no_grad():
    for a,b in zip(ema.parameters(),net.parameters()):a.lerp_(b,.005)
   after=math.sqrt(sum(float(torch.sum(p.detach()*p.detach())) for p in net.parameters()));update=math.sqrt(sum(float(torch.sum((p.detach()-b)**2)) for p,b in zip(net.parameters(),previous)))
   row={'step':step,'seen':step*8,'loss':float(np.mean(losses)),'lr':lr,'grad_preclip':grad,'clip_coeff':min(1.,1./(grad+1e-6)),'param_norm_before':before,'param_norm_after':after,'parameter_update_relative_norm':update/max(before,1e-30),'input_sha':hashlib.sha256(u.tobytes()).hexdigest() if step<=2 or step%100==0 else '', 'elapsed_wall_seconds':prior+time.time()-t0}
   log.append(row)
   if step in [250,1000]:eval_dev(ema,step)
   if step%100==0 or step==1000:
    csvrows('TRAINING_LOG.csv',log);checkpoint(net,ema,opt,stream,step,prior+time.time()-t0,'running' if step<1000 else 'completed_training')
   if step%100==0:print(json.dumps({'step':step,'elapsed':prior+time.time()-t0,'loss':row['loss']}),flush=True)
 return net,ema,1000,'completed_training'

def setup():
 be=backend();spec=read(SPEC);assert spec['source_files'][str(ROOT/'experiments/continuous_modal_local_v1/data_continuous.py')]==sha(ROOT/'experiments/continuous_modal_local_v1/data_continuous.py')
 assert spec['source_files'][str(ROOT/'experiments/continuous_modal_broad_v1_controlled/data_law.py')]==sha(ROOT/'experiments/continuous_modal_broad_v1_controlled/data_law.py')
 assert spec['source_files'][str(ROOT/'diagnostics/random_modal_gaussian_mixture/components.json')]==sha(ROOT/'diagnostics/random_modal_gaussian_mixture/components.json')
 identities={str(p):sha(p) for p in [SPEC,CFG,ROOT/'train_score.py',ROOT/'experiments/continuous_modal_local_v1/data_continuous.py',ROOT/'experiments/continuous_modal_broad_v1_controlled/data_law.py',ROOT/'diagnostics/random_modal_gaussian_mixture/components.json',OLD/'FRF_LENGTH_NOISE_TRADEOFF_REPORT.md',OLD/'PRIOR_V2_INPUT_REQUIREMENTS.md']}
 js('SOURCE_AND_CODE_IDENTITIES.json',{'files':identities,'old_weights_loaded':False,'old_quality_accepted':'untouched'})
 js('STRUCTURE_LAW_EXPORT.json',{'source_spec':str(SPEC),'source_spec_sha':sha(SPEC),'mixture':{'local':.5,'global':.5},'local_templates':spec['templates'],'global':{'m_values':[1,2,3,4,5,6],'m_probabilities':[.1875,.375,.1875,.125,.0625,.0625],'near_pair_probability_if_m_ge2':.25,'frequency_Hz':[10,220],'min_spacing_Hz':1,'zeta_loguniform':[.001,.05]},'latent_fields_retained':['anchor_template_id','z','f','zeta','b','rho','mode_count','near_pair_branch','amplitude_anchor','frequency_attempts'],'latent_fields_unused_in_v':['b','rho','old Gaussian coefficients','old white background'],'new_Q_sign_rule':'QR of iid N(0,1) m*m, multiply columns by sign diag R; zero sign +1','Q_random_for_each_structure':True})
 js('V2_PROTOCOL.json',{'distribution_id':'P_force_impulse_clean_v2_N2048','prior_family':'P_modal_clean_v2','clean':'force-driven mechanical response v only','observation':'v+0.1*epsilon_sensor','N':N,'fs':FS,'T_s':4,'sigma_data':1.,'sigma_training_loguniform':[.003,1.],'loss':'c2 weighted stable F DSM = scaled score DSM','model':MODELCFG,'train':{'steps':1000,'batch':8,'microbatch':2,'accumulation':4,'lr':1e-4,'warmup':100,'betas':[.9,.999],'eps':1e-8,'clip_grad':1.,'ema_decay':.995,'wall_cap_seconds':1800},'root_seed':ROOTSEED,'device':be,'confirmation_sealed_before_training':True,'source_code_sha':identities,'no_old_weight_initialization':True,'SDE_paths':0})
 (D/'V2_FORCE_CLEAN_CONTRACT.md').write_text('# 纯机械clean合同\n\n分布P_force_impulse_clean_v2_N2048：旧local/global结构边缘各半，独立随机QR耦合的质量/阻尼/刚度系统，J为正负等概的log-uniform[.7,1.3]幅值。clean=v_raw/scale_v2，仅由t=0理想冲量引起的位移；不含旧高斯系数、rho白背景或传感器噪声。模型输入只有(u,σ)，本分布的J非高斯，因此不得使用旧Gaussian RB条件Score。新模型随机初始化，旧p_(V+R)权重与quality_accepted保持原样。\n',encoding='utf8')
 (D/'DATA_GENERATION_V2.md').write_text('# 数据生成\n\n复用冻结local/global theta生成器的真实调用顺序；每条结构独立抽规范QR，M_jj=1+0.2j，K/C按协议正交变换，b=e_last、c=e_first。单位冲量解析模态响应乘G=1022.0828063074888，再乘独立J并除一次训练校准标尺。首采样为t=0，长度2048，fs=512Hz。校准1024结构；在线每步8新结构；开发128、P2确认128、随机FRF结构8、固定开发系统6均由专用流在训练前封存。传感器噪声仅在y侧；人工DSM噪声单独生成。各流种子及文件SHA见RNG_STREAM_MANIFEST.json。\n',encoding='utf8')
 law=Law();scale=scale_and_seal(law);dataset(law,scale);net=preflight(law,scale,be)
 return law,scale,net

def d_predict(net,arr,sigma,batch=4):
 net.eval();out=[];qout=[]
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for j in range(0,len(arr),batch):
   u=torch.as_tensor(arr[j:j+batch,None],dtype=torch.float32,device='cuda');ss=torch.full((len(u),),float(sigma),device='cuda');F=net.raw(u,ss);a=ss[:,None,None].square()+1.;q=-ss[:,None,None]*u/a+F/a.sqrt();out.append((u+ss[:,None,None]*q)[:,0].cpu().numpy());qout.append(q[:,0].cpu().numpy())
 return np.concatenate(out),np.concatenate(qout)
def check_seals():
 z=read(D/'RNG_STREAM_MANIFEST.json')['data_sha'];assert sha(D/'V2_DEVELOPMENT.npz')==z['development'] and sha(D/'V2_MATCHED_CONFIRMATION.npz')==z['matched'] and sha(D/'V2_FRF_CONFIRMATION.npz')==z['FRF']
def score_p2(net):
 check_seals();p=np.load(D/'V2_MATCHED_CONFIRMATION.npz');rows=[];unit=[]
 for i,sigma in enumerate(SIG):
  u=(p['v']+sigma*p['epsilon_risk'][i]).astype(np.float32);den,q=d_predict(net,u,sigma)
  ep=p['epsilon_risk'][i];delta=np.mean(q*q+2*q*ep,axis=1)
  for k,value in enumerate(delta):rows.append({'domain':'P2','sample':k,'sigma':float(sigma),'metric':'delta_risk_vs_q0','value':float(value)})
 u=(p['v']+ETA*p['epsilon_meas']).astype(np.float32);den,q=d_predict(net,u,ETA)
 for kind,value in [('observed',u),('D',den)]:
  for k in range(128):
   v=p['v'][k].astype(float);e=value[k].astype(float)-v;H=p['H_true_for_evaluation'][k,:,:int(p['m'][k])].astype(float);U,_,_=np.linalg.svd(H,full_matrices=False);a=e@U;part=a@U.T;energy=np.mean(v*v);mse=np.mean(e*e)
   unit.append({'domain':'P2','sample':k,'method':kind,'MSE_v':float(mse),'NRMSE_v':math.sqrt(mse/energy) if energy else None,'SNR_dB':10*math.log10(energy/mse) if mse else None,'H_MSE_over_N':float(np.sum(part*part)/N),'normal_MSE_over_N':float(np.mean((e-part)**2))})
 csvrows('SCORE_AND_D_METRICS.csv',rows+unit)
 return rows,unit

def frf_metrics(h,ref,mask,freq,fn):
 band_h=h[mask];band_ref=ref[mask];den=float(np.sum(abs(band_ref)**2));e2=float(np.sum(abs(band_h-band_ref)**2)/den)
 magnitude=float(np.sum((abs(band_h)-abs(band_ref))**2)/den)
 valid=mask&(abs(ref)>=.001*np.max(abs(ref)));phase=np.angle(h[valid]*np.conj(ref[valid]));bounds=FR.regions(np.asarray(fn))
 locals=[]
 for i in range(len(fn)):
  area=mask&(freq>=bounds[i])&(freq<(bounds[i+1] if i<len(fn)-1 else bounds[i+1]+1e-9));locals.append({'points':int(area.sum()),'E2':FR.e2native(h[area],ref[area]) if area.any() else None})
 return {'relative_complex_MSE':e2,'relative_magnitude_MSE':magnitude,'phase_RMS_radian':float(np.sqrt(np.mean(phase*phase))) if len(phase) else None,'phase_valid_points':int(valid.sum()),'equal_weight_Voronoi_relative_complex_MSE':float(np.mean([x['E2'] for x in locals if x['E2'] is not None])),'Voronoi':locals}

def frf_score(net,scale):
 check_seals();fdata=np.load(D/'V2_FRF_CONFIRMATION.npz');records=[];preds=[];refs=[];metrics=[];bias=[];wave=[];jdiag=[];cross=[];global_index=0
 for domain,count in [('random',8),('fixed',6)]:
  clean=fdata[domain+'_clean'].astype(np.float64);noise=fdata[domain+'_noise'].astype(np.float64);assert clean.shape==(count,4,N) and noise.shape==(count,4,4,N)
  for si in range(count):
   name=f'R{si}' if domain=='random' else str(fdata['fixed_system_id'][si]);v=clean[si];y=(v[None]+ETA*noise[si]).astype(np.float32);Dhat,_=d_predict(net,y.reshape(16,N),ETA);Dhat=Dhat.reshape(4,4,N);preds.append(Dhat);records.append(y)
   if domain=='random':m=int(fdata['random_m'][si]);fn=fdata['random_f'][si,:m];ze=fdata['random_zeta'][si,:m];co=fdata['random_modal_coeff'][si,:m]
   else:
    sysrow=FR.SYSTEMS[si];fn=np.array(sysrow[1]);ze=np.array(sysrow[2]);co=np.array(sysrow[3])
   freq=np.fft.rfftfreq(N,DT);mask=(freq>=10)&(freq<=220);hc,hs,_,_=FR.frfs(fn,ze,co,freq,FS,N);hc/=scale;hs/=scale;hn=np.fft.rfft(v[0].astype(np.float64))*DT/J4[0]
   assert np.max(abs(hn-FR.frfs(fn,ze,co,freq,FS,N)[2]/scale))<1e-5*max(1.,abs(hn).max())
   refs.append(np.stack([hc,hs,hn]));F=J4/DT;denom=np.sum(F*F)
   freq05=np.fft.rfftfreq(256,DT);shortmask=(freq05>=10)&(freq05<=220);hc05=FR.frfs(fn,ze,co,freq05,FS,256)[0]/scale
   block_frfs={'observed':[],'D':[]};sample_rows=[]
   for block in range(4):
    for method,arr in [('observed',y[block].astype(np.float64)),('D',Dhat[block].astype(np.float64))]:
     spectra=np.fft.rfft(arr,axis=-1);h=np.sum(F[:,None]*spectra,axis=0)/denom;block_frfs[method].append(h)
     e=arr-v;wave.append({'domain':domain,'structure':name,'block':block,'method':method,'MSE_v':float(np.mean(e*e)),'NRMSE_v':math.sqrt(float(np.mean(e*e))/float(np.mean(v*v)))})
     for refname,ref in [('finite_clean',hn),('sampled_infinite',hs),('continuous',hc)]:
      z=frf_metrics(h,ref,mask,freq,fn);metrics.append({'domain':domain,'structure':name,'block':block,'method':method,'reference':refname,'grid_id':'native_4s_0p25Hz','E2':z['relative_complex_MSE'],'E1':math.sqrt(z['relative_complex_MSE']),'magnitude_E2':z['relative_magnitude_MSE'],'phase_RMS_rad':z['phase_RMS_radian'],'phase_valid_points':z['phase_valid_points'],'Voronoi_equal_E2':z['equal_weight_Voronoi_relative_complex_MSE'],'Voronoi_json':json.dumps(z['Voronoi'])})
     for j in range(4):
      hj=np.fft.rfft(arr[j])*DT/J4[j];jdiag.append({'domain':domain,'structure':name,'block':block,'method':method,'J':float(J4[j]),'E2_single_impact_to_finite':FR.e2native(hj[mask],hn[mask])})
     if method=='observed':
      h05=np.sum(F[:,None]*np.fft.rfft(arr[:,:256],axis=-1),axis=0)/denom
      metrics.append({'domain':domain,'structure':name,'block':block,'method':'observed_0p5s_auxiliary','reference':'continuous','grid_id':'native_0p5s_2Hz','E2':FR.e2native(h05[shortmask],hc05[shortmask]),'E1':math.sqrt(FR.e2native(h05[shortmask],hc05[shortmask]))})
     for refname,ref in [('sampled_infinite',hs),('continuous',hc)]:
      a=h-hn;b=hn-ref;num=float(np.sum(abs(a[mask]+b[mask])**2));de=float(np.sum(abs(ref[mask])**2));cx=2*np.real(np.vdot(b[mask],a[mask]))/de
      cross.append({'domain':domain,'structure':name,'block':block,'method':method,'reference':refname,'E2_to_reference':num/de,'E2_D_minus_finite':float(np.sum(abs(a[mask])**2)/de),'E2_finite_minus_reference':float(np.sum(abs(b[mask])**2)/de),'cross_term':float(cx)})
   for method in ['observed','D']:
    arr=np.stack(block_frfs[method])[:,mask];ref=hn[mask];avg=arr.mean(0);de=float(np.sum(abs(ref)**2));B2=float(np.sum(abs(avg-ref)**2)/de);V=float(np.mean(np.sum(abs(arr-avg)**2,axis=1))/de);R=float(np.mean(np.sum(abs(arr-ref)**2,axis=1))/de);assert abs(R-B2-V)<1e-10
    bias.append({'domain':domain,'structure':name,'method':method,'B2_4block':B2,'V_4block':V,'R_4block':R,'not_population_bias':True})
   global_index+=1
 # Compact arrays preserve actual FP32 input/output; scoring used FP64 FFT only.
 npz('FRF_COMPLEX_PER_STRUCTURE_BLOCK.npz',random_observed=np.stack(records[:8]),random_D=np.stack(preds[:8]),fixed_observed=np.stack(records[8:]),fixed_D=np.stack(preds[8:]),references=np.stack(refs),freq=np.fft.rfftfreq(N,DT))
 csvrows('FRF_REFERENCE_AND_GAIN_PHASE_METRICS.csv',metrics+jdiag+wave);csvrows('FRF_BIAS_VARIANCE_AND_CROSS_TERM.csv',bias+cross)
 return metrics,bias,wave

def final_report(step,status):
 if step!=1000:return
 manifest=read(D/'CHECKPOINT_MANIFEST.json');p=Path(manifest['checkpoints'][-1]['path']);assert sha(p)==manifest['checkpoints'][-1]['sha256'];ck=torch.load(p,map_location='cpu',weights_only=False)
 net=core.PreconditionedScore(MODELCFG,1.).cuda().eval();net.load_state_dict(ck['ema']);scale=ck['scale_v2']
 if (D/'SCORE_AND_D_METRICS.csv').exists():
  with (D/'SCORE_AND_D_METRICS.csv').open(encoding='utf-8-sig',newline='') as f:saved=list(csv.DictReader(f))
  risk=[{'sigma':float(r['sigma']),'value':float(r['value'])} for r in saved if r.get('metric')=='delta_risk_vs_q0']
  wave=[{k:(float(v) if k in ['MSE_v','NRMSE_v','H_MSE_over_N','normal_MSE_over_N'] else v) for k,v in r.items()} for r in saved if r.get('method') in ('observed','D')]
  assert len(risk)==128*len(SIG) and len(wave)==256
 else:risk,wave=score_p2(net)
 frf,bias,fwave=frf_score(net,scale)
 lines=['# 纯机械先验V2：4秒整窗轻量试训','',f'**目标clean=v已落实；实际正式更新{step}/1000，训练实例{step*8}；EMA终点评分。旧权重未加载，新SDE和模态拟合均为0。**','', '本分布的J为带随机符号的对数均匀冲量，给定结构并非高斯；使用标准稳定DSM标签。4秒记录无法覆盖F4全部衰减，也不意味着完整长记录后验成立。','', '## 匹配P2（128独立结构）','', '|σ|相对q=0的DSM风险差（负为改善）|','|---:|---:|']
 for s in SIG:
  vals=[r['value'] for r in risk if r['sigma']==s];lines.append(f'|{s:g}|{np.mean(vals):.6g}|')
 lines+=['','单条DSM标签不是解析边缘Score；该风险差是有限样本估计。','', '|方法|MSE_v|NRMSE|H空间误差/N|正交补误差/N|','|---|---:|---:|---:|---:|']
 for name in ['observed','D']:
  rr=[r for r in wave if r['method']==name];lines.append(f"|{name}|{np.mean([r['MSE_v'] for r in rr]):.6g}|{np.mean([r['NRMSE_v'] for r in rr]):.6g}|{np.mean([r['H_MSE_over_N'] for r in rr]):.6g}|{np.mean([r['normal_MSE_over_N'] for r in rr]):.6g}|")
 lines+=['','## 4秒复FRF：有限窗参照，原生0.25Hz频点','', '|域|结构|原始H1 E2|D后H1 E2|D−原始|','|---|---|---:|---:|---:|']
 for domain,count in [('random',8),('fixed',6)]:
  for i in range(count):
   name=f'R{i}' if domain=='random' else FR.SYSTEMS[i][0];rr=[r for r in frf if r['domain']==domain and r['structure']==name and r['reference']=='finite_clean' and r['grid_id']=='native_4s_0p25Hz'];a=np.mean([r['E2'] for r in rr if r['method']=='observed']);b=np.mean([r['E2'] for r in rr if r['method']=='D']);lines.append(f'|{domain}|{name}|{a:.6g}|{b:.6g}|{b-a:+.6g}|')
 lines+=['','随机域8个结构和每结构4块有限噪声，只支持轻量描述；所有不利案例在上表保留。相对采样无限与连续参照、局部Voronoi、相位掩码、各J及0.5秒辅助见CSV。B²+V和与真实参照的交叉项见另表；不得将相对有限窗改善说成完整FRF修复。','', '本轮无后验路径、CRPS、模态参数辨识或真实锤击验证。训练正常达到1000步不等于Score质量验收；quality_accepted不变。']
 (D/'PURE_V2_4S_PILOT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 (D/'REVIEW_SUMMARY.md').write_text('\n'.join(lines[:9])+'\n\n完整结果见PURE_V2_4S_PILOT_REPORT.md。\n',encoding='utf8')
 js('COMPUTE_ACCOUNTING.json',{'state':'completed','training_updates':1000,'training_instances':8000,'preflight_equivalent_records':8,'isolated_recovery_control_updates':3,'new_SDE_paths':0,'new_modal_fits':0,'model_forward_confirmation_equivalent':128*6+128+224,'dev_forward_equivalent':128*6*3,'partial_failed_FRF_forward_equivalent':16,'total_dev_confirmation_equivalent_actual':128*6*3+128*6+128+224+16,'checkpoint':str(p),'checkpoint_sha':sha(p),'quality_accepted':'unchanged'})
 js('status.json',{'state':'completed','training_updates':1000,'seen':8000,'report':str(D/'PURE_V2_4S_PILOT_REPORT.md'),'checkpoint':str(p),'quality_accepted':'unchanged','time':time.time()})

def main():
 if '--control-only' in sys.argv:recovery_control();return
 if '--score-only' in sys.argv:
  backend();final_report(1000,'completed_training');print(json.dumps({'state':'completed','report':str(D/'PURE_V2_4S_PILOT_REPORT.md')}));return
 if '--resume' in sys.argv:
  backend();law=Law();scale=read(D/'SCALE_V2_CALIBRATION.json')['scale_v2'];torch.manual_seed(int(np.random.SeedSequence([ROOTSEED,24]).generate_state(1)[0]));net=core.PreconditionedScore(MODELCFG,1.).cuda()
 elif '--train-prepared' in sys.argv:
  backend();m=read(D/'RNG_STREAM_MANIFEST.json')
  assert sha(D/'V2_DEVELOPMENT.npz')==m['data_sha']['development'] and sha(D/'V2_MATCHED_CONFIRMATION.npz')==m['data_sha']['matched'] and sha(D/'V2_FRF_CONFIRMATION.npz')==m['data_sha']['FRF']
  law=Law();scale=read(D/'SCALE_V2_CALIBRATION.json')['scale_v2'];torch.manual_seed(int(np.random.SeedSequence([ROOTSEED,24]).generate_state(1)[0]));net=core.PreconditionedScore(MODELCFG,1.).cuda()
  assert model_hash(net)==read(D/'MODEL_PREFLIGHT_AND_RESOURCE.json')['model_initial_sha']
 else:law,scale,net=setup()
 if '--prepare-only' in sys.argv:
  js('status.json',{'state':'preflight_passed','formal_updates':0,'time':time.time()});print('preflight_passed',flush=True);return
 net,ema,step,status=train(law,scale,net)
 if step<1000:
  print(json.dumps({'state':status,'step':step,'confirmation':'sealed'}));return
 final_report(step,status)
 print(json.dumps({'state':'completed','step':step,'report':str(D/'PURE_V2_4S_PILOT_REPORT.md')}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as ex:
  js('ERROR.json',{'state':'failed','error':repr(ex),'traceback':traceback.format_exc(),'time':time.time(),'checkpoint_preserved':True});js('status.json',{'state':'failed','error':repr(ex),'time':time.time()});raise
