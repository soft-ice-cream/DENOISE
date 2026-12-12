"""Frozen hammer posterior readout and synthetic transfer validation (V2)."""
from __future__ import annotations
import argparse,csv,datetime,hashlib,importlib.util,json,math,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

D=Path(__file__).resolve().parent;ROOT=D.parents[1];OLD=ROOT/'experiments/hammer_denoising_failure_inventory_v1'
sys.path=[p for p in sys.path if Path(p).resolve()!=D]
spec=importlib.util.spec_from_file_location('hammer_inventory_v1',OLD/'run.py');V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
S=V.S;E=V.E;N=2048;FS=512;RHO=.003;TAUS=(.01,.05,.1);SEED=731275211
STAGES=('audit','toy_bridge','data','iid_risk','posterior_readout','convergence','synthetic_frf','wavelet_mapping','confirm','report')
def sha(path):return V.sha(path)
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng(*purpose):return np.random.default_rng(np.random.SeedSequence([SEED,*purpose]))
def put(path,obj):
 f=D/path;f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 for k in range(6):
  try:os.replace(tmp,f);return
  except PermissionError:
   if k==5:raise
   time.sleep(.05*(k+1))
def get(path):return json.loads((D/path).read_text(encoding='utf8'))
def rows(path,data):
 if not data:return
 f=D/path;f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
 os.replace(tmp,f)
def readrows(path):
 with (D/path).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def npz(path,**data):
 f=D/path;f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp')
 with tmp.open('wb') as h:np.savez_compressed(h,**data)
 os.replace(tmp,f);return sha(f)
def event(stage,state,detail=None):
 with (D/'TIMING_LOG.jsonl').open('a',encoding='utf8') as h:h.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':stage,'state':state,'detail':detail},ensure_ascii=False,allow_nan=False)+'\n')
def status(stage,state,assets=()):
 z=get('RUN_STATUS.json');z[stage]={'state':state,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'assets':{str(p):sha(D/p) for p in assets}};put('RUN_STATUS.json',z)
def charge(**values):
 z=get('COMPUTE_LEDGER.json');limits=get('RESOURCE_PLAN.json')['limits']
 for k,v in values.items():z[k]=z.get(k,0)+int(v)
 assert z['optimizer_updates']==0 and z['path_forward_equivalents']<=limits['path_forward_equivalents'] and z['ordinary_forward_equivalents']<=limits['ordinary_forward_equivalents']
 put('COMPUTE_LEDGER.json',z)
def source_hashes():
 p=[S.C.CK,E.ckpath('DSM_MATCHED',0,8000),ROOT/'train_score.py',ROOT/'diagnostics/cross_scale_martingale_pilot_v1/FROZEN_GENERATOR_ASSETS/pilot.py',ROOT/'diagnostics/cross_scale_martingale_pilot_v1/seal.py',ROOT/'diagnostics/corrected_sigma_single_impact_posterior_v1/posterior_common.py',OLD/'run.py',OLD/'PROTOCOL_LOCKED.json',OLD/'DATA_MANIFESTS/DEV.npz',OLD/'DATA_MANIFESTS/CONFIRM.npz']
 return {str(x.relative_to(ROOT)):sha(x) for x in p}
def check_source():assert source_hashes()==get('SOURCE_IDENTITIES.json')['files'],'source SHA changed'
def backend():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available();return {'python':sys.version.split()[0],'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'precision':'FP32 MATH attention, no autocast, TF32 off'}
def net():
 z=S.C.source();n=S.C.model(z['ema'],device='cuda').eval().requires_grad_(False)
 assert E.M.B.B.L.R.parameter_hash(n.state_dict())==S.C.EMA_SHA
 return n
def q_tensor(n,u,sigma):
 s=torch.as_tensor(sigma,dtype=torch.float32,device=u.device)
 if s.ndim==0:s=s.expand(len(u))
 a=s[:,None].square()+n.sigma_data**2
 f=n.raw(u[:,None],s)[:,0]
 return -s[:,None]*u/a+(n.sigma_data/a.sqrt())*f
def q_np(n,u,sigma,batch=32):
 out=[]
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for j in range(0,len(u),batch):out.append(q_tensor(n,torch.as_tensor(u[j:j+batch],device='cuda',dtype=torch.float32),sigma).cpu().numpy())
 return np.concatenate(out)
def D_np(n,u,sigma,batch=32):return (np.asarray(u,np.float32)+np.float32(sigma)*q_np(n,u,sigma,batch)).astype(np.float32)
def grid(tau,steps):
 assert tau>RHO and steps in (256,512)
 if tau>.01:
  half=steps//2;v=np.r_[np.geomspace(tau*tau,.01**2,half+1),np.geomspace(.01**2,RHO**2,half+1)[1:]]
 else:v=np.geomspace(tau*tau,RHO**2,steps+1)
 assert len(v)==steps+1 and np.all(np.diff(v)<0);return v
def boot(v,branch,reps=2000,seed=1):
 v=np.asarray(v,float);b=np.asarray(branch);a=np.flatnonzero(b=='local');c=np.flatnonzero(b=='global');r=rng(900,seed);out=[]
 for _ in range(reps):out.append(float(np.mean(v[np.r_[r.choice(a,len(a),replace=True),r.choice(c,len(c),replace=True)]])))
 return [float(x) for x in np.quantile(out,[.025,.975])]
def model_state_hash(n):return E.M.B.B.L.R.parameter_hash(n.state_dict())
def audit():
 if (D/'PROTOCOL_LOCKED.json').exists():check_source();return 'CACHED'
 assert Path.cwd()==ROOT;hw=backend();assert sha(S.C.CK)=='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7';assert sha(E.ckpath('DSM_MATCHED',0,8000))=='cc0b4c4b87fdce43b90cca12a6fbb83b6c81878dd777f6c7ee816b4a63a06736'
 n=net();x,branch,_=S.clean(2,9919);u=(x+.05*rng(800).standard_normal(x.shape,dtype=np.float32)).astype(np.float32)
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  _=q_np(n,u,.05);torch.cuda.synchronize();start=time.perf_counter()
  for k in range(8):_=q_np(n,np.tile(u[:1],(32,1)),.05)
  torch.cuda.synchronize();step=(time.perf_counter()-start)/8
  d=D_np(n,u,.05);assert np.isfinite(d).all()
 benchmark={'batch32_forward_seconds':step,'estimated_level_A_path_seconds':step*(1179648/32),'peak_gpu_bytes':int(torch.cuda.max_memory_allocated()),'clean2_rms':float(np.sqrt(np.mean(x*x))),'hardware':hw}
 level='A' if benchmark['estimated_level_A_path_seconds']<3*3600 and benchmark['peak_gpu_bytes']<7_500_000_000 else ('B' if benchmark['estimated_level_A_path_seconds']<6*3600 else 'C')
 design={'A':(8,16,2,32),'B':(8,16,1,32),'C':(4,8,1,16)};nd,nc,nobs,M=design[level]
 prot={'locked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'uuid':uuid.uuid4().hex,'root_seed':SEED,'level':level,'path_DEV_parents':nd,'path_CONFIRM_parents':nc,'path_observations_per_parent_tau':nobs,'paths_per_observation':M,'steps':256,'rho':RHO,'tau':TAUS,'iid_DEV_parents':64,'iid_CONFIRM_parents':128,'iid_epsilon_per_parent_tau':32,'coarse_fine_DEV_y_per_tau':4 if level!='C' else 2,'fine_paths':16 if level!='C' else 8,'fine_steps':512,'MC_prefixes':[8,16,32] if M>=32 else [8,16],'FRF_DEV_systems':8,'FRF_CONFIRM_systems':16,'FRF_strikes':4,'FRF_iid_noise_repeat':16,'FRF_posterior_confirm_systems':4,'FRF_posterior_tau':.05,'FRF_posterior_noise_repeat':2,'FRF_posterior_paths':16,'FRF_posterior_steps':256,'model':'BASE20 EMA only','source':source_hashes(),'method_order':['noisy','ONE_STEP_D','TRUNCATED_MEAN','TERMINAL_D_MEAN','BRIDGE_MEAN'],'sample_rule':'within-branch clean-row SHA sort; first balanced parents; independent epsilon index0..; CONFIRM sealed before DEV results and opened only at confirm stage','decision_rule':'predeclared endpoint D versus truncated mean and one-step D; no post-hoc readout selection','fallback':'on approaching caps, stop full paired local/global observation groups and mark PARTIAL; preserve finished assets'}
 assert level=='A' or benchmark['estimated_level_A_path_seconds']>=3*3600 or benchmark['peak_gpu_bytes']>=7_500_000_000
 ids={'files':source_hashes(),'BASE20_ema_parameter_sha256':S.C.EMA_SHA,'checkpoint_step':20000,'scale':float(E.M.SCALE),'sigma_data':n.sigma_data,'N':N,'fs_hz':FS,'raw_coordinate':'source h multiplied by JREF and divided by global SCALE; inverse normalized-to-raw multiplies SCALE/JREF for unit h','Git_HEAD':'none; repository has no commits as previously verified'}
 put('SOURCE_IDENTITIES.json',ids);put('PROTOCOL_LOCKED.json',prot)
 put('DATA_MANIFEST.json',{'new_DEV_clean_purpose':1101,'new_CONFIRM_clean_purpose':1201,'new_DEV_eps_purpose':1102,'new_CONFIRM_eps_purpose':1202,'FRF_DEV_purpose':1301,'FRF_CONFIRM_purpose':1401,'FRF_noise_purposes':[1302,1402],'independence':'separate SeedSequence purposes for parent and noise; cross-set SHA collision check; no old CONFIRM reused','DEV_CONFRIM_access':'CONFIRM response outcomes only after dev stages locked; data asset generated before results'})
 put('RESOURCE_PLAN.json',{'benchmark':benchmark,'level':level,'limits':{'path_forward_equivalents':2_000_000,'ordinary_forward_equivalents':60_000,'wall_seconds':14_400},'remaining_for_report_seconds':900,'main_path_equivalents':(nd+nc)*nobs*3*M*256,'fine_extra_equivalents':3*prot['coarse_fine_DEV_y_per_tau']*prot['fine_paths']*512,'FRF_path_cap_equivalents':131072,'ledger_counts_before_first_result':{'ordinary':10,'path':0},'model_first_last_state_identity_required':True})
 put('COMPUTE_LEDGER.json',{'optimizer_updates':0,'ordinary_forward_equivalents':10,'path_forward_equivalents':0,'toy_paths':0,'failed_attempts':0,'peak_gpu_bytes':benchmark['peak_gpu_bytes']})
 put('RUN_STATUS.json',{k:{'state':'PENDING','assets':{}} for k in STAGES});put('RUN_MANIFEST.json',{'interpreter':sys.executable,'cwd':str(Path.cwd()),'start_utc':prot['locked_utc'],'hardware':hw,'source_model_state_hash_at_start':model_state_hash(n)})
 (D/'METHOD_CONTRACT.md').write_text('# Method contract\n\n`ONE_STEP_D=D_tau(y)`；`TRUNCATED_MEAN=mean_m z_m`；`TERMINAL_D_MEAN=mean_m D_rho(z_m)`，逐路径读出后再平均；`BRIDGE_MEAN=(mean_m z_m-a y)/(1-a)`，a=rho²/tau²。后三者共用同一随机路径。终点D是clean条件均值近似，不是clean随机样本。固定y由本轮加性白Gaussian观测生成；模型只输入当前状态与sigma。反向Euler在v=sigma²下降时使用`u_next=u+Δv*s_theta(u,sigma)+sqrt(Δv)xi`；止于rho=.003，绝不调用sigma更低的网络。\n',encoding='utf8')
 (D/'METRIC_CONTRACT.md').write_text('# Metric contract\n\n主响应风险是2048点MSE；主复谱为矩形窗DFT、双边等价缩放、10–220Hz完整带的复数平方误差。Parseval核验用完整频率域。相位只在clean预锁定可靠频点报告。父结构为独立bootstrap单位；R=32独立epsilon，路径数M仅是给定同一y的MC次数。复谱FRF要求相同已知输入、相同窗和非零分母；理想冲量合成与实测FRF分开。没有加速度/位移物理校准时保留归一化响应单位。\n',encoding='utf8')
 status('audit','DONE',['SOURCE_IDENTITIES.json','PROTOCOL_LOCKED.json','DATA_MANIFEST.json','RESOURCE_PLAN.json','METHOD_CONTRACT.md','METRIC_CONTRACT.md','RUN_MANIFEST.json']);return {'level':level,'benchmark':benchmark}
def toy_bridge():
 rules={'gaussian_paths':4096,'mixture_paths':8192,'fine_steps':512,'coarse_steps':256,'thresholds':{'mean_standard_errors_plus_discretization':5,'covariance_relative_Frobenius':.12,'bridge_identity_abs':1e-12,'coupled_increment_abs':1e-12,'variance_gap_min_fraction':.05},'seed_purposes':[2101,2102,2103,2104],'note':'thresholds fixed before toy draws; terminal D estimates clean conditional mean, not full posterior variance'}
 put('TOY_BRIDGE_TESTS/protocol.json',rules);r=rng(2101);C=np.array([[.04,.012],[.012,.7]]);tau=.1;rho=.05;y=np.array([.13,-.41]);a=(rho/tau)**2;T=C+tau*tau*np.eye(2);mu=C@np.linalg.solve(T,y);cov=C-C@np.linalg.solve(T,C);mur=(1-a)*mu+a*y;covr=(1-a)**2*cov+rho*rho*(1-a)*np.eye(2)
 assert np.allclose(y-tau*tau*np.linalg.solve(T,y),mu,atol=1e-13)
 zexact=r.multivariate_normal(mur,covr,rules['gaussian_paths']);xpost=r.multivariate_normal(mu,cov,rules['gaussian_paths']);br=(zexact.mean(0)-a*y)/(1-a)
 v=np.geomspace(tau*tau,rho*rho,513);inc=r.standard_normal((512,rules['gaussian_paths'],2))*np.sqrt(-np.diff(v))[:,None,None];co=inc.reshape(256,2,rules['gaussian_paths'],2).sum(1);assert np.max(np.abs(co-inc.reshape(256,2,rules['gaussian_paths'],2).sum(1)))==0
 def march_gauss(grid,noise):
  z=np.tile(y,(rules['gaussian_paths'],1))
  for j in range(len(grid)-1):z=z-(grid[j]-grid[j+1])*np.linalg.solve(C+grid[j]*np.eye(2),z.T).T+noise[j]
  return z
 zfine=march_gauss(v,inc);zcoarse=march_gauss(v[::2],co);Dfine=zfine-rho*rho*np.linalg.solve(C+rho*rho*np.eye(2),zfine.T).T
 n=len(zfine);sem=np.sqrt(np.diag(covr)/n);gz=float(np.max(np.abs((zfine.mean(0)-mur)/sem)));gc=float(np.linalg.norm(np.cov(zfine.T)-covr)/np.linalg.norm(covr));gbridge=float(np.max(np.abs(br-mu)));gd=float(np.max(np.abs(Dfine.mean(0)-mu)));ggrid=float(np.max(np.abs(zfine.mean(0)-zcoarse.mean(0))))
 # Non-Gaussian scalar two-component mixture; all posterior weights use logsumexp.
 means=np.array([-.35,.45]);prior_var=np.array([.008,.02]);pi=np.array([.55,.45]);mtau=.3;mrho=.15;my=np.array([.1]);ma=(mrho/mtau)**2;M=rules['mixture_paths'];rm=rng(2102)
 def mscore(z,s):
  z=np.asarray(z,float).reshape(-1,1);vv=prior_var[None,:]+s*s;lw=np.log(pi)[None,:]-.5*np.log(2*np.pi*vv)-.5*(z-means[None,:])**2/vv;resp=np.exp(lw-logsumexp(lw,axis=1,keepdims=True));return -np.sum(resp*(z-means[None,:])/vv,axis=1)
 lw=np.log(pi)-.5*np.log(2*np.pi*(prior_var+mtau*mtau))-.5*(my[0]-means)**2/(prior_var+mtau*mtau);weight=np.exp(lw-logsumexp(lw));post_mu=means+prior_var/(prior_var+mtau*mtau)*(my[0]-means);post_var=prior_var*mtau*mtau/(prior_var+mtau*mtau);mumu=float(weight@post_mu);mucov=float(weight@(post_var+(post_mu-mumu)**2));assert abs(my[0]+mtau*mtau*mscore(my,mtau)[0]-mumu)<1e-12
 mid_mu=(1-ma)*post_mu+ma*my[0];mid_var=(1-ma)**2*post_var+mrho*mrho*(1-ma);meanrho=float(weight@mid_mu);covrho=float(weight@(mid_var+(mid_mu-meanrho)**2));assert abs(meanrho-((1-ma)*mumu+ma*my[0]))<1e-13
 comp=rm.choice(2,size=M,p=weight);xtrue=rm.normal(post_mu[comp],np.sqrt(post_var[comp]));ztruth=(1-ma)*xtrue+ma*my[0]+rm.normal(0,mrho*math.sqrt(1-ma),M)
 v2=np.geomspace(mtau*mtau,mrho*mrho,513);noise=rm.standard_normal((512,M))*np.sqrt(-np.diff(v2))[:,None];z=np.full(M,my[0]);zc=z.copy()
 for j in range(512):z=z+(v2[j]-v2[j+1])*mscore(z,math.sqrt(v2[j]))+noise[j]
 coarse=noise.reshape(256,2,M).sum(1)
 for j in range(256):zc=zc+(v2[2*j]-v2[2*j+2])*mscore(zc,math.sqrt(v2[2*j]))+coarse[j]
 terminal=z+mrho*mrho*mscore(z,mrho);bridge=(z-ma*my[0])/(1-ma);variance_gap=float((mucov-np.var(terminal,ddof=1))/mucov);msd=float(np.mean(terminal)-mumu);mbr=float(np.mean(bridge)-mumu);mz=float(np.mean(z)-meanrho);mcov=float(np.var(z,ddof=1));mse=math.sqrt(covrho/M)
 # Corrected mixture draw at rho and SDE draw must both have the same conditional moments.
 results={'gaussian':{'C':C.tolist(),'tau':tau,'rho':rho,'a':a,'exact_clean_mean':mu.tolist(),'exact_clean_cov':cov.tolist(),'exact_rho_mean':mur.tolist(),'exact_rho_cov':covr.tolist(),'exact_draw_rho_mean':zexact.mean(0).tolist(),'SDE_rho_mean':zfine.mean(0).tolist(),'SDE_rho_cov':np.cov(zfine.T).tolist(),'SDE_mean_max_SE':gz,'SDE_cov_relative_error':gc,'terminal_D_mean':Dfine.mean(0).tolist(),'bridge_mean':br.tolist(),'fine_coarse_mean_max_abs':ggrid,'terminal_D_sample_var_trace':float(np.trace(np.cov(Dfine.T))),'clean_posterior_var_trace':float(np.trace(cov))},'mixture':{'means':means.tolist(),'component_variances':prior_var.tolist(),'weights':pi.tolist(),'tau':mtau,'rho':mrho,'a':ma,'posterior_responsibilities':weight.tolist(),'exact_clean_mean':mumu,'exact_clean_variance':mucov,'exact_rho_mean':meanrho,'exact_rho_variance':covrho,'exact_rho_sample_mean':float(np.mean(ztruth)),'SDE_rho_mean':float(np.mean(z)),'SDE_rho_variance':mcov,'SDE_rho_mean_SE':mse,'terminal_D_mean':float(np.mean(terminal)),'bridge_mean':float(np.mean(bridge)),'terminal_D_sample_variance':float(np.var(terminal,ddof=1)),'variance_gap_fraction':variance_gap,'fine_coarse_mean_abs':float(abs(z.mean()-zc.mean()))},'rules':rules}
 passed=bool(gz<5 and gc<.12 and gbridge<5*float(np.max(sem))+.004 and gd<5*float(np.max(sem))+.004 and abs(mz)<5*mse+.003 and abs(msd)<5*mse+.005 and abs(mbr)<5*mse+.005 and abs(mcov-covrho)/covrho<.12 and variance_gap>.05)
 results['pass']=passed;put('TOY_BRIDGE_TESTS/results.json',results);charge(toy_paths=rules['gaussian_paths']+M)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(1,2,figsize=(9,4));ax[0].hist(z[:,0] if z.ndim>1 else z,bins=65,density=True,alpha=.5,label='SDE mixture rho');ax[0].hist(ztruth,bins=65,density=True,histtype='step',label='exact conditional rho');ax[0].legend();ax[1].bar(['clean cov','terminal D var'],[mucov,float(np.var(terminal,ddof=1))]);ax[1].set_title('Missing clean conditional variance');fig.tight_layout();fig.savefig(D/'TOY_BRIDGE_TESTS/control.png',dpi=150);plt.close(fig)
 status('toy_bridge','DONE' if passed else 'BLOCKED',['TOY_BRIDGE_TESTS/protocol.json','TOY_BRIDGE_TESTS/results.json','TOY_BRIDGE_TESTS/control.png']);return {'pass':passed,'mixture_gap':variance_gap}
def data():
 prot=get('PROTOCOL_LOCKED.json');plan=get('DATA_MANIFEST.json');ident=[];allrows=[]
 for name,n,pclean,peps in [('DEV',64,plan['new_DEV_clean_purpose'],plan['new_DEV_eps_purpose']),('CONFIRM',128,plan['new_CONFIRM_clean_purpose'],plan['new_CONFIRM_eps_purpose'])]:
  x,b,truth=S.clean(n,pclean);eps=rng(peps).standard_normal((n,32,N),dtype=np.float32)
  assert x.shape==(n,N) and np.all(x[:,0]==0) and int(np.sum(b=='local'))==n//2 and np.isfinite(x).all() and np.isfinite(eps).all()
  ids=np.array([f'{name}_{i:03d}' for i in range(n)]);file=f'DATA/{name}.npz';h=npz(file,x=x,branch=b,truth_json=truth,epsilon=eps,sample_id=ids)
  ident.append({'split':name,'sha256':h,'clean_sha256':arrsha(x),'epsilon_sha256':arrsha(eps),'n_parent':n,'n_local':n//2,'n_global':n//2,'epsilon_per_parent':32,'clean_seed_purpose':pclean,'noise_seed_purpose':peps,'file':file})
  allrows.extend((name,arrsha(x[i])) for i in range(n))
 # Historical source arrays are used for identity collision checks, never as fresh confirmation.
 old=[]
 for name in ('DEV','CONFIRM'):
  with np.load(OLD/f'DATA_MANIFESTS/{name}.npz',allow_pickle=False) as a:old.extend(arrsha(x) for x in a['x'])
 assert len(set(h for _,h in allrows))==192 and not (set(h for _,h in allrows)&set(old))
 selected={}
 for name in ('DEV','CONFIRM'):
  a=np.load(D/f'DATA/{name}.npz',allow_pickle=False);b=a['branch'];x=a['x'];per=prot['path_DEV_parents'] if name=='DEV' else prot['path_CONFIRM_parents'];chosen=[]
  for branch in ('local','global'):
   cand=[i for i in range(len(x)) if b[i]==branch];chosen+=sorted(cand,key=lambda i:arrsha(x[i]))[:per//2]
  assert len(chosen)==per and int(np.sum(b[chosen]=='local'))==per//2
  selected[name]=[{'index':int(i),'sample_id':str(a['sample_id'][i]),'branch':str(b[i]),'clean_sha256':arrsha(x[i])} for i in chosen]
 put('DATA/PATH_SELECTION.json',selected)
 # The original physical source is an ideal displacement impulse response; construct its matched discrete force before output.
 law=S.C.M.B.P.Law();J=np.asarray(S.C.J,np.float64);assert J.shape==(4,);frf=[]
 for name,n,pclean,pnoise in [('DEV',8,plan['FRF_DEV_purpose'],1302),('CONFIRM',16,plan['FRF_CONFIRM_purpose'],1402)]:
  r=S.C.rng(pclean);theta=law.theta(r,n);h,detail=law.h(theta,r);clean=(h[:,None,:]*J[None,:,None]/E.M.SCALE).astype(np.float32);force=np.zeros_like(clean);force[:,:,0]=(J[None,:]*FS).astype(np.float32)
  noise=rng(pnoise).standard_normal((n,4,16,3,N),dtype=np.float32);branch=np.array([t['source'] for t in theta]);assert np.sum(branch=='local')==n//2
  truth=np.array([json.dumps({'m':len(z['f']),'f':np.asarray(z['f']).tolist(),'zeta':np.asarray(z['zeta']).tolist(),'beta':np.asarray(z['beta']).tolist(),'gamma':np.asarray(z['gamma']).tolist(),'source':str(branch[i])}) for i,z in enumerate(detail)])
  ids=np.array([f'FRF_{name}_{i:03d}' for i in range(n)]);f=f'DATA/FRF_{name}.npz';hash_=npz(f,force=force,clean=clean,noise=noise,branch=branch,truth_json=truth,sample_id=ids,J=J)
  frf.append({'split':name,'file':f,'sha256':hash_,'clean_sha256':arrsha(clean),'force_sha256':arrsha(force),'noise_sha256':arrsha(noise),'n_system':n,'strikes':4,'independent_noise_per_strike_tau':16,'system_purpose':pclean,'noise_purpose':pnoise,'force_convention':'f[0]=J*FS, impulse area sum(f)/FS=J; normalized displacement-like output J*h/SCALE; not measured force or calibrated acceleration'})
 put('DATA/identities.json',{'response':ident,'historical_clean_rows_compared':len(old),'new_historical_collisions':0,'path_selection':selected,'FRF':frf,'independence':'separate clean/noise SeedSequence purposes and generator draws; SHA collision check is additional, not proof of statistical independence'})
 status('data','DONE',['DATA/DEV.npz','DATA/CONFIRM.npz','DATA/FRF_DEV.npz','DATA/FRF_CONFIRM.npz','DATA/PATH_SELECTION.json','DATA/identities.json']);return {'response':ident,'FRF':frf}
def response_mse(p,x):return np.mean((p.astype(np.float64)-x[...,None,:].astype(np.float64))**2,axis=-1)
def iid_compute(split):
 a=np.load(D/f'DATA/{split}.npz',allow_pickle=False);x=a['x'];eps=a['epsilon'];branch=a['branch'];ids=a['sample_id'];nparent=len(x);net0=net();baseline_state=model_state_hash(net0);allrows=[];summ=[];outfiles=[]
 assert eps.shape==(nparent,32,N) and not np.array_equal(eps[:,0],-eps[:,1])
 freq=np.fft.rfftfreq(N,1/FS);band=(freq>=10)&(freq<=220);weight=np.ones(N//2+1);weight[1:-1]=2;low_amp=[]
 for ti,tau in enumerate(TAUS):
  y=(x[:,None,:]+np.float32(tau)*eps).astype(np.float32);flat=y.reshape(-1,N);charge(ordinary_forward_equivalents=len(flat));d=D_np(net0,flat,tau).reshape(y.shape);filt=V.smoother(flat).reshape(y.shape)
  assert np.isfinite(d).all();pred={'noisy':y,'fixed_filter':filt,'ONE_STEP_D':d};asset=f'IID_ERROR_STATISTICS/{split}_tau{tau:.3f}.npz';npz(asset,**pred,sample_id=ids,branch=branch);outfiles.append(asset)
  for name,p in pred.items():
   err=p.astype(np.float64)-x[:,None,:].astype(np.float64);mean=err.mean(axis=1);time_plug=np.mean(mean**2,axis=1);time_var=np.sum((err-mean[:,None,:])**2,axis=(1,2))/((len(eps[0])-1)*N);time_mse=np.mean(err**2,axis=(1,2));assert np.allclose(time_mse,time_plug+(31/32)*time_var,rtol=1e-10,atol=1e-13)
   ef=np.fft.rfft(err,axis=-1)/N;center=ef-ef.mean(axis=1,keepdims=True);sp_plug=np.sum(weight[band][None,:]*np.abs(ef.mean(axis=1)[:,band])**2,axis=1);sp_var=np.sum(weight[band][None,None,:]*np.abs(center[:,:,band])**2,axis=(1,2))/31;sp_mse=np.mean(np.sum(weight[band][None,None,:]*np.abs(ef[:,:,band])**2,axis=-1),axis=1)
   assert np.allclose(sp_mse,sp_plug+31/32*sp_var,rtol=1e-10,atol=1e-13)
   full_spec=np.sum(weight[None,None,:]*np.abs(ef)**2,axis=-1);assert np.allclose(full_spec,np.mean(err**2,axis=-1),rtol=1e-10,atol=1e-12)
   xf=np.fft.rfft(x.astype(float),axis=-1)/N;weak=np.empty(nparent);phase=np.empty(nparent);mask_n=np.empty(nparent,int)
   pf=np.fft.rfft(p.astype(float),axis=-1)/N
   for i in range(nparent):
    mag=np.abs(xf[i,band]);q1=np.quantile(mag,.25);q3=np.quantile(mag,.75);mask_weak=mag<=q1;mask_phase=mag>=q3
    weak[i]=float(np.mean(np.abs(pf[i][:,band][:,mask_weak]-xf[i,band][mask_weak][None,:])**2));phase[i]=float(np.mean(np.abs(np.angle(pf[i][:,band][:,mask_phase]*np.conj(xf[i,band][mask_phase])[None,:]))));mask_n[i]=int(mask_phase.sum())
   for i in range(nparent):
    allrows.append({'split':split,'parent_id':str(ids[i]),'branch':str(branch[i]),'tau':tau,'method':name,'independent_noise_R':32,'clean_rms':float(np.sqrt(np.mean(x[i].astype(float)**2))),'response_MSE':float(time_mse[i]),'response_bias2_plugin':float(time_plug[i]),'response_variance_unbiased':float(time_var[i]),'response_bias2_unbiased':float(time_plug[i]-time_var[i]/32),'complex_band_MSE':float(sp_mse[i]),'complex_band_bias2_plugin':float(sp_plug[i]),'complex_band_variance_unbiased':float(sp_var[i]),'complex_band_bias2_unbiased':float(sp_plug[i]-sp_var[i]/32),'weak_reference_complex_abs_error':float(weak[i]),'phase_abs_rad_reliable':float(phase[i]),'phase_mask_count':int(mask_n[i]),'noise_pairing':'32 independent, no antithetic'})
   summ.append({'split':split,'tau':tau,'method':name,'response_MSE':float(time_mse.mean()),'response_MSE_CI95':boot(time_mse,branch,seed=ti*10+len(name)),'complex_band_MSE':float(sp_mse.mean()),'complex_band_MSE_CI95':boot(sp_mse,branch,seed=ti*20+len(name)),'response_bias2_unbiased_mean':float(np.mean(time_plug-time_var/32)),'response_variance_unbiased_mean':float(time_var.mean()),'complex_bias2_unbiased_mean':float(np.mean(sp_plug-sp_var/32)),'complex_variance_unbiased_mean':float(sp_var.mean())})
  event('iid_'+split,'PROGRESS',{'tau':tau,'parents':nparent,'R':32})
 assert model_state_hash(net0)==baseline_state
 rows(f'IID_ERROR_STATISTICS/{split}_parent_metrics.csv',allrows);put(f'IID_ERROR_STATISTICS/{split}_summary.json',summ)
 return outfiles,allrows,summ
def iid_risk():
 files,allrows,summ=iid_compute('DEV')
 status('iid_risk','DONE',[*files,'IID_ERROR_STATISTICS/DEV_parent_metrics.csv','IID_ERROR_STATISTICS/DEV_summary.json']);return summ
def increments(tau,split_code,parent,noise_id,M):
 vf=grid(tau,512);vc=vf[::2];m=min(M,get('PROTOCOL_LOCKED.json')['fine_paths']);a=rng(3100,split_code,int(round(tau*10000)),parent,noise_id);b=rng(3101,split_code,int(round(tau*10000)),parent,noise_id)
 sa=json.dumps(a.bit_generator.state);sb=json.dumps(b.bit_generator.state);fine=a.standard_normal((512,m,N),dtype=np.float32)*np.sqrt(-np.diff(vf)).astype(np.float32)[:,None,None]
 coarse=np.empty((256,M,N),np.float32);coarse[:,:m]=fine.reshape(256,2,m,N).sum(1)
 if M>m:coarse[:,m:]=b.standard_normal((256,M-m,N),dtype=np.float32)*np.sqrt(-np.diff(vc)).astype(np.float32)[:,None,None]
 assert np.allclose(coarse[:,:m],fine.reshape(256,2,m,N).sum(1),rtol=0,atol=0)
 return vc,coarse,vf,fine,{'paired_generator_initial_state':sa,'extra_generator_initial_state':sb,'paired_generator_final_state':json.dumps(a.bit_generator.state),'extra_generator_final_state':json.dumps(b.bit_generator.state),'coarse_increments_sha256':arrsha(coarse),'fine_increments_sha256':arrsha(fine),'paired_paths':m,'max_coupling_difference':float(np.max(np.abs(coarse[:,:m]-fine.reshape(256,2,m,N).sum(1))))}
def integrate(n,y,v,inc):
 assert inc.shape==(len(v)-1,len(y),N)
 state=torch.as_tensor(y,device='cuda',dtype=torch.float32).clone()
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for j in range(len(v)-1):
   sig=math.sqrt(float(v[j]));dv=float(v[j]-v[j+1]);score=q_tensor(n,state,sig)/np.float32(sig)
   state=state+np.float32(dv)*score+torch.as_tensor(inc[j],device='cuda')
   if not bool(torch.isfinite(state).all()):raise FloatingPointError(f'path nonfinite at step {j}')
 return state.cpu().numpy()
def complex_risk(p,x):
 freq=np.fft.rfftfreq(N,1/FS);mask=(freq>=10)&(freq<=220);coef=np.fft.rfft(np.asarray(p,dtype=np.float64)-np.asarray(x,dtype=np.float64),axis=-1)/N
 return np.sum(2*np.abs(coef[...,mask])**2,axis=-1)
def path_one(split,idx,noise_id,tau,n,split_code):
 prot=get('PROTOCOL_LOCKED.json');a=np.load(D/f'DATA/{split}.npz',allow_pickle=False);x=a['x'][idx];eps=a['epsilon'][idx,noise_id];y=(x+np.float32(tau)*eps).astype(np.float32);M=prot['paths_per_observation'];vc,inc,vf,fine,rstate=increments(tau,split_code,idx,noise_id,M);charge(path_forward_equivalents=M*256,ordinary_forward_equivalents=M)
 z=integrate(n,np.tile(y,(M,1)),vc,inc);terminal=D_np(n,z,RHO,batch=32);assert np.isfinite(terminal).all();alpha=(RHO/tau)**2;truncated=z.mean(0,dtype=np.float64);terminal_mean=terminal.mean(0,dtype=np.float64);bridge=(truncated-alpha*y.astype(np.float64))/(1-alpha)
 with np.load(D/f'IID_ERROR_STATISTICS/{split}_tau{tau:.3f}.npz',allow_pickle=False) as old:one=old['ONE_STEP_D'][idx,noise_id].astype(np.float64)
 check=(y.astype(np.float64)+(1-alpha)*(one-y.astype(np.float64)));rngbridge=rng(3200,split_code,int(round(tau*10000)),idx,noise_id);zstar=((1-alpha)*x.astype(np.float64)+alpha*y.astype(np.float64)+RHO*math.sqrt(1-alpha)*rngbridge.standard_normal(N)).astype(np.float32)
 lower=np.quantile(z,.05,axis=0);upper=np.quantile(z,.95,axis=0);coverage=float(np.mean((zstar>=lower)&(zstar<=upper)));mc_se=float(np.sqrt(np.mean(z.var(0,ddof=1,dtype=np.float64)/M)));term_se=float(np.sqrt(np.mean(terminal.var(0,ddof=1,dtype=np.float64)/M)))
 name=f'{split}_tau{tau:.3f}_parent{idx:03d}_noise{noise_id:02d}';file=f'POSTERIOR_READOUT/{split}/{name}.npz';npz(file,y=y,x_clean=x,z_end=z,terminal_D=terminal,z_star=zstar,one_step_D=one.astype(np.float32),coarse_grid_v=vc.astype(np.float64),sample_id=np.array(str(a['sample_id'][idx])),branch=np.array(str(a['branch'][idx])),noise_id=np.array(noise_id),path_rng_json=np.array(json.dumps(rstate)))
 info={'split':split,'parent_id':str(a['sample_id'][idx]),'parent_index':idx,'branch':str(a['branch'][idx]),'clean_sha256':arrsha(x),'noise_id':noise_id,'tau':tau,'rho':RHO,'a':alpha,'M':M,'grid_steps':256,'asset':file,'asset_sha256':sha(D/file),'path_rng':rstate,'z_star_rng_purpose':[3200,split_code,int(round(tau*10000)),idx,noise_id],'z_star_sha256':arrsha(zstar),'positive_layer_pointwise_90pct_coverage':coverage,'rho_mean_vs_score_formula_RMS':float(np.sqrt(np.mean((truncated-check)**2))),'MC_standard_error_RMS_z':mc_se,'MC_standard_error_RMS_terminal':term_se,'rho_var_mean':float(np.mean(z.var(0,ddof=1,dtype=np.float64))),'terminal_D_var_mean':float(np.mean(terminal.var(0,ddof=1,dtype=np.float64))),'one_step_vs_terminal_mean_RMS':float(np.sqrt(np.mean((one-terminal_mean)**2)))}
 method={'noisy':y,'ONE_STEP_D':one,'TRUNCATED_MEAN':truncated,'TERMINAL_D_MEAN':terminal_mean,'BRIDGE_MEAN':bridge};res=[]
 for key,p in method.items():res.append({'split':split,'parent_id':info['parent_id'],'parent_index':idx,'branch':info['branch'],'clean_sha256':info['clean_sha256'],'noise_id':noise_id,'tau':tau,'method':key,'M':M,'time_MSE':float(np.mean((p-x.astype(np.float64))**2)),'complex_band_MSE':float(complex_risk(p,x)),'mean_signed_error':float(np.mean(p-x.astype(np.float64))),'path_asset':file})
 return info,res
def paths_split(split,n):
 prot=get('PROTOCOL_LOCKED.json');select=get('DATA/PATH_SELECTION.json')[split];code=1 if split=='DEV' else 2;index_path=f'POSTERIOR_READOUT/{split}_INDEX.json';index=get(index_path) if (D/index_path).exists() else {};records=[];state0=model_state_hash(n)
 for tau in TAUS:
  for s in select:
   for noise_id in range(prot['path_observations_per_parent_tau']):
    key=f'{tau:.3f}-{s["index"]:03d}-{noise_id:02d}'
    if key in index:
     assert sha(D/index[key]['asset'])==index[key]['asset_sha256'];continue
    info,res=path_one(split,s['index'],noise_id,tau,n,code);index[key]=info;put(index_path,index);records.extend(res)
   event('paths_'+split,'PROGRESS',{'tau':tau,'parent_id':s['sample_id'],'completed_observations':len(index)})
 assert model_state_hash(n)==state0
 # Rebuild rows from immutable per-observation assets, including previously completed observations after resume.
 allrows=[]
 for key,info in sorted(index.items()):
  with np.load(D/info['asset'],allow_pickle=False) as a:
   x=a['x_clean'].astype(float);y=a['y'].astype(float);z=a['z_end'].astype(float);tt=a['terminal_D'].astype(float);one=a['one_step_D'].astype(float);alpha=info['a'];method={'noisy':y,'ONE_STEP_D':one,'TRUNCATED_MEAN':z.mean(0),'TERMINAL_D_MEAN':tt.mean(0),'BRIDGE_MEAN':(z.mean(0)-alpha*y)/(1-alpha)}
   for name,p in method.items():allrows.append({'split':split,'parent_id':info['parent_id'],'parent_index':info['parent_index'],'branch':info['branch'],'clean_sha256':info['clean_sha256'],'noise_id':info['noise_id'],'tau':info['tau'],'method':name,'M':info['M'],'time_MSE':float(np.mean((p-x)**2)),'complex_band_MSE':float(complex_risk(p,x)),'mean_signed_error':float(np.mean(p-x)),'path_asset':info['asset']})
 rows(f'POSTERIOR_READOUT/{split}_results.csv',allrows);put(f'POSTERIOR_READOUT/{split}_summary.json',{'observations':len(index),'local_observations':sum(v['branch']=='local' for v in index.values()),'global_observations':sum(v['branch']=='global' for v in index.values()),'per_tau_expected':len(select)*prot['path_observations_per_parent_tau'],'model_state_unchanged':True})
 return index_path,allrows
def posterior_readout():
 if not get('TOY_BRIDGE_TESTS/results.json')['pass']:
  (D/'POSTERIOR_READOUT/STATUS.md').parent.mkdir(parents=True,exist_ok=True);(D/'POSTERIOR_READOUT/STATUS.md').write_text('BLOCKED: analytic toy failed.\n',encoding='utf8');status('posterior_readout','BLOCKED',['POSTERIOR_READOUT/STATUS.md']);return 'BLOCKED'
 n=net();index,results=paths_split('DEV',n)
 status('posterior_readout','DONE',[index,'POSTERIOR_READOUT/DEV_results.csv','POSTERIOR_READOUT/DEV_summary.json']);return {'observations':len(get(index)),'methods':len(results)}
def integrate_snap(n,y,v,inc,snapshot_sigmas):
 state=torch.as_tensor(y,device='cuda',dtype=torch.float32).clone();capture={};wanted={float(target):int(np.argmin(np.abs(np.sqrt(v)-target))) for target in snapshot_sigmas}
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for j in range(len(v)-1):
   sig=math.sqrt(float(v[j]));dv=float(v[j]-v[j+1]);state=state+np.float32(dv/sig)*q_tensor(n,state,sig)+torch.as_tensor(inc[j],device='cuda')
   for target,k in wanted.items():
    if j+1==k:capture[str(target)]={'actual_sigma':float(math.sqrt(v[k])),'state':state.cpu().numpy()}
 return state.cpu().numpy(),capture
def convergence():
 prot=get('PROTOCOL_LOCKED.json');select=get('DATA/PATH_SELECTION.json')['DEV'];take=select[:2]+select[len(select)//2:len(select)//2+2];plan={'selected_parent_ids':[v['sample_id'] for v in take],'noise_id':0,'all_tau':TAUS,'fine_paths':prot['fine_paths'],'fine_steps':512,'sections':{'.010':[.005],'.050':[.01,.005],'.100':[.01,.005]},'MC_prefixes':prot['MC_prefixes'],'candidate_rule':'first two by SHA in each branch; not selected by errors'};put('CONVERGENCE/protocol.json',plan)
 idx=get('POSTERIOR_READOUT/DEV_INDEX.json');n=net();initial=model_state_hash(n);r=[];mc=[];assets=[];couple=[]
 for tau in TAUS:
  for s in take:
   key=f'{tau:.3f}-{s["index"]:03d}-00';info=idx[key];a=np.load(D/info['asset'],allow_pickle=False);y=a['y'];x=a['x_clean'];coarse=a['z_end'];tcoarse=a['terminal_D'];one=a['one_step_D'];M=prot['fine_paths'];vc,co,vf,fin,rs=increments(tau,1,s['index'],0,prot['paths_per_observation']);assert rs['coarse_increments_sha256']==info['path_rng']['coarse_increments_sha256']
   assert np.array_equal(vc,a['coarse_grid_v']);assert rs['max_coupling_difference']==0
   targets=plan['sections'][f'{tau:.3f}'[1:]];charge(path_forward_equivalents=M*512,ordinary_forward_equivalents=M*(1+len(targets)));fine,captures=integrate_snap(n,np.tile(y,(M,1)),vf,fin,targets);term=D_np(n,fine,RHO);alpha=(RHO/tau)**2;names={'TRUNCATED_MEAN':fine.mean(0),'TERMINAL_D_MEAN':term.mean(0),'BRIDGE_MEAN':(fine.mean(0)-alpha*y)/(1-alpha)}
   for method,p in names.items():r.append({'parent_id':info['parent_id'],'branch':info['branch'],'tau':tau,'method':method,'fine_steps':512,'coarse_steps':256,'M':M,'fine_MSE':float(np.mean((p-x)**2)),'fine_complex_MSE':float(complex_risk(p,x)),'fine_coarse_paired_mean_RMS':float(np.sqrt(np.mean((p-({'TRUNCATED_MEAN':coarse[:M].mean(0),'TERMINAL_D_MEAN':tcoarse[:M].mean(0),'BRIDGE_MEAN':(coarse[:M].mean(0)-alpha*y)/(1-alpha)})[method])**2))),'fine_vs_ONE_STEP_D_RMS':float(np.sqrt(np.mean((p-one)**2)))})
   for prefix in prot['MC_prefixes']:
    for method,z in [('TRUNCATED_MEAN',coarse),('TERMINAL_D_MEAN',tcoarse)]:
     mean=z[:prefix].mean(0,dtype=np.float64);zvar=z[:prefix].var(0,ddof=1,dtype=np.float64) if prefix>1 else np.zeros(N)
     mc.append({'parent_id':info['parent_id'],'branch':info['branch'],'tau':tau,'M_prefix':prefix,'method':method,'MSE':float(np.mean((mean-x)**2)),'RMS_MC_SE_estimate':float(np.sqrt(np.mean(zvar/prefix))),'mean_minus_ONE_STEP_D_RMS':float(np.sqrt(np.mean((mean-one)**2)))})
   for target,keycap in captures.items():
    ss=keycap['actual_sigma'];zz=keycap['state'];dd=D_np(n,zz,ss);ar=(ss/tau)**2
    r.append({'parent_id':info['parent_id'],'branch':info['branch'],'tau':tau,'method':'section_TERMINAL_D_MEAN','section_sigma':ss,'fine_steps':512,'M':M,'fine_MSE':float(np.mean((dd.mean(0)-x)**2)),'fine_complex_MSE':float(complex_risk(dd.mean(0),x)),'fine_vs_ONE_STEP_D_RMS':float(np.sqrt(np.mean((dd.mean(0)-one)**2)))})
   asset=f'CONVERGENCE/fine_tau{tau:.3f}_parent{s["index"]:03d}.npz';npz(asset,fine_endpoint=fine,terminal_D=term,y=y,clean=x,coarse_endpoint_subset=coarse[:M],fine_grid=vf,sample_id=np.array(info['parent_id']),section_json=np.array(json.dumps({k:v['actual_sigma'] for k,v in captures.items()})));assets.append(asset)
   couple.append({'parent_id':info['parent_id'],'tau':tau,'increment_sha256':rs['fine_increments_sha256'],'coarse_sha256_matches_main':True,'max_pair_sum_abs':rs['max_coupling_difference'],'coarse_model_batch_size':prot['paths_per_observation'],'fine_model_batch_size':M})
  event('convergence','PROGRESS',{'tau':tau,'parents':len(take)})
 assert model_state_hash(n)==initial;rows('CONVERGENCE/metrics.csv',r);rows('CONVERGENCE/MC_prefixes.csv',mc);put('CONVERGENCE/BROWNIAN_COUPLING.json',couple)
 status('convergence','DONE',['CONVERGENCE/protocol.json','CONVERGENCE/metrics.csv','CONVERGENCE/MC_prefixes.csv','CONVERGENCE/BROWNIAN_COUPLING.json',*assets]);return {'fine_observations':len(couple),'coupling_max':max(v['max_pair_sum_abs'] for v in couple)}
def H_system(meta):
 f=np.asarray(meta['f'],float);ze=np.asarray(meta['zeta'],float);beta=np.asarray(meta['beta'],float);gamma=np.asarray(meta['gamma'],float);omega=2*np.pi*f;wd=omega*np.sqrt(1-ze*ze);alpha=ze*omega;ang=2*np.pi*np.arange(N//2+1)/N;out=np.zeros(N//2+1,complex)
 for j in range(len(f)):
  rr=np.exp(-alpha[j]/FS);p=1/(1-rr*np.exp(-1j*(ang-wd[j]/FS)));q=1/(1-rr*np.exp(-1j*(ang+wd[j]/FS)));out+=(S.C.M.B.P.G/E.M.SCALE/FS)*(gamma[j]*beta[j]/wd[j])*(p-q)/(2j)
 return out
def H1(response,force):
 # response [system, strike, repeat, time], force [system, strike, time]
 xf=np.fft.rfft(response.astype(float),axis=-1)/N;ff=np.fft.rfft(force.astype(float),axis=-1)/N;den=np.sum(np.abs(ff)**2,axis=1)
 assert np.min(den/np.max(den,axis=1,keepdims=True))>1e-12
 return np.sum(xf*np.conj(ff)[:,:,None,:],axis=1)/den[:,None,:]
def frf_compute(split):
 data=np.load(D/f'DATA/FRF_{split}.npz',allow_pickle=False);clean=data['clean'];force=data['force'];eps=data['noise'];branch=data['branch'];nstruct=len(clean);net0=net();before=model_state_hash(net0);freq=np.fft.rfftfreq(N,1/FS);mask=(freq>=10)&(freq<=220);assets=[];allrows=[];global_summary=[]
 cleanH=H1(clean[:,:,None,:],force)[:,0];sysH=np.stack([H_system(json.loads(q)) for q in data['truth_json']]);trunc_bias=np.mean(np.abs(cleanH[:,mask]-sysH[:,mask])**2,axis=1)
 for ti,tau in enumerate(TAUS):
  y=(clean[:,:,None,:]+np.float32(tau)*eps[:,:,:,ti,:]).astype(np.float32);flat=y.reshape(-1,N);charge(ordinary_forward_equivalents=len(flat));d=D_np(net0,flat,tau).reshape(y.shape);pred={'noisy':y,'ONE_STEP_D':d};asset=f'SYNTHETIC_FRF/{split}_tau{tau:.3f}.npz';assets.append(asset)
  estimated={name:H1(p,force) for name,p in pred.items()};npz(asset,force=force,clean_response=clean,noisy_response=y,one_step_D_response=d,H_clean_processed=cleanH,H_system=sysH,H_noisy=estimated['noisy'],H_ONE_STEP_D=estimated['ONE_STEP_D'],sample_id=data['sample_id'],branch=branch)
  for name,h in estimated.items():
   residual=h-cleanH[:,None,:];hbar=residual.mean(axis=1);plugin=np.mean(np.abs(hbar[:,mask])**2,axis=1);var=np.sum(np.abs(residual[:,:,mask]-hbar[:,None,mask])**2,axis=(1,2))/(15*np.sum(mask));mse=np.mean(np.abs(residual[:,:,mask])**2,axis=(1,2));assert np.allclose(mse,plugin+15/16*var,rtol=1e-10,atol=1e-16)
   ff=np.fft.rfft(force.astype(float),axis=-1)/N;er=np.fft.rfft(pred[name].astype(float)-clean[:,:,None,:].astype(float),axis=-1)/N;iden=np.sum(er*np.conj(ff)[:,:,None,:],axis=1)/np.sum(np.abs(ff)**2,axis=1)[:,None,:];identity=float(np.max(np.abs(residual-iden)));assert identity<1e-10,identity
   for i in range(nstruct):
    mag=np.abs(cleanH[i,mask]);keep=mag>=np.quantile(mag,.75);z=residual[i][:,mask];real=z.real;imag=z.imag
    rr=real[:,keep];ii=imag[:,keep];vrr=float(np.mean(np.var(rr,axis=0,ddof=1)));vii=float(np.mean(np.var(ii,axis=0,ddof=1)));covri=float(np.mean(np.sum((rr-rr.mean(0))*(ii-ii.mean(0)),axis=0)/15))
    allrows.append({'split':split,'system_id':str(data['sample_id'][i]),'branch':str(branch[i]),'tau':tau,'method':name,'strikes':4,'independent_response_noise_R':16,'complex_H1_MSE':float(mse[i]),'complex_H1_bias2_plugin':float(plugin[i]),'complex_H1_variance_unbiased':float(var[i]),'complex_H1_bias2_unbiased':float(plugin[i]-var[i]/16),'mean_real_bias':float(np.mean(hbar[i,mask].real)),'mean_imag_bias':float(np.mean(hbar[i,mask].imag)),'real_variance_reliable':vrr,'imag_variance_reliable':vii,'real_imag_cov_reliable':covri,'clean_processed_vs_infinite_system_MSE':float(trunc_bias[i]),'H1_residual_identity_max_abs':identity,'phase_mask_count':int(keep.sum())})
   global_summary.append({'split':split,'tau':tau,'method':name,'complex_H1_MSE':float(mse.mean()),'complex_H1_MSE_CI95':boot(mse,branch,seed=4500+ti*9+len(name)),'bias2_unbiased_mean':float(np.mean(plugin-var/16)),'variance_unbiased_mean':float(var.mean()),'finite_window_reference_MSE_mean':float(trunc_bias.mean()),'identity_max_abs':identity})
  event('synthetic_frf_'+split,'PROGRESS',{'tau':tau,'n_system':nstruct})
 assert model_state_hash(net0)==before
 rows(f'SYNTHETIC_FRF/{split}_parent_metrics.csv',allrows);put(f'SYNTHETIC_FRF/{split}_summary.json',global_summary)
 return assets,allrows,global_summary
def synthetic_frf():
 protocol={'source':'same original Law.theta and Law.h exact ideal impulse response; output normalized J*h/SCALE','force':'discrete f[0]=J*FS, zeros elsewhere; dt*sum(f)=J; J from original paired reference impulse source','strikes_per_system':4,'independent_noise_repeat':16,'response_noise_only':True,'tau':TAUS,'window':'rectangular, both force and response; impulse at index0 cannot use Hann force window','H1':'sum_j X_j conj(F_j)/sum_j |F_j|^2, 4 known strikes','reference_clean':'finite 2048-sample processed clean H1','reference_system':'infinite sampled stable modal impulse response geometric sum /FS','band_hz':[10,220],'valid_force_threshold':'min S_ff / max S_ff >1e-12; computed from force alone','experimental_force':'not available; synthetic known input only'};put('SYNTHETIC_FRF/protocol.json',protocol)
 assets,allrows,summary=frf_compute('DEV');(D/'EXPERIMENTAL_FRF').mkdir(exist_ok=True);(D/'EXPERIMENTAL_FRF/STATUS.md').write_text('# EXPERIMENTAL_FRF_NOT_AVAILABLE\n\nNo measured synchronized input force and response records with units/trigger/repeated hits were found for this frozen panel. This branch evaluates a separately labeled known-input synthetic ideal impulse response; it does not turn historical response-only spectra into measured FRF.\n',encoding='utf8')
 status('synthetic_frf','DONE',['SYNTHETIC_FRF/protocol.json',*assets,'SYNTHETIC_FRF/DEV_parent_metrics.csv','SYNTHETIC_FRF/DEV_summary.json','EXPERIMENTAL_FRF/STATUS.md']);return summary
def paired_effects(split):
 z=readrows(f'POSTERIOR_READOUT/{split}_results.csv');pairs=[('TERMINAL_D_MEAN','TRUNCATED_MEAN'),('TERMINAL_D_MEAN','ONE_STEP_D'),('BRIDGE_MEAN','ONE_STEP_D')];out=[]
 for tau in TAUS:
  for branch in ('local','global','pooled'):
   sample=[v for v in z if float(v['tau'])==tau and (branch=='pooled' or v['branch']==branch)];by={(v['parent_id'],int(v['noise_id']),v['method']):v for v in sample};parents=sorted({v['parent_id'] for v in sample});b=np.array([next(v['branch'] for v in sample if v['parent_id']==p) for p in parents]);nobs=len({(v['parent_id'],v['noise_id']) for v in sample})
   for one,other in pairs:
    for metric in ('time_MSE','complex_band_MSE'):
     diff=np.array([np.mean([float(by[p,j,one][metric])-float(by[p,j,other][metric]) for j in range(get('PROTOCOL_LOCKED.json')['path_observations_per_parent_tau'])]) for p in parents]);base=np.array([np.mean([float(by[p,j,other][metric]) for j in range(get('PROTOCOL_LOCKED.json')['path_observations_per_parent_tau'])]) for p in parents]);out.append({'split':split,'tau':tau,'branch':branch,'candidate':one,'reference':other,'metric':metric,'n_parent':len(parents),'n_observation':nobs,'candidate_minus_reference':float(diff.mean()),'reference_mean':float(base.mean()),'candidate_mean':float(base.mean()+diff.mean()),'relative_difference_percent':float(100*diff.mean()/base.mean()) if base.mean()>0 else None,'CI95_parent':boot(diff,b,seed=410+int(tau*10000)+len(one)+len(other)+len(metric)) if branch=='pooled' else [float(x) for x in np.quantile([np.mean(diff[rng(411+k).choice(len(diff),len(diff),replace=True)]) for k in range(2000)],[.025,.975])],'fraction_parents_candidate_better':float(np.mean(diff<0))})
 return out
def wavelet_mapping():
 assert get('RUN_STATUS.json')['posterior_readout']['state']=='DONE'
 from wavelet_bridge import band_slices
 effect=paired_effects('DEV');put('POSTERIOR_READOUT/DEV_EFFECTS.json',effect)
 old_contract=json.loads((OLD/'DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json').read_text());assert old_contract['pass'];W=V.wave(np.eye(N,dtype=np.float64));touch_first=np.any(np.abs(W[:64])>1e-13,axis=0);touch_last=np.any(np.abs(W[-64:])>1e-13,axis=0)
 idx=get('POSTERIOR_READOUT/DEV_INDEX.json');wr=[];additive=[]
 for key,info in sorted(idx.items()):
  with np.load(D/info['asset'],allow_pickle=False) as z:
   x=z['x_clean'].astype(float);y=z['y'].astype(float);zz=z['z_end'].astype(float);d=z['terminal_D'].astype(float);a=info['a'];vals={'ONE_STEP_D':z['one_step_D'].astype(float),'TRUNCATED_MEAN':zz.mean(0),'TERMINAL_D_MEAN':d.mean(0),'BRIDGE_MEAN':(zz.mean(0)-a*y)/(1-a)};coeff={name:V.wave((p-x)[None,:])[0] for name,p in vals.items()}
   for name,c in coeff.items():
    err=vals[name]-x;gap=float(abs(np.mean(err*err)-np.mean(c*c)));assert gap<1e-10;additive.append(gap)
    for band,indices in band_slices().items():
     boundary=indices[touch_first[indices]|touch_last[indices]]
     wr.append({'parent_id':info['parent_id'],'branch':info['branch'],'tau':info['tau'],'noise_id':info['noise_id'],'method':name,'band':band,'coefficients':len(indices),'band_error_energy_per_full_sample':float(np.sum(c[indices]**2)/N),'boundary_touching_count':len(boundary),'boundary_touching_error_energy_per_full_sample':float(np.sum(c[boundary]**2)/N)})
 rows('DIAGNOSTICS/WAVELET/READOUT_BANDS.csv',wr)
 # R=32 independent-noise bias/variance decomposed in the same offline orthogonal coordinates.
 iid=np.load(D/'DATA/DEV.npz',allow_pickle=False);clean=iid['x'];b=iid['branch'];ivar=[]
 with np.load(D/'IID_ERROR_STATISTICS/DEV_tau0.050.npz',allow_pickle=False) as pred:
  e=V.wave(pred['ONE_STEP_D'].astype(float)-clean[:,None,:].astype(float))
  for band,ii in band_slices().items():
   cc=e[:,:,ii];bar=cc.mean(1);plug=np.mean(bar**2,axis=1);var=np.sum((cc-bar[:,None])**2,axis=(1,2))/(31*len(ii))
   for i in range(len(clean)):ivar.append({'parent_id':str(iid['sample_id'][i]),'branch':str(b[i]),'tau':.05,'band':band,'R':32,'band_bias2_plugin':float(plug[i]),'band_variance_unbiased':float(var[i]),'band_bias2_unbiased':float(plug[i]-var[i]/32)})
 rows('DIAGNOSTICS/WAVELET/IID_BIAS_VARIANCE.csv',ivar)
 put('DIAGNOSTICS/WAVELET/CONTRACT_CHECK.json',{'source_contract_sha256':sha(OLD/'DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json'),'new_residual_parseval_max_abs':max(additive),'band_widths':{k:len(v) for k,v in band_slices().items()},'boundary':'periodic db4 support touching first/last 64 samples; coarse atoms can cross both; no coefficient edits'})
 # Lock all CONFIRM comparisons before reading new outcome arrays.
 confirm_lock={'locked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'methods':['noisy','ONE_STEP_D','TRUNCATED_MEAN','TERMINAL_D_MEAN','BRIDGE_MEAN'],'primary_comparisons':[('TERMINAL_D_MEAN','TRUNCATED_MEAN'),('TERMINAL_D_MEAN','ONE_STEP_D'),('BRIDGE_MEAN','ONE_STEP_D')],'tau':TAUS,'branches':['local','global','pooled'],'main_metric':'time_MSE','secondary_metric':'complex_band_MSE','pooling':'parents equally within 50/50 branch, observations averaged within parent','CI':'parent clustered bootstrap 2000, descriptive; no unadjusted multi-comparison significance declaration','confirm_rule':'no readout, tau, subgroup, window, or threshold changes after CONFIRM opened','source_effects_sha256':sha(D/'POSTERIOR_READOUT/DEV_EFFECTS.json')};put('CONFIRM_PROTOCOL_LOCKED.json',confirm_lock)
 lines=['# 小波桥梁与图像末端读出映射','', '方法对象：正噪声层终点与 clean 均值目标不同。实际同路径候选为 `mean_m D_rho(z_m)`；`D(mean_m z_m)` 从未计算为候选。', '', '开发集时间域配对差（负数为候选较好）：','','|tau|branch|candidate|reference|paired MSE difference|','|---:|---|---|---|---:|']
 for e in effect:
  if e['metric']=='time_MSE':lines.append(f"|{e['tau']:.3f}|{e['branch']}|{e['candidate']}|{e['reference']}|{e['candidate_minus_reference']:.6g}|")
 lines+=['', '图像领域对应：[Song et al. ICLR 2021 的官方实现](https://github.com/yang-song/score_sde/blob/main/sampling.py)在反向采样末端设有 denoising update；原论文为 [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)。Gaussian 观测后验均值的 Tweedie 联系见 [Efron 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3325056/)；后验均值与完整不确定性不同见 [Manor & Michaeli 2024](https://arxiv.org/abs/2309.13598)。本轮 Brownian 桥均值/协方差式由所定义的联合过程自行推导，未归属为上述论文原式。', '', '数学同构等级：末端 Gaussian 去噪读出是 `EXACT_MATH_ANALOGY`，但近似模型终点读出的风险改善只能由本地配对数据证实。多带小波差异只是定位，不证明其原因来自边界、特征容量或训练目标。固定周期 db4 五层只用于离线 `READOUT_BANDS.csv` 和 `IID_BIAS_VARIANCE.csv`，粗尺度不硬对应单一物理频带；没有小波阈值、增益或采样器改动。', '', '可证伪条件：终点修正幅度低于MC/网格差、只改善DEV不改善CONFIRM、对global或复谱有害、或仍劣于一步D。这些都要保留。']
 (D/'WAVELET_IMAGE_MAPPING.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 status('wavelet_mapping','DONE',['POSTERIOR_READOUT/DEV_EFFECTS.json','DIAGNOSTICS/WAVELET/READOUT_BANDS.csv','DIAGNOSTICS/WAVELET/IID_BIAS_VARIANCE.csv','DIAGNOSTICS/WAVELET/CONTRACT_CHECK.json','CONFIRM_PROTOCOL_LOCKED.json','WAVELET_IMAGE_MAPPING.md']);return {'effect_rows':len(effect),'wavelet_rows':len(wr)}
def frf_posterior_confirm(n):
 prot=get('PROTOCOL_LOCKED.json');a=np.load(D/'DATA/FRF_CONFIRM.npz',allow_pickle=False);clean=a['clean'];branch=a['branch'];pick=[]
 for bb in ('local','global'):
  cand=[i for i in range(len(clean)) if branch[i]==bb];pick+=sorted(cand,key=lambda i:arrsha(clean[i]))[:2]
 assert len(pick)==4;selector={'indices':pick,'system_ids':[str(a['sample_id'][i]) for i in pick],'branches':[str(branch[i]) for i in pick],'selection':'first two clean-row SHA per branch, before reading CONFIRM FRF outcomes','tau':.05,'strikes':4,'noise_repeat':2,'M':16,'K':256}
 f='SYNTHETIC_FRF/POSTERIOR_SUBSET_LOCKED.json'
 if (D/f).exists():assert get(f)==selector
 else:put(f,selector)
 tau=.05;ti=1;grid_v=grid(tau,256);dv=np.sqrt(-np.diff(grid_v)).astype(np.float32);index_path='SYNTHETIC_FRF/POSTERIOR_CONFIRM_INDEX.json';idx=get(index_path) if (D/index_path).exists() else {};base=np.load(D/'SYNTHETIC_FRF/CONFIRM_tau0.050.npz',allow_pickle=False);net_state=model_state_hash(n)
 for i in pick:
  for hit in range(4):
   for noise_id in range(2):
    key=f'{i:03d}-{hit}-{noise_id}'
    if key in idx:assert sha(D/idx[key]['asset'])==idx[key]['sha256'];continue
    y=(clean[i,hit]+np.float32(tau)*a['noise'][i,hit,noise_id,ti]).astype(np.float32);rr=rng(3300,i,hit,noise_id);rstate=json.dumps(rr.bit_generator.state);inc=rr.standard_normal((256,16,N),dtype=np.float32)*dv[:,None,None];charge(path_forward_equivalents=16*256,ordinary_forward_equivalents=16)
    z=integrate(n,np.tile(y,(16,1)),grid_v,inc);terminal=D_np(n,z,RHO);one=base['one_step_D_response'][i,hit,noise_id];asset=f'SYNTHETIC_FRF/POSTERIOR_CONFIRM/{key}.npz';npz(asset,y=y,clean=clean[i,hit],z_end=z,terminal_D=terminal,one_step_D=one,force=a['force'][i,hit],grid_v=grid_v,path_rng_initial_json=np.array(rstate),path_rng_final_json=np.array(json.dumps(rr.bit_generator.state)),increments_sha256=np.array(arrsha(inc)))
    idx[key]={'asset':asset,'sha256':sha(D/asset),'system_id':str(a['sample_id'][i]),'branch':str(branch[i]),'hit':hit,'noise_id':noise_id,'path_seed_purpose':[3300,i,hit,noise_id]};put(index_path,idx)
  event('FRF_posterior','PROGRESS',{'system_id':str(a['sample_id'][i]),'done':len(idx)})
 assert model_state_hash(n)==net_state
 freq=np.fft.rfftfreq(N,1/FS);band=(freq>=10)&(freq<=220);res=[]
 for i in pick:
  responses={method:np.empty((4,2,N),np.float32) for method in ('noisy','ONE_STEP_D','TRUNCATED_MEAN','TERMINAL_D_MEAN','BRIDGE_MEAN')}
  for hit in range(4):
   for noise_id in range(2):
    with np.load(D/idx[f'{i:03d}-{hit}-{noise_id}']['asset'],allow_pickle=False) as z:
     y=z['y'];zz=z['z_end'];term=z['terminal_D'];aa=(RHO/tau)**2
     for method,p in [('noisy',y),('ONE_STEP_D',z['one_step_D']),('TRUNCATED_MEAN',zz.mean(0)),('TERMINAL_D_MEAN',term.mean(0)),('BRIDGE_MEAN',(zz.mean(0)-aa*y)/(1-aa))]:responses[method][hit,noise_id]=p
  force=a['force'][i:i+1];hclean=base['H_clean_processed'][i];forcemag=np.sum(np.abs(np.fft.rfft(force.astype(float),axis=-1)/N)**2,axis=1)[0];assert np.min(forcemag)>0
  for method,p in responses.items():
   hh=H1(p[None,...],force)[0];mse=np.mean(np.abs(hh[:,band]-hclean[None,band])**2,axis=1)
   res.append({'split':'CONFIRM_POSTERIOR_SUBSET','system_id':str(a['sample_id'][i]),'branch':str(branch[i]),'tau':tau,'method':method,'n_strikes':4,'n_independent_noise':2,'M_paths_per_observation':16,'complex_H1_MSE_mean':float(np.mean(mse)),'complex_H1_MSE_by_noise_json':json.dumps([float(x) for x in mse]),'clean_processed_vs_H_system_MSE':float(np.mean(np.abs(hclean[band]-base['H_system'][i,band])**2))})
 rows('SYNTHETIC_FRF/POSTERIOR_CONFIRM_RESULTS.csv',res)
 return [f,index_path,'SYNTHETIC_FRF/POSTERIOR_CONFIRM_RESULTS.csv'],res
def confirm():
 assert get('RUN_STATUS.json')['wavelet_mapping']['state']=='DONE' and (D/'CONFIRM_PROTOCOL_LOCKED.json').exists()
 # No result from the new CONFIRM panel is read before the method and comparison lock above.
 if not (D/'IID_ERROR_STATISTICS/CONFIRM_summary.json').exists():iid_compute('CONFIRM')
 if not (D/'SYNTHETIC_FRF/CONFIRM_summary.json').exists():frf_compute('CONFIRM')
 n=net();pathidx,pathrows=paths_split('CONFIRM',n);frfassets,frfres=frf_posterior_confirm(n)
 effects=paired_effects('CONFIRM');put('POSTERIOR_READOUT/CONFIRM_EFFECTS.json',effects)
 assets=['IID_ERROR_STATISTICS/CONFIRM_parent_metrics.csv','IID_ERROR_STATISTICS/CONFIRM_summary.json',*[f'IID_ERROR_STATISTICS/CONFIRM_tau{t:.3f}.npz' for t in TAUS],'SYNTHETIC_FRF/CONFIRM_parent_metrics.csv','SYNTHETIC_FRF/CONFIRM_summary.json',*[f'SYNTHETIC_FRF/CONFIRM_tau{t:.3f}.npz' for t in TAUS],pathidx,'POSTERIOR_READOUT/CONFIRM_results.csv','POSTERIOR_READOUT/CONFIRM_summary.json','POSTERIOR_READOUT/CONFIRM_EFFECTS.json',*frfassets]
 status('confirm','DONE',assets);return {'path_obs':len(get(pathidx)),'FRF_subset_rows':len(frfres),'effects':len(effects)}
def report():
 check_source()
 assert get('RUN_STATUS.json')['confirm']['state']=='DONE'
 subprocess.run([sys.executable,str(D/'make_report.py')],cwd=ROOT,check=True)
 assets=['RESULTS_REPORT.md','DECISION.md','NEXT_SINGLE_FACTOR_PROTOCOL.md','REPRODUCE.md','RUN_COMPLETION.json','READOUT_PAIRED_RESULTS.csv','BIAS_VARIANCE_RESULTS.csv','POSITIVE_LAYER_CALIBRATION.csv','FRF_PAIRED_RESULTS.csv','WAVELET_IMAGE_MAPPING.md','FAILURE_INVENTORY_UPDATED.md','FIGURES/response_risk.png','FIGURES/complex_spectrum_risk.png','FIGURES/independent_bias_variance.png','FIGURES/synthetic_frf.png','FIGURES/wavelet_error.png','FIGURES/readout_mc.png']
 status('report','DONE',assets)
 return {'assets':len(assets)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=(*STAGES,'all'),default='all');p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args();plan=STAGES if a.stage=='all' else (a.stage,)
 if a.dry_run:
  print(json.dumps({'stages':plan,'existing':{k:v['state'] for k,v in get('RUN_STATUS.json').items()} if (D/'RUN_STATUS.json').exists() else None}));return
 for st in plan:
  if st!='audit':check_source();prior=get('RUN_STATUS.json')[st]
  else:prior={'state':'PENDING'}
  if st!='audit' and prior['state']=='DONE':
   assert all(sha(D/f)==h for f,h in prior['assets'].items())
   if a.resume:print(st,'CACHED',flush=True);continue
   raise RuntimeError(f'{st} already DONE; use --resume')
  if prior['state']=='FAILED' and not a.resume:raise RuntimeError(f'{st} failed; explicit --resume required')
  t=time.perf_counter()
  try:
   result=globals()[st]();event(st,'DONE',{'seconds':time.perf_counter()-t,'brief':str(result)[:200]});print(st,'DONE',flush=True)
  except Exception as ex:
   event(st,'FAILED',{'seconds':time.perf_counter()-t,'error':repr(ex),'traceback':traceback.format_exc()})
   if (D/'RUN_STATUS.json').exists():status(st,'FAILED')
   raise
if __name__=='__main__':main()
