"""Frozen BASE20 broad mechanical OOD benchmark. No training."""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,os,sys,time,traceback,uuid,subprocess
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import fftconvolve
import torch

D=Path(__file__).resolve().parent;ROOT=D.parents[1];OLD=ROOT/'experiments/hammer_posterior_readout_frf_v2'
spec=importlib.util.spec_from_file_location('frozen_v2',OLD/'run.py');V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
N=2048;FS=512;SCALE=float(V.E.M.SCALE);SEED=2026111201;TAUS=(.01,.05,.1)
STAGES=('audit','training_reference','registry','generate_dev','generate_confirm','one_step_screen','posterior_subset','diagnostics','image_mapping','report')
def rng(*x):return np.random.default_rng(np.random.SeedSequence([SEED,*x]))
def sha(p):return V.sha(p)
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def put(p,x):
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True);t=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(t,f)
def get(p):return json.loads((D/p).read_text(encoding='utf8'))
def npz(p,**x):
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True);t=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('wb') as h:np.savez_compressed(h,**x)
 os.replace(t,f)
def rows(p,x):
 if not x:return
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('w',newline='',encoding='utf-8-sig') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for a in x for k in a)));w.writeheader();w.writerows(x)
def tab(p):
 with (D/p).open(newline='',encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def event(stage,state,detail=None):
 with (D/'TIMING_LOG.jsonl').open('a',encoding='utf8') as h:h.write(json.dumps({'utc':time.time(),'stage':stage,'state':state,'detail':detail},allow_nan=False)+'\n')
def done(stage,files):
 z=get('RUN_STATUS.json');z[stage]={'state':'DONE','assets':{p:sha(D/p) for p in files},'utc':time.time()};put('RUN_STATUS.json',z)
def source():return {str(p.relative_to(ROOT)):sha(p) for p in [V.S.C.CK,ROOT/'train_score.py',ROOT/'diagnostics/cross_scale_martingale_pilot_v1/FROZEN_GENERATOR_ASSETS/pilot.py',ROOT/'diagnostics/cross_scale_martingale_pilot_v1/seal.py',ROOT/'experiments/continuous_modal_local_v1/data_continuous.py',ROOT/'experiments/continuous_modal_broad_v1_controlled/data_law.py',OLD/'run.py']}
def check():assert source()==get('SOURCE_IDENTITIES.json')['files']
def audit():
 assert Path.cwd()==ROOT and sha(V.S.C.CK)=='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7'
 hw=V.backend();n=V.net();x,b,theta=V.S.clean(4,SEED);assert x.shape==(4,N) and list(b)==['local','local','global','global'] and np.all(x[:,0]==0)
 t=time.perf_counter();V.D_np(n,np.tile(x[:1],(32,1)),.05);torch.cuda.synchronize();bench=(time.perf_counter()-t)/32
 src=source();put('SOURCE_IDENTITIES.json',{'files':src,'BASE20_EMA_hash':V.S.C.EMA_SHA,'scale':SCALE,'sigma_data':n.sigma_data,'hardware':hw})
 support={'actual_generator':'FROZEN_GENERATOR_ASSETS/pilot.py: Law.theta, Law.h, drawJ; seal.py:clean','local':'16 anchor templates, independent Uniform[-1,1] perturbation on frequency/damping/relative amplitude; see data_continuous.py:theta','global':{'m':[1,6],'f_hz':[10,220],'min_spacing_hz':1,'zeta':[.001,.05],'relative_amplitude':[.015,1],'near_pair_probability':.25},'mixture':{'local':.5,'global':.5},'signal':'zero-initial-condition coupled modal ideal impulse h(t), random signed J loguniform abs[.7,1.3], J*h/SCALE','N':N,'fs':FS,'per_sample_normalization':False,'historical_train_samples_archived':False,'training_noise':'inspect source checkpoint and train_score config; model trained online, historical exact sample list unavailable'}
 put('TRAINING_SUPPORT.json',support)
 (D/'TRAINING_DISTRIBUTION_AUDIT.md').write_text('# 原训练律审计\n\n`pilot.py:Law.theta, Law.h, drawJ` 与 `seal.py:clean` 确认：每批 local/global 各半，前者16锚模板小扰动，后者1–6模态、10–220 Hz、至少1 Hz间隔、阻尼比0.001–0.05。零初值、t=0理想冲量，独立正负冲量面积绝对值0.7–1.3，响应只除全局 SCALE。fs=512,N=2048。原训练在线生成，不能列出历史全部样本；本轮参照是独立新样本。非冲量强迫、Duffing、接触、回波及时变系数不在 `Law.h` 中。参数范围与配置/代码签名见 JSON。\n',encoding='utf8')
 (D/'CONTRACTS.md').write_text('# 合同\n\n全部模型冻结。观测 y=x+tau epsilon，tau是归一化尺度标准差；D=u+sigma q。模型不接收family。OOD类别自然发生概率未知，测试宏平均仅按本轮人工配比。真实力、物理单位、clean后验覆盖均不在本轮声明内。\n',encoding='utf8')
 put('RESOURCE_PLAN_LOCKED.json',{'benchmark_seconds_per_sample_D':bench,'train_reference':1024,'ID_DEV':256,'ID_CONFIRM':1024,'OOD_DEV_per_family':32,'OOD_CONFIRM_per_family':64,'epsilon_repeats':2,'tau':TAUS,'path_subset_per_family':2,'path_M':16,'path_K':128,'path_tau':[.05,.1],'max_ordinary_forward_equiv':120000,'max_path_forward_equiv':3000000,'reason':'fixed before model OOD results; >16 cells, broad coverage over repeat density; train reference 1024 resource floor'})
 put('COMPUTE_LEDGER.json',{'optimizer_updates':0,'ordinary_forward_equiv':32,'path_forward_equiv':0})
 put('RUN_STATUS.json',{s:{'state':'PENDING','assets':{}} for s in STAGES})
 done('audit',['SOURCE_IDENTITIES.json','TRAINING_SUPPORT.json','TRAINING_DISTRIBUTION_AUDIT.md','CONTRACTS.md','RESOURCE_PLAN_LOCKED.json']);return {'bench':bench}
def training_reference():
 x,b,t=V.S.clean(1024,SEED+101);npz('TRAIN_DISTRIBUTION_REFERENCE/data.npz',x=x,branch=b,theta_json=np.array([json.dumps(q,default=lambda y:y.tolist()) for q in t]),sample_id=np.array([f'TRAIN_REF_{i:04d}' for i in range(len(x))]));put('TRAIN_DISTRIBUTION_REFERENCE/manifest.json',{'count':len(x),'source':'independent draw from original law, not historical training samples','seed':SEED+101,'sha256':sha(D/'TRAIN_DISTRIBUTION_REFERENCE/data.npz')});done('training_reference',['TRAIN_DISTRIBUTION_REFERENCE/data.npz','TRAIN_DISTRIBUTION_REFERENCE/manifest.json'])
FAMILIES=[('freq_low','PARAM_OOD'),('freq_high','PARAM_OOD'),('damping_low','PARAM_OOD'),('damping_high','PARAM_OOD'),('amplitude_low','PARAM_OOD'),('amplitude_high','PARAM_OOD'),('mode_eight','PARAM_OOD'),('near_degenerate','PARAM_OOD'),('weak_mode','MECH_OOD'),('imbalanced_decay','PARAM_OOD'),('mdof_light','MECH_OOD'),('mdof_strong','MECH_OOD'),('finite_force','MECH_OOD'),('double_hit','MECH_OOD'),('echo','MECH_OOD'),('duffing_hard','MECH_OOD'),('duffing_soft','MECH_OOD'),('nonlinear_damping','MECH_OOD'),('time_varying','MECH_OOD'),('piecewise_stiffness','MECH_OOD')]
def registry():
 reg=[{'family_id':f,'label':label,'version':1,'source_equation_id':('out_of_support_modal' if label=='PARAM_OOD' else f),'train_support_evidence':'original Law.h is fixed-coefficient ideal impulse sum with m<=6, f 10..220Hz, damping .001..05, signed J abs .7..1.3','status':'PRELOCKED_VALIDATION_PENDING'} for f,label in FAMILIES]
 put('FAMILY_REGISTRY.json',reg);put('DATASET_PLAN_LOCKED.json',{'families':reg,'resource':get('RESOURCE_PLAN_LOCKED.json'),'separate_streams':{'reference':101,'ID_DEV':201,'ID_CONFIRM':202,'OOD_DEV':301,'OOD_CONFIRM':302,'noise':401,'path':501},'metric':'per-parent MSE and gain vs same noisy; spectrum all frequency partitions; confirmation no tuning','natural_family_probability':'unknown'});put('SEEDS_MANIFEST.json',{'root':SEED,'derivation':'NumPy SeedSequence([root,purpose,family_index,parent_index])','clean_noise_path_independent':True});done('registry',['FAMILY_REGISTRY.json','DATASET_PLAN_LOCKED.json','SEEDS_MANIFEST.json'])
def modal(r,kind):
 m=8 if kind=='mode_eight' else 3;f=np.sort(r.uniform(25,180,m));ze=np.exp(r.uniform(np.log(.004),np.log(.03),m))
 if kind=='freq_low':f[0]=r.uniform(2,8)
 if kind=='freq_high':f[-1]=r.uniform(225,245)
 if kind=='damping_low':ze[0]=r.uniform(.00005,.0003)
 if kind=='damping_high':ze[0]=r.uniform(.08,.18)
 if kind=='near_degenerate':f[1]=f[0]+r.uniform(.03,.15)
 if kind=='imbalanced_decay':f[:2]=[r.uniform(15,35),r.uniform(170,210)];ze[:2]=[.0002,.12]
 theta={'m':m,'f':f,'zeta':ze};h,details=V.S.C.M.B.P.Law().h([theta],r);j=V.S.C.M.B.P.drawJ(r,1)[0]
 if kind=='amplitude_low':j=np.sign(j)*.04
 if kind=='amplitude_high':j=np.sign(j)*3.0
 if kind=='weak_mode':h[0]=details[0]['basis'][:,:-1].sum(1)+.002*details[0]['basis'][:,-1]
 return (j*h[0]/SCALE).astype(np.float32),{'f_hz':f.tolist(),'zeta':ze.tolist(),'J':float(j),'weak_component_override':kind=='weak_mode','equation':'same source Law.h except recorded weak override'},None
def mechanical(r,kind):
 # All new families use explicitly different force or state equations than the source modal ideal impulse law.
 if kind in ('mdof_light','mdof_strong'):
  m=4;k=r.uniform(60,180,m);mass=r.uniform(.8,1.3,m);coupling=.05 if kind=='mdof_light' else .6
  K=np.diag((2*np.pi*k)**2*mass);B=np.diag(mass);C=np.diag(2*.012*2*np.pi*k*mass)
  for j in range(m-1):
   g=coupling*(2*np.pi*min(k[j],k[j+1]))**2;K[j:j+2,j:j+2]+=g*np.array([[1,-1],[-1,1]])
  A=np.block([[np.zeros((m,m)),np.eye(m)],[-np.linalg.solve(B,K),-np.linalg.solve(B,C)]]);ev,U=np.linalg.eig(A);assert np.max(ev.real)<0
  v=np.r_[np.zeros(m),np.linalg.solve(B,np.eye(m)[:,-1])];z=(U@(np.exp(np.outer(np.arange(N)/FS,ev))*(np.linalg.solve(U,v))[None,:]).T).T.real
  h=z[:,0];return h.astype(np.float32),{'equation':'M qdd+C qd+K q=b delta(t), y=q0','eigen_real_max':float(np.max(ev.real)),'coupling':coupling},None
 h,p,_=modal(r,'base');t=np.arange(N)/FS
 if kind=='finite_force':
  width=int(r.integers(4,13));force=np.exp(-.5*((np.arange(width)-width*.35)/(width*.2))**2);force/=force.sum();x=fftconvolve(h,force)[:N];p.update({'equation':'LTI h * finite asymmetric impact','width_samples':width});return x.astype(np.float32),p,force
 if kind=='double_hit':
  lag=int(r.integers(10,90));x=h.copy();x[lag:]+=.7*h[:-lag];p.update({'equation':'two known impulses to LTI','lag_samples':lag});return x,p,None
 if kind=='echo':
  lag=int(r.integers(60,210));x=h.copy();x[lag:]+=.55*h[:-lag];p.update({'equation':'stable feed-forward delayed reflection','lag_samples':lag});return x,p,None
 # Adaptive 2-state nonlinear/time-varying system, independent of source's closed modal sum.
 f=float(r.uniform(25,60));w=2*np.pi*f;alpha=.012*w;initial=float(r.uniform(.7,1.2));
 def fun(t,z):
  q,v=z;stiff=w*w*q;damp=2*alpha*v
  if kind=='duffing_hard':stiff+=.5*w*w*q**3
  if kind=='duffing_soft':stiff-=.2*w*w*q**3
  if kind=='nonlinear_damping':damp+=.4*w*abs(v)*v/max(w,1)
  if kind=='time_varying':stiff*=1+.2*t/4
  if kind=='piecewise_stiffness':stiff*=1+(.3 if t>1.5 else 0)
  return [v,-damp-stiff]
 tt=np.arange(N)/FS;z=solve_ivp(fun,(0,tt[-1]),[0,initial*w],t_eval=tt,rtol=2e-6,atol=2e-8,max_step=1/FS);assert z.success
 x=z.y[0];p={'equation':kind,'f_hz':f,'initial_velocity':initial*w,'solver':'DOP853 requested? actual scipy default RK45','finite':bool(np.isfinite(x).all())}
 return x.astype(np.float32),p,None
def generate(split):
 plan=get('RESOURCE_PLAN_LOCKED.json');isdev=split=='DEV';n_id=plan['ID_DEV' if isdev else 'ID_CONFIRM'];n_ood=plan['OOD_DEV_per_family' if isdev else 'OOD_CONFIRM_per_family'];purpose=201 if isdev else 202
 x,b,theta=V.S.clean(n_id,SEED+purpose);ids=[];meta=[];allx=[];family=[];label=[]
 for i in range(n_id):ids.append(f'ID_{split}_{i:04d}');allx.append(x[i]);family.append('ID');label.append('ID');meta.append(json.dumps(theta[i],default=lambda y:y.tolist()))
 rejected=[]
 for fi,(name,kind) in enumerate(FAMILIES):
  for i in range(n_ood):
   r=rng(301 if isdev else 302,fi,i)
   try:
    xx,pars,force=(modal(r,name) if kind=='PARAM_OOD' else mechanical(r,name));xx=xx.astype(np.float32);assert len(xx)==N and np.isfinite(xx).all() and np.max(np.abs(xx))<100
    ids.append(f'{split}_{name}_{i:04d}');allx.append(xx);family.append(name);label.append(kind);meta.append(json.dumps(pars,allow_nan=False))
   except Exception as e:rejected.append({'split':split,'family':name,'index':i,'error':repr(e)})
 x=np.stack(allx);assert len({arrsha(v) for v in x})==len(x);npz(f'DATA/{split}.npz',x=x,sample_id=np.array(ids),family=np.array(family),label=np.array(label),params_json=np.array(meta),branch=np.r_[b,np.array(['not_applicable']*(len(x)-n_id))]);rows(f'GENERATOR_QC/REJECTED_{split}.csv',rejected)
 put(f'DATA/{split}_manifest.json',{'n_ID':n_id,'n_OOD':len(x)-n_id,'n_rejected':len(rejected),'sha256':sha(D/f'DATA/{split}.npz'),'source':'independent clean streams; force data in params where applicable; all values normalized synthetic response, no SI unit'})
 done('generate_'+split.lower(),[f'DATA/{split}.npz',f'DATA/{split}_manifest.json',f'GENERATOR_QC/REJECTED_{split}.csv'] if rejected else [f'DATA/{split}.npz',f'DATA/{split}_manifest.json']);return len(x)
def generate_dev():return generate('DEV')
def generate_confirm():return generate('CONFIRM')
def charge(ordinary=0,path=0):
 z=get('COMPUTE_LEDGER.json');z['ordinary_forward_equiv']+=ordinary;z['path_forward_equiv']+=path;p=get('RESOURCE_PLAN_LOCKED.json');assert z['ordinary_forward_equiv']<=p['max_ordinary_forward_equiv'] and z['path_forward_equiv']<=p['max_path_forward_equiv'];put('COMPUTE_LEDGER.json',z)
def metrics(p,x,tau):
 e=p.astype(np.float64)-x.astype(np.float64);clean=x.astype(np.float64);a={'MSE':float(np.mean(e*e)),'MSE_over_tau2':float(np.mean(e*e)/tau**2),'clean_rms':float(np.sqrt(np.mean(clean*clean))),'peak_bias':float(np.max(np.abs(p))-np.max(np.abs(x))),'early_MSE':float(np.mean(e[:64]**2)),'body_MSE':float(np.mean(e[64:-64]**2)),'tail_MSE':float(np.mean(e[-64:]**2))}
 z=np.fft.rfft(e)/N;freq=np.fft.rfftfreq(N,1/FS)
 for key,lo,hi in [('low',0,10),('main',10,220),('high',220,256),('all',0,256.1)]:
  mask=(freq>=lo)&(freq<hi);a['complex_'+key+'_MSE']=float(2*np.sum(np.abs(z[mask])**2))
 return a
def one_step_screen():
 n=V.net();state=V.model_state_hash(n);out=[];parent=[];plan=get('RESOURCE_PLAN_LOCKED.json')
 for split in ('DEV','CONFIRM'):
  dat=np.load(D/f'DATA/{split}.npz');x=dat['x'];p=np.zeros((len(x),2,3,N),np.float32);z=np.zeros_like(p);eps=np.empty_like(p)
  for ti,tau in enumerate(TAUS):
   for rep in range(2):eps[:,rep,ti]=rng(401,1 if split=='DEV' else 2,rep,ti).standard_normal(x.shape,dtype=np.float32)
   y=x[:,None,:]+np.float32(tau)*eps[:,:,ti];p[:,:,ti]=y;charge(ordinary=len(x)*2);z[:,:,ti]=V.D_np(n,y.reshape(-1,N),tau).reshape(len(x),2,N)
   for i in range(len(x)):
    for rep in range(2):
     a=metrics(y[i,rep],x[i],tau);b=metrics(z[i,rep,ti],x[i],tau)
     out.append({'split':split,'sample_id':str(dat['sample_id'][i]),'family':str(dat['family'][i]),'label':str(dat['label'][i]),'branch':str(dat['branch'][i]),'tau':tau,'rep':rep,'noisy_MSE':a['MSE'],'D_MSE':b['MSE'],'gain':1-b['MSE']/a['MSE'],'SNR_dB':float(20*np.log10(max(a['clean_rms'],1e-12)/tau)),'clean_rms':a['clean_rms'],'D_peak_bias':b['peak_bias'],'D_early_MSE':b['early_MSE'],'D_body_MSE':b['body_MSE'],'D_tail_MSE':b['tail_MSE'],**{k+'_noisy':v for k,v in a.items() if k.startswith('complex_')},**{k+'_D':v for k,v in b.items() if k.startswith('complex_')}})
  npz(f'PREDICTIONS/{split}.npz',noisy=p,D=z,epsilon=eps,sample_id=dat['sample_id']);event('one_step_screen','PROGRESS',{'split':split,'parents':len(x)})
 assert V.model_state_hash(n)==state;rows('ONE_STEP_RESULTS.csv',out)
 for (split,f,tau) in {(r['split'],r['family'],r['tau']) for r in out}:
  q=[r for r in out if r['split']==split and r['family']==f and r['tau']==tau];by={}
  for r in q:by.setdefault(r['sample_id'],[]).append(r)
  gain=np.array([np.mean([z['gain'] for z in v]) for v in by.values()]);parent.append({'split':split,'family':f,'label':q[0]['label'],'tau':tau,'n_parent':len(by),'gain_mean':float(gain.mean()),'gain_median':float(np.median(gain)),'harm_rate':float(np.mean(gain<0)),'gain_p10':float(np.quantile(gain,.1)),'gain_p90':float(np.quantile(gain,.9)),'D_MSE':float(np.mean([r['D_MSE'] for r in q])),'noisy_MSE':float(np.mean([r['noisy_MSE'] for r in q])),'complex_main_D':float(np.mean([r['complex_main_MSE_D'] for r in q])),'complex_main_noisy':float(np.mean([r['complex_main_MSE_noisy'] for r in q]))})
 rows('FAMILY_LEVEL_RESULTS.csv',parent);done('one_step_screen',['ONE_STEP_RESULTS.csv','FAMILY_LEVEL_RESULTS.csv','PREDICTIONS/DEV.npz','PREDICTIONS/CONFIRM.npz']);return len(parent)
def posterior_subset():
 # Preset first two clean parents in each valid family, independent of CONFIRM outcomes.
 data=np.load(D/'DATA/CONFIRM.npz');pred=np.load(D/'PREDICTIONS/CONFIRM.npz');n=V.net();before=V.model_state_hash(n);out=[];assets=[]
 for fam in ['ID']+[f for f,_ in FAMILIES]:
  ids=np.flatnonzero(data['family']==fam)[:2]
  if len(ids)<2:continue
  for i in ids:
   for ti in (1,2):
    tau=TAUS[ti];y=pred['noisy'][i,0,ti];clean=data['x'][i];g=V.grid(tau,256);rr=rng(501,int(i),ti);noise=rr.standard_normal((128,16,N),dtype=np.float32)
    # Sum paired variance-time increments to requested 128-step path grid.
    v=g[::2];inc=noise*np.sqrt(-np.diff(v)).astype(np.float32)[:,None,None];charge(ordinary=16,path=16*128);endpoint=V.integrate(n,np.tile(y,(16,1)),v,inc);term=V.D_np(n,endpoint,V.RHO);means={'TRUNCATED_MEAN':endpoint.mean(0),'TERMINAL_D_MEAN':term.mean(0),'ONE_STEP_D':pred['D'][i,0,ti],'NOISY':y}
    for method,val in means.items():out.append({'family':fam,'label':str(data['label'][i]),'sample_id':str(data['sample_id'][i]),'tau':tau,'method':method,**metrics(val,clean,tau)})
    asset=f'POSTERIOR/{fam}_{i}_{ti}.npz';npz(asset,endpoint=endpoint,terminal_D=term,y=y,clean=clean,grid=v,noise_rng_state=np.array(json.dumps(rr.bit_generator.state)));assets.append(asset)
 assert V.model_state_hash(n)==before;rows('POSTERIOR_SUBSET_RESULTS.csv',out);done('posterior_subset',['POSTERIOR_SUBSET_RESULTS.csv',*assets]);return len(out)
def diagnostics():
 a=tab('FAMILY_LEVEL_RESULTS.csv');bad=[r for r in a if r['split']=='DEV' and float(r['harm_rate'])>.1];rows('HARM_CASES.csv',bad)
 # Low-cost offline orthogonal-wavelet check on actual DEV harm families; no model calls.
 from wavelet_bridge import wave
 data=np.load(D/'DATA/DEV.npz');pred=np.load(D/'PREDICTIONS/DEV.npz');families={r['family'] for r in bad};out=[]
 for i in range(len(data['x'])):
  if str(data['family'][i]) not in families:continue
  for ti,tau in enumerate(TAUS):
   e=pred['D'][i,0,ti].astype(float)-data['x'][i].astype(float);w=wave(e[None])[0];assert abs(np.mean(w*w)-np.mean(e*e))<1e-9
   out.append({'sample_id':str(data['sample_id'][i]),'family':str(data['family'][i]),'tau':tau,'wavelet_energy':float(np.mean(w*w)),'time_energy':float(np.mean(e*e))})
 rows('DIAGNOSTICS/WAVELET/DEV_HARM_ENERGY.csv',out);done('diagnostics',['HARM_CASES.csv']+(['DIAGNOSTICS/WAVELET/DEV_HARM_ENERGY.csv'] if out else []));return {'harm_family_tau':len(bad)}
def image_mapping():
 (D/'WAVELET_IMAGE_MAPPING.md').write_text('# 图像方法映射\n\n本轮仅对实际有害 DEV 家族做离线周期正交小波能量核验。子带能量或视觉相似不能识别唯一根因。对应图像去噪的过度平滑、动态范围失配、似然错设均是候选机制；本轮无训练干预。\n',encoding='utf8');done('image_mapping',['WAVELET_IMAGE_MAPPING.md'])
def report():
 subprocess.run([sys.executable,str(D/'analyze.py')],cwd=ROOT,check=True)
 a=tab('FAMILY_LEVEL_RESULTS.csv');conf=[r for r in a if r['split']=='CONFIRM'];ids=[r for r in conf if r['label']=='ID'];par=[r for r in conf if r['label']=='PARAM_OOD'];mech=[r for r in conf if r['label']=='MECH_OOD'];p=tab('POSTERIOR_SUBSET_RESULTS.csv');ledger=get('COMPUTE_LEDGER.json');amp=tab('AMPLITUDE_CONTEXT.csv');small=[r for r in amp if r['split']=='CONFIRM' and float(r['D_risk_over_zero_risk'])>=1]
 def avg(z,k):return np.mean([float(v[k]) for v in z]) if z else float('nan')
 lines=['# 窄训练律 × 广域 OOD 冻结先验测试','',f"状态：部分完成，训练更新0；ID父 {get('DATA/CONFIRM_manifest.json')['n_ID']}，OOD父 {get('DATA/CONFIRM_manifest.json')['n_OOD']}。源SHA与支持见审计。",'',f"计算：一步前向 {ledger['ordinary_forward_equiv']} 样本等价；路径 {ledger['path_forward_equiv']}。",'', '|类别|家族×tau|平均gain|平均harm rate|','|---|---:|---:|---:|']
 for label,z in [('ID',ids),('PARAM_OOD',par),('MECH_OOD',mech)]:lines.append(f'|{label}|{len(z)}|{avg(z,"gain_mean"):.3g}|{avg(z,"harm_rate"):.3g}|')
 lines+=['','全部家族逐尺度见 `FAMILY_LEVEL_RESULTS.csv`；父级观测见 `ONE_STEP_RESULTS.csv`。原训练在线生成，TRAIN_REFERENCE不是历史样本。此数据是合成归一化响应；参数越界与机制改变分列，自然部署频率未知。',f'**关键限制：{len(small)}/{len(amp)//2} 个确认集 family×tau 单元的 D 风险不低于直接输出零信号。** 若clean幅值很小，优于noisy可能只是把输入压到零附近；不能据高gain断言恢复了新机械结构。逐族clean RMS、D/零估计器风险及父级区间见 `AMPLITUDE_CONTEXT.csv` 和图。','', '|CONFIRM family|tau|n父|clean RMS中位|D/noisy改善|harm率|D/零输出风险|','|---|---:|---:|---:|---:|---:|---:|']
 for r in sorted((q for q in amp if q['split']=='CONFIRM'),key=lambda q:(q['family'],float(q['tau']))):lines.append(f"|{r['family']}|{r['tau']}|{r['n_parent']}|{float(r['clean_rms_median']):.3g}|{float(r['gain_mean']):.3g}|{float(r['harm_rate']):.3g}|{float(r['D_risk_over_zero_risk']):.3g}|")
 lines+=['',f"多步结果 {len(p)} 行见 `POSTERIOR_SUBSET_RESULTS.csv`；每家族仅2父、tau=.05/.1、M16，不能泛化为全家族结论，更不能称clean后验精确覆盖。小波只离线定位DEV有害家族。当前未提供实测力/响应或受控强结构先验，不足以严格宣称‘弱先验优于强先验’。",'','数值核验：5个非线性/时变代表DEV样本以高精度DOP853及半步上限重算，相对RMS差见 `GENERATOR_QC/nonlinear_step_halving.json`，范围约5.25e-6至4.96e-5；这不是每个父样本的完整求解器认证。`weak_mode` 是原模态项的显式系数覆盖，而原随机Q可偶然产生很弱项，故该单元不应单独作为严格全新动力学证据。','', '未完成：OBS_OOD/TASK_OOD、强先验对照、弱成分定量保真、独立偏差方差及全部生成器的数值收敛验证；这些不被记为已通过。']
 (D/'GENERALIZATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');(D/'DECISION.md').write_text('# 决策\n\n本轮提供冻结模型对多个合成OOD家族的描述性证据。因小幅值族的一步D改善可能来自近零输出，且新生成器数值合同和部分结构保真指标尚未全面完成，不发布强泛化结论，不启动训练。下一步先补生成器数值验证与幅值匹配的结构保真检查。\n',encoding='utf8');(D/'REPRODUCE.md').write_text('# 复现\n\n在项目根使用本文件 `--stage <name> --resume`，顺序和SHA见 `RUN_STATUS.json`。不改历史权重。\n',encoding='utf8');done('report',['GENERALIZATION_REPORT.md','DECISION.md','REPRODUCE.md','AMPLITUDE_CONTEXT.csv','FIGURES/gain_heatmap.png','FIGURES/D_over_zero_heatmap.png','FIGURES/posterior_subset.png']);return len(conf)
def main():
 q=argparse.ArgumentParser();q.add_argument('--stage',choices=STAGES+('all',),default='all');q.add_argument('--resume',action='store_true');q.add_argument('--dry-run',action='store_true');a=q.parse_args();plan=STAGES if a.stage=='all' else (a.stage,)
 if a.dry_run:print({'stages':plan,'status':get('RUN_STATUS.json') if (D/'RUN_STATUS.json').exists() else None});return
 for stage in plan:
  if stage!='audit':check();st=get('RUN_STATUS.json')[stage]
  else:st={'state':'PENDING'}
  if st['state']=='DONE':
   assert all(sha(D/p)==h for p,h in st['assets'].items())
   if a.resume:print(stage,'CACHED');continue
   raise RuntimeError('DONE; use --resume')
  t=time.perf_counter()
  try:print(stage,globals()[stage](),flush=True);event(stage,'DONE',time.perf_counter()-t)
  except Exception as e:event(stage,'FAILED',{'error':repr(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
