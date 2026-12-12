"""Frozen hammer-response denoising inventory; wavelets are offline only."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,sys,time,traceback,uuid,copy,subprocess,datetime
from pathlib import Path
import numpy as np,scipy.signal as signal
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
sys.path=[p for p in sys.path if Path(p).resolve()!=D] # historical modules import their own run.py
sys.path[:0]=[str(ROOT/'experiments/dsm_vs_flow_matching_mechanical_v1'),str(ROOT/'diagnostics/unconditional_segmented_marginal_v1'),str(ROOT/'diagnostics/wavelet_diagnostic_bridge_v1')]
import run_experiment as E
import segmented as S
from wavelet_bridge import wave,wave_t
SEED=731274901;STAGES=('audit','toy_posterior','data','denoising','spectrum_frf','posterior','failures','wavelet','discrimination','mapping','report')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng(p,*extra):return np.random.default_rng(np.random.SeedSequence([SEED,p,*extra]))
def savej(path,obj):
 f=D/path;f.parent.mkdir(parents=True,exist_ok=True);t=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp')
 t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
 for i in range(6):
  try:os.replace(t,f);return
  except PermissionError:
   if i==5:raise
   time.sleep(.05*(i+1))
def read(path):return json.loads((D/path).read_text(encoding='utf8'))
def csvout(path,rows):
 if not rows:return
 f=D/path;f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('w',newline='',encoding='utf-8-sig') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def tab(path):
 with (D/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def log(path,obj):
 f=D/path;f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('a',encoding='utf8') as h:h.write(json.dumps(obj,allow_nan=False)+'\n')
def hashes():
 return {str(p.relative_to(ROOT)):sha(p) for p in [E.ckpath('DSM_MATCHED',0,8000),E.ckpath('DSM_MATCHED',1,8000),S.C.CK,ROOT/'train_score.py',ROOT/'diagnostics/unconditional_segmented_marginal_v1/segmented.py',ROOT/'diagnostics/corrected_sigma_single_impact_posterior_v1/posterior_common.py',ROOT/'diagnostics/wavelet_diagnostic_bridge_v1/wavelet_bridge.py']}
def backend():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available();return {'python':sys.version.split()[0],'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'precision':'FP32 no autocast TF32 off MATH attention','cpu_threads':1}
def charge(**kw):
 z=read('COMPUTE_LEDGER.json')
 for k,v in kw.items():z[k]=z.get(k,0)+v
 assert z['optimizer_updates']==0 and z['posterior_forward_equivalents']<=read('PROTOCOL_LOCKED.json')['limits']['posterior_forward_equivalents'] and z['tweedie_forward_equivalents']<=24000
 savej('COMPUTE_LEDGER.json',z)
def status(stage,state,paths=()):
 z=read('RUN_STATUS.json');z[stage]={'state':state,'assets':{str(p):sha(D/p) for p in paths},'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())};savej('RUN_STATUS.json',z)
def model(which):
 if which=='BASE20':return S.C.model(S.C.source()['ema'],device='cuda').eval().requires_grad_(False)
 seed=int(which[-1]);ck=torch.load(E.ckpath('DSM_MATCHED',seed,8000),map_location='cpu',weights_only=False)
 net=E.model('DSM_MATCHED',seed).cuda().eval().requires_grad_(False);net.load_state_dict(ck['ema'],strict=True);return net
def q(net,u,sigma,batch=16):
 out=[];s=np.asarray(sigma,np.float32)
 if s.ndim==0:s=np.full(len(u),float(s),np.float32)
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  for k in range(0,len(u),batch):
   x=torch.as_tensor(u[k:k+batch,None],device='cuda',dtype=torch.float32);v=torch.as_tensor(s[k:k+batch],device='cuda')
   f=net.raw(x,v)[:,0];a=v[:,None].square()+net.sigma_data**2
   z=-v[:,None]*x[:,0]/a+(net.sigma_data/a.sqrt())*f
   out.append(z.cpu().numpy())
 return np.concatenate(out)
def smoother(y):
 # Zero-phase fixed frequency taper, known generator support <=220 Hz; no clean tuning.
 f=np.fft.rfftfreq(y.shape[-1],1/512);w=np.ones_like(f);i=(f>230)&(f<240);w[i]=.5*(1+np.cos(np.pi*(f[i]-230)/10));w[f>=240]=0
 return np.fft.irfft(np.fft.rfft(y,axis=-1)*w,n=y.shape[-1],axis=-1).astype(np.float32)
def boot_ci(v,branch,reps=2000,seed=90):
 v=np.asarray(v,float);branch=np.asarray(branch);loc=np.flatnonzero(branch=='local');glob=np.flatnonzero(branch=='global');r=rng(seed);a=[]
 for _ in range(reps):
  ii=np.r_[r.choice(loc,len(loc),replace=True),r.choice(glob,len(glob),replace=True)];a.append(float(np.mean(v[ii])))
 return [float(t) for t in np.quantile(a,[.025,.975])]
def benchmark():
 # Benchmarks are excluded from research panels; fixed small inputs only.
 hw=backend();x,_,_=S.clean(2,9911);e=rng(9912).standard_normal(x.shape,dtype=np.float32);u=x+.05*e
 net=model('BASE20');torch.cuda.synchronize();t=time.perf_counter();qq=q(net,u,.05);torch.cuda.synchronize();forward=time.perf_counter()-t
 t=time.perf_counter();dd=u+.05*qq;_ = np.mean((dd-x)**2);tweedie=time.perf_counter()-t
 t=time.perf_counter();_ = np.fft.rfft(u,axis=-1);fft=time.perf_counter()-t
 t=time.perf_counter();_ = wave(u.astype(np.float64));wave_s=time.perf_counter()-t
 t=time.perf_counter();_ = S.clean(8,9913);clean=time.perf_counter()-t
 # A short 4-step prefix only, not a scientific posterior sample.
 v=np.geomspace(.05**2,.003**2,5);state=u[:1].copy();t=time.perf_counter()
 for k in range(4):
  sig=math.sqrt(float(v[k]));state=state+np.float32((v[k]-v[k+1])/sig)*q(net,state,sig)+math.sqrt(float(v[k]-v[k+1]))*rng(9914,k).standard_normal(state.shape,dtype=np.float32)
 step=(time.perf_counter()-t)/4
 return {'hardware':hw,'clean8_seconds':clean,'forward2_seconds':forward,'Tweedie2_seconds':tweedie,'FFT2_seconds':fft,'wave2_seconds':wave_s,'posterior_step1_seconds':step,'estimated_posterior_path16x512_seconds':step*16*512,'gpu_peak_bytes':torch.cuda.max_memory_allocated(),'benchmark_forward_equiv':6,'benchmark_conditional_steps':4}
def audit():
 if (D/'PROTOCOL_LOCKED.json').exists():assert hashes()==read('SOURCE_IDENTITIES.json')['files'];return 'CACHED'
 assert Path.cwd()==ROOT and S.C.sha(S.C.CK)==S.C.SHA
 assert sha(E.ckpath('DSM_MATCHED',0,8000))=='cc0b4c4b87fdce43b90cca12a6fbb83b6c81878dd777f6c7ee816b4a63a06736'
 assert sha(E.ckpath('DSM_MATCHED',1,8000))=='16cdb32da448ce5b3915ea83213973674d5a6ba4d1f86e7ee0eaa683626e6e02'
 bench=benchmark();savej('BENCHMARK.json',bench)
 prot={'uuid':uuid.uuid4().hex,'locked_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'root_seed':SEED,'generator':'JREF times ideal impulse h(theta) divided by fixed SCALE; local/global 1/2; 2048 at fs512, 4s; response coordinate physical sensor unit not independently calibrated','observations':'synthetic normalized white Gaussian y=x+tau epsilon only; tau [.01,.05,.1] inside training [.003,1]; two independent epsilon and antithetic per parent','dev_parents':64,'confirm_parents':128,'posterior_dev_observations':8,'posterior_paths_each':16,'posterior_rho':.003,'posterior_grids':[256,512],'models':['BASE20_EMA','DSM_MATCHED_seed0_EMA'],'comparison':['noisy','fixed_fft_230_240_taper','one_step_D'],'spectrum':'rFFT Hann window, no detrend, 10-220Hz, same scale/grid; phase mask clean magnitude above fixed parent 75th percentile within band','main_response':'per-parent mean full MSE, middle, tail63, last, peak; bootstrap local/global parents 2000','main_spectrum':'per-parent Hann complex spectrum MSE in 10-220Hz and fixed low/high bands 10-100/100-220','wavelet':'offline periodic orthogonal db4 level5; no coefficient edits','failure_rule':'DEV harmful if paired 95% parent CI relative noisy or traditional baseline excludes 0 in time or spectrum; confirm once after selection; no post-hoc threshold changes','discrimination_tests':['matched vs mismatched sigma negative control on same y','low/high frequency attenuation and window boundary of fixed spectral comparator'],'limits':{'optimizer_updates':0,'posterior_forward_equivalents':150000},'compute_reduction':'if posterior model or toy fails, continue D/spectrum/wavelet; posterior use first8 DEV observations only; no extra seeds','source_hashes':hashes(),'benchmark':bench}
 savej('PROTOCOL_LOCKED.json',prot);savej('SOURCE_IDENTITIES.json',{'files':hashes(),'BASE20_checkpoint':str(S.C.CK),'BASE20_EMA_parameter_sha256':S.C.EMA_SHA,'DSM_MATCHED_checkpoints':[str(E.ckpath('DSM_MATCHED',i,8000)) for i in (0,1)],'global_scale':float(E.M.SCALE),'git_commit':None,'git_state':'no HEAD commit available in current checkout'})
 savej('DATA_SPLIT_MANIFEST.json',{'historical':'existing panels are development/history only','DEV':{'n_parent':64,'clean_purpose':101,'noise_purpose':102},'CONFIRM':{'n_parent':128,'clean_purpose':201,'noise_purpose':202,'use':'once after DEV failure and metric selection'},'no_parent_overlap_expected':True})
 savej('COMPUTE_LEDGER.json',{'optimizer_updates':0,'bench_forward_equiv':bench['benchmark_forward_equiv'],'bench_conditional_steps':bench['benchmark_conditional_steps'],'tweedie_forward_equivalents':0,'posterior_forward_equivalents':0,'source_files_modified':0,'failures':[]})
 savej('RUN_STATUS.json',{s:{'state':'PENDING','assets':{}} for s in STAGES});savej('RUN_MANIFEST.json',{'start_utc':prot['locked_utc'],'start_monotonic':time.monotonic(),'python':sys.executable,'cwd':str(Path.cwd()),'hardware':bench['hardware'],'gpu_peak_benchmark_bytes':bench['gpu_peak_bytes']})
 (D/'METRIC_CONTRACT.md').write_text('# 指标合同\n\n`x` 是固定全局标尺下的四秒理想冲量机械响应；物理传感器量纲没有独立校准。`tau` 为归一化坐标的合成白噪声SD，和DSM人工sigma只有在此加性白噪声实验下可对齐。`q=σs`；`D=y+σq(y,σ)`是点估计，非随机后验样本。\n\n响应MSE按2048点平均，主体1:-64、尾63=-64:-1、末点=-1另列。谱采用相同Hann窗、rFFT、`1/sum(window)`复幅度标尺，10–220Hz主带。复谱误差使用复差平方，不能只看模。相位仅clean参考幅度足够的频点计算并报告掩码数。父结构为bootstrap单位；同父两epsilon及反向不独立。\n\n没有配对有效数字力时FRF不可测；响应谱不能写作FRF。正噪声层条件反向路径止于ρ=.003，不能称严格clean后验样本，也不能将先验无条件路径改名为后验。小波仅离线作正交诊断。\n',encoding='utf8')
 status('audit','DONE',['BENCHMARK.json','PROTOCOL_LOCKED.json','SOURCE_IDENTITIES.json','DATA_SPLIT_MANIFEST.json','METRIC_CONTRACT.md'])
 return 'DONE'
def toy_posterior():
 C=np.array([[.04,.012],[.012,.7]],np.float64);tau=.1;y=np.array([.13,-.41]);S0=C+tau*tau*np.eye(2)
 mu=C@np.linalg.solve(S0,y);cov=C-C@np.linalg.solve(S0,C)
 assert np.min(np.linalg.eigvalsh(cov))>0
 r=rng(310);paths=4096;v=np.linspace(tau*tau,0.,513);z=np.tile(y,(paths,1))
 for k in range(512):
  dv=v[k]-v[k+1];z=z-dv*np.linalg.solve(C+v[k]*np.eye(2),z.T).T+math.sqrt(dv)*r.standard_normal(z.shape)
 mean=z.mean(0);actual=np.cov(z.T);se=np.sqrt(np.diag(cov)/paths)
 mean_z=float(np.max(np.abs((mean-mu)/se)));cov_rel=float(np.linalg.norm(actual-cov)/np.linalg.norm(cov))
 # Independently varying observations, with each interval judged under its own posterior.
 ys=r.multivariate_normal([0,0],S0,64);xs=np.empty_like(ys);hits=[]
 for j,yy in enumerate(ys):
  mm=C@np.linalg.solve(S0,yy);xs[j]=r.multivariate_normal(mm,cov)
  hits.append(np.abs(xs[j]-mm)<=1.645*np.sqrt(np.diag(cov)))
 coverage=np.mean(hits,axis=0);tweedie=y+tau*tau*(-np.linalg.solve(S0,y))
 ok=bool(mean_z<4 and cov_rel<.1 and np.all((coverage>.78)&(coverage<.98)) and np.allclose(tweedie,mu,atol=1e-12))
 out={'C':C.tolist(),'tau':tau,'fixed_y':y.tolist(),'exact_mean':mu.tolist(),'empirical_mean':mean.tolist(),'mean_max_standard_errors':mean_z,'exact_cov':cov.tolist(),'empirical_cov':actual.tolist(),'cov_relative_Frobenius':cov_rel,'nominal_90pct_coverage_by_coordinate':coverage.tolist(),'n_independent_observations':64,'n_paths_fixed_y':paths,'steps':512,'tweedie_max_abs_error':float(np.max(np.abs(tweedie-mu))),'pass':ok,'sampler':'reverse VE Euler with exact Gaussian score, stochastic sqrt(dv) increments, zero terminal variance'}
 savej('TOY_POSTERIOR_TESTS/results.json',out)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(5,5));ax.scatter(z[:1000,0],z[:1000,1],s=3,alpha=.2);ax.plot(mu[0],mu[1],'rx',label='exact posterior mean');ax.legend();ax.set(xlabel='x[0]',ylabel='x[1]',title='Fixed-observation Gaussian posterior');fig.tight_layout();fig.savefig(D/'TOY_POSTERIOR_TESTS/scatter.png',dpi=150);plt.close(fig)
 status('toy_posterior','DONE' if ok else 'BLOCKED',['TOY_POSTERIOR_TESTS/results.json','TOY_POSTERIOR_TESTS/scatter.png']);return out
def data():
 p=read('PROTOCOL_LOCKED.json');rows=[]
 for name,n,purpose in [('DEV',64,101),('CONFIRM',128,201)]:
  x,b,t=S.clean(n,purpose);ep=rng(102 if name=='DEV' else 202).standard_normal((n,2,2048),dtype=np.float32)
  ids=np.array([f'{name}_{i:03d}' for i in range(n)]);f=D/f'DATA_MANIFESTS/{name}.npz';f.parent.mkdir(parents=True,exist_ok=True)
  with f.open('wb') as h:np.savez_compressed(h,x=x,epsilon=ep,branch=b,truth_json=t,sample_id=ids)
  rows.append({'split':name,'asset':str(f.relative_to(D)),'sha256':sha(f),'x_sha256':arrsha(x),'epsilon_sha256':arrsha(ep),'n_parent':n,'n_local':int(np.sum(b=='local')),'n_global':int(np.sum(b=='global')),'purpose_clean':purpose,'purpose_epsilon':102 if name=='DEV' else 202,'sample_id_first':str(ids[0]),'sample_id_last':str(ids[-1]),'clean_rms_median':float(np.median(np.sqrt(np.mean(x.astype(float)**2,axis=1))))})
 assert len({arrsha(a) for name in ('DEV','CONFIRM') for a in np.load(D/f'DATA_MANIFESTS/{name}.npz')['x']})==192
 savej('DATA_MANIFESTS/identities.json',{'splits':rows,'sigma_noise':[.01,.05,.1],'observations_per_parent_tau':4,'generator':'source S.clean, fixed global SCALE, 50/50 branch, separate seed purposes; independent FP32 white noise and antithetic signs','history_overlap':'not exhaustively compared with historical arrays; seed purposes distinct, clean SHA distinct across new splits'})
 status('data','DONE',['DATA_MANIFESTS/identities.json','DATA_MANIFESTS/DEV.npz','DATA_MANIFESTS/CONFIRM.npz']);return rows
def loadsplit(name):
 z=np.load(D/f'DATA_MANIFESTS/{name}.npz',allow_pickle=False);return {k:z[k] for k in z.files}
def observations(z,tau):
 e=z['epsilon'];return (z['x'][:,None,:]+np.float32(tau)*np.stack([e[:,0],-e[:,0],e[:,1],-e[:,1]],axis=1)).astype(np.float32)
def response_metrics(pred,x,y):
 # [parent,repeat,time] to [parent,repeat] then parent average.
 d=(pred.astype(np.float64)-x[:,None].astype(np.float64));n=y.astype(np.float64)-x[:,None].astype(np.float64)
 eps=1e-30;mse=np.mean(d*d,axis=-1);nmse=np.mean(n*n,axis=-1);xx=np.mean(x.astype(float)**2,axis=-1)
 return {'mse':mse.mean(1),'mae':np.mean(np.abs(d),axis=(1,2)),'snr_improvement_db':(10*np.log10((nmse+eps)/(mse+eps))).mean(1),'middle_mse':np.mean(d[:,:,1:-64]**2,axis=(1,2)),'tail63_mse':np.mean(d[:,:,-64:-1]**2,axis=(1,2)),'last_mse':np.mean(d[:,:,-1]**2,axis=1),'peak_abs_bias':(np.max(np.abs(pred),axis=-1)-np.max(np.abs(x),axis=-1)[:,None]).mean(1),'peak_time_error_samples':(np.argmax(np.abs(pred),axis=-1)-np.argmax(np.abs(x),axis=-1)[:,None]).mean(1),'residual_clean_corr':np.sum(d*x[:,None],axis=(1,2))/(np.linalg.norm(d.reshape(len(d),-1),axis=1)*np.linalg.norm(np.tile(x[:,None],(1,4,1)).reshape(len(x),-1),axis=1)+eps)}
def denoising():
 z=loadsplit('DEV');x=z['x'];rows=[];summary=[]
 nets={name:model(name) for name in ('BASE20','DSM0')}
 for tau in (.01,.05,.1):
  y=observations(z,tau);flat=y.reshape(-1,2048);pred={'noisy':y,'fixed_filter':smoother(flat).reshape(y.shape)}
  for name,net in nets.items():
   qq=q(net,flat,tau);pred[name+'_D']=(flat+np.float32(tau)*qq).reshape(y.shape).astype(np.float32)
   charge(tweedie_forward_equivalents=len(flat))
  f=D/f'TIME_DOMAIN_DENOISING/DEV_tau{tau:.3f}.npz';f.parent.mkdir(parents=True,exist_ok=True)
  with f.open('wb') as h:np.savez_compressed(h,**pred)
  for name,out in pred.items():
   metrics=response_metrics(out,x,y)
   for i in range(len(x)):
    row={'split':'DEV','tau':tau,'parent_id':str(z['sample_id'][i]),'branch':str(z['branch'][i]),'method':name,'clean_rms':float(np.sqrt(np.mean(x[i].astype(float)**2)))}
    row.update({k:float(v[i]) for k,v in metrics.items()});rows.append(row)
   summary.append({'split':'DEV','tau':tau,'method':name,**{k:float(np.mean(v)) for k,v in metrics.items()},'mse_parent_CI95':boot_ci(metrics['mse'],z['branch'],seed=int(tau*10000)+len(name))})
 csvout('TIME_DOMAIN_DENOISING/parent_metrics.csv',rows);savej('TIME_DOMAIN_DENOISING/summary.json',summary)
 status('denoising','DONE',['TIME_DOMAIN_DENOISING/parent_metrics.csv','TIME_DOMAIN_DENOISING/summary.json']+[f'TIME_DOMAIN_DENOISING/DEV_tau{t:.3f}.npz' for t in (.01,.05,.1)])
 return summary
def spectrum_frf():
 z=loadsplit('DEV');x=z['x'].astype(np.float64);w=np.hanning(2048);f=np.fft.rfftfreq(2048,1/512);xf=np.fft.rfft(x*w,axis=-1)/w.sum()
 bands={'main':(10,220),'low':(10,100),'high':(100,220)};rows=[];summ=[]
 for tau in (.01,.05,.1):
  with np.load(D/f'TIME_DOMAIN_DENOISING/DEV_tau{tau:.3f}.npz') as pred:
   for name in pred.files:
    pf=np.fft.rfft(pred[name].astype(float)*w,axis=-1)/w.sum();err=pf-xf[:,None,:]
    for band,(lo,hi) in bands.items():
     ix=(f>=lo)&(f<=hi);e=err[:,:,ix];zerr=np.mean(np.abs(e)**2,axis=(1,2));bias=np.mean(np.abs(np.mean(e,axis=1))**2,axis=1);var=np.mean(np.abs(e-np.mean(e,axis=1,keepdims=True))**2,axis=(1,2))
     assert np.allclose(zerr,bias+var,rtol=1e-10,atol=1e-18)
     ref=np.mean(np.abs(xf[:,ix])**2,axis=1);phase=[];nphase=[]
     for i in range(len(x)):
      mask=np.abs(xf[i,ix])>np.quantile(np.abs(xf[i,ix]),.75)
      d=np.angle(pf[i][:,ix][:,mask]*np.conj(xf[i,ix][mask])[None,:]);phase.append(float(np.mean(np.abs(d))));nphase.append(int(mask.sum()))
     for i in range(len(x)):
      rows.append({'split':'DEV','tau':tau,'method':name,'band':band,'parent_id':str(z['sample_id'][i]),'branch':str(z['branch'][i]),'complex_mse':float(zerr[i]),'complex_relative_mse':float(zerr[i]/max(ref[i],1e-30)),'complex_bias2':float(bias[i]),'complex_variance':float(var[i]),'phase_abs_rad_masked':phase[i],'phase_bin_count':nphase[i]})
     summ.append({'tau':tau,'method':name,'band':band,'complex_mse':float(zerr.mean()),'complex_bias2':float(bias.mean()),'complex_variance':float(var.mean()),'phase_abs_rad_masked':float(np.mean(phase)),'phase_bins_per_parent':int(nphase[0]),'complex_mse_CI95':boot_ci(zerr,z['branch'],seed=int(tau*10000)+len(name)+len(band))})
 csvout('SPECTRAL_VALIDATION/parent_metrics.csv',rows);savej('SPECTRAL_VALIDATION/summary.json',summ)
 (D/'FRF_VALIDATION').mkdir(exist_ok=True)
 (D/'FRF_VALIDATION/STATUS.md').write_text('# FRF_UNAVAILABLE_NO_MATCHED_INPUT\n\n本轮纯机械 `S.clean` 输出的是固定全局归一化的理想冲量响应。`Law.h` 中的 `JREF` 是标量冲量幅值，未生成、保存或同步采样一条测量力时序，也没有重复锤击的输入/输出配对谱。因而不能从响应 rFFT 构造有效 H1 或经验 FRF 协方差。本轮只评价响应复频谱；历史固定 FRF 数据不冒充本轮独立确认集。最小数据接口需同一击次同步的力 f(t)、响应 y(t)、采样率、时刻对齐、物理单位、重复击次及噪声记录。\n',encoding='utf8')
 status('spectrum_frf','DONE',['SPECTRAL_VALIDATION/parent_metrics.csv','SPECTRAL_VALIDATION/summary.json','FRF_VALIDATION/STATUS.md']);return summ
def posterior():
 toy=read('TOY_POSTERIOR_TESTS/results.json');f=D/'POSTERIOR_SAMPLING_VALIDATION/STATUS.md';f.parent.mkdir(parents=True,exist_ok=True)
 if not toy['pass']:
  f.write_text('# BLOCKED\nExact Gaussian conditional sampler toy failed; no mechanical posterior label assigned.\n',encoding='utf8');status('posterior','BLOCKED',['POSTERIOR_SAMPLING_VALIDATION/STATUS.md']);return 'BLOCKED'
 import importlib.util
 spec=importlib.util.spec_from_file_location('conditional_reference',ROOT/'diagnostics/corrected_sigma_single_impact_posterior_v1/posterior_common.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 z=loadsplit('DEV');tau=.05;y=observations(z,tau)[:8,0];x=z['x'][:8];net=model('BASE20');v=mod.grid(tau,512);r=rng(401);rows=[];fine_all=[];coarse_all=[];initial=q(net,y,tau);one=y+np.float32(tau)*initial
 for parent in range(8):
  inc=(r.standard_normal((512,16,2048),dtype=np.float32)*np.sqrt(np.diff(v)*-1).astype(np.float32)[:,None,None]);outs=[]
  for grid_v,steps in ((v,inc),(v[::2],inc.reshape(256,2,16,2048).sum(axis=1))):
   state=torch.as_tensor(np.tile(y[parent],(16,1)),device='cuda').float()
   with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
    for k in range(len(grid_v)-1):
     sig=math.sqrt(float(grid_v[k]));dv=float(grid_v[k]-grid_v[k+1]);qq=S.C.P.scaled_score_torch(net,state,sigma=sig)
     state=state+np.float32(dv/sig)*qq+torch.as_tensor(steps[k],device='cuda')
     if not bool(torch.isfinite(state).all()):raise FloatingPointError(f'posterior parent {parent}, step {k}')
   outs.append(state.cpu().numpy());charge(posterior_forward_equivalents=16*(len(grid_v)-1))
  fine,coarse=outs;fine_all.append(fine);coarse_all.append(coarse)
  mean=fine.mean(0);var=fine.var(0,ddof=1);coverage=np.mean((x[parent]>=np.quantile(fine,.05,axis=0))&(x[parent]<=np.quantile(fine,.95,axis=0)))
  rows.append({'parent_id':str(z['sample_id'][parent]),'tau':tau,'rho_end':.003,'paths':16,'fine_grid_steps':512,'coarse_grid_steps':256,'one_step_D_mse':float(np.mean((one[parent]-x[parent])**2)),'positive_layer_mean_mse':float(np.mean((mean-x[parent])**2)),'path_variance_mean':float(var.mean()),'pointwise_nominal90_clean_coverage_proxy':float(coverage),'fine_coarse_mean_rms':float(np.sqrt(np.mean((fine.mean(0)-coarse.mean(0))**2))),'mean_minus_D_rms':float(np.sqrt(np.mean((mean-one[parent])**2))),'one_step_D_vs_posterior_mean':'different estimands: D approximates clean conditional mean; path stops at rho=.003'})
 with (D/'POSTERIOR_SAMPLING_VALIDATION/DEV_paths.npz').open('wb') as h:np.savez_compressed(h,initial_y=y,clean_reference=x,one_step_D=one,fine=np.stack(fine_all),coarse=np.stack(coarse_all),sample_id=z['sample_id'][:8])
 csvout('POSTERIOR_SAMPLING_VALIDATION/metrics.csv',rows)
 f.write_text('# VALID_POSITIVE_NOISE_LAYER_ONLY\n\nExact Gaussian reverse VE toy passed. For 8 fixed DEV observations at tau=.05, 16 independent paths each were run with paired 256/512-step Brownian increments and fixed BASE20 EMA. Paths stop at rho=.003, without terminal D. These are conditional samples at a positive noise layer, not exact clean posterior samples. Coverage relative to the one observed clean signal is descriptive, not an exact calibration certificate.\n',encoding='utf8')
 status('posterior','DONE',['POSTERIOR_SAMPLING_VALIDATION/STATUS.md','POSTERIOR_SAMPLING_VALIDATION/metrics.csv','POSTERIOR_SAMPLING_VALIDATION/DEV_paths.npz']);return rows
def failures():
 # Selection is sealed before opening CONFIRM. A finding may be rejected by CONFIRM.
 selection={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'DEV_sources':['TIME_DOMAIN_DENOISING/parent_metrics.csv','SPECTRAL_VALIDATION/parent_metrics.csv'],'F1':{'contrast':'fixed_filter minus noisy','tau':.01,'primary':'tail63_mse','mechanism_hypothesis':'circular FFT filter boundary contamination'},'F2':{'contrast':'DSM0_D minus BASE20_D','tau':[.01,.05,.1],'primary':['mse','complex_mse_main'],'mechanism_hypothesis':'different frozen score approximation; not assigned to one architecture cause'},'F3':{'contrast':'BASE20_D minus noisy','tau':.01,'primary':'last_mse','interpretation':'local diagnostic only unless independent global/spectral harm'},'confirm_rule':'paired parent bootstrap 95% CI excludes zero in harmful direction; report absolute and fractions; no threshold revisions'}
 savej('FAILURE_SELECTION_LOCKED.json',selection)
 z=loadsplit('CONFIRM');x=z['x'];rows=[];spec=[];w=np.hanning(2048);freq=np.fft.rfftfreq(2048,1/512);ix=(freq>=10)&(freq<=220);xf=np.fft.rfft(x.astype(float)*w,axis=-1)/w.sum();nets={name:model(name) for name in ('BASE20','DSM0')}
 for tau in (.01,.05,.1):
  y=observations(z,tau);flat=y.reshape(-1,2048);pred={'noisy':y,'fixed_filter':smoother(flat).reshape(y.shape)}
  for name,net in nets.items():
   pred[name+'_D']=(flat+np.float32(tau)*q(net,flat,tau)).reshape(y.shape).astype(np.float32);charge(tweedie_forward_equivalents=len(flat))
  for name,out in pred.items():
   m=response_metrics(out,x,y);pf=np.fft.rfft(out.astype(float)*w,axis=-1)/w.sum();cmse=np.mean(np.abs(pf[:,:,ix]-xf[:,None,ix])**2,axis=(1,2))
   for i in range(len(x)):
    row={'split':'CONFIRM','tau':tau,'parent_id':str(z['sample_id'][i]),'branch':str(z['branch'][i]),'method':name,'complex_mse_main':float(cmse[i])}
    row.update({k:float(v[i]) for k,v in m.items()});rows.append(row)
 csvout('TIME_DOMAIN_DENOISING/confirm_parent_metrics.csv',rows)
 dev=tab('TIME_DOMAIN_DENOISING/parent_metrics.csv');devspec=tab('SPECTRAL_VALIDATION/parent_metrics.csv');checks=[]
 for split,dat,specdat in [('DEV',dev,devspec),('CONFIRM',rows,None)]:
  for fid,tau,a,b,metric in [('F1',.01,'fixed_filter','noisy','tail63_mse'),('F2',.01,'DSM0_D','BASE20_D','mse'),('F2',.05,'DSM0_D','BASE20_D','mse'),('F2',.1,'DSM0_D','BASE20_D','mse'),('F3',.01,'BASE20_D','noisy','last_mse')]:
   aa={r['parent_id']:r for r in dat if float(r['tau'])==tau and r['method']==a};bb={r['parent_id']:r for r in dat if float(r['tau'])==tau and r['method']==b};ids=sorted(set(aa)&set(bb));diff=np.array([float(aa[i][metric])-float(bb[i][metric]) for i in ids]);branch=np.array([aa[i]['branch'] for i in ids]);ci=boot_ci(diff,branch,seed=int(tau*1e4)+len(a)+len(metric))
   checks.append({'split':split,'failure_id':fid,'tau':tau,'metric':metric,'candidate':a,'reference':b,'candidate_mean':float(np.mean([float(aa[i][metric]) for i in ids])),'reference_mean':float(np.mean([float(bb[i][metric]) for i in ids])),'paired_difference':float(diff.mean()),'CI95':ci,'fraction_parents_harmed':float(np.mean(diff>0)),'n_parent':len(ids),'harm_confirmed':bool(ci[0]>0)})
   if fid=='F2':
    if specdat is not None:
     sc={r['parent_id']:r for r in specdat if float(r['tau'])==tau and r['method']==a and r['band']=='main'};sr={r['parent_id']:r for r in specdat if float(r['tau'])==tau and r['method']==b and r['band']=='main'}
     c=np.array([float(sc[i]['complex_mse'])-float(sr[i]['complex_mse']) for i in ids])
    else:c=np.array([float(aa[i]['complex_mse_main'])-float(bb[i]['complex_mse_main']) for i in ids])
    checks.append({'split':split,'failure_id':fid,'tau':tau,'metric':'complex_mse_main','candidate':a,'reference':b,'paired_difference':float(c.mean()),'CI95':boot_ci(c,branch,seed=int(tau*1e4)+51),'fraction_parents_harmed':float(np.mean(c>0)),'n_parent':len(ids),'harm_confirmed':bool(boot_ci(c,branch,seed=int(tau*1e4)+51)[0]>0)})
 savej('FAILURE_CHECKS.json',checks)
 inv=[]
 for fid,title,model_name in [('F1','Fixed FFT filter tail-boundary error at tau=.01','traditional fixed_filter'),('F2','DSM_MATCHED seed0 EMA has larger residual than BASE20 EMA','DSM0_D'),('F3','Last-point residual in BASE20 one-step D','BASE20_D'),('F4','No synchronized force-response observations','data contract')]:
  ch=[r for r in checks if r['failure_id']==fid];conf=[r for r in ch if r['split']=='CONFIRM'];valid=bool(conf) and all(r['harm_confirmed'] for r in conf if r['metric'] in ('tail63_mse','mse'))
  state='BLOCKED_BY_MISSING_DATA' if fid=='F4' else ('CONFIRMED_DOWNSTREAM_FAILURE' if valid and fid!='F3' else ('CONFIRMED_LOCAL_DIAGNOSTIC_ONLY' if fid=='F3' else 'MECHANISM_CANDIDATE'))
  inv.append({'failure_id':fid,'title':title,'source_model':model_name,'conditions':'synthetic white Gaussian tau=.01,.05,.1; fixed global scale','observation_model':'y=x+tau epsilon','primary_evidence':'FAILURE_CHECKS.json','measured_effect':json.dumps(conf,ensure_ascii=False),'confidence_interval':'parent-stratified paired 2000 bootstrap; see FAILURE_CHECKS','reproducible_across_parents':str(valid),'reproducible_across_seeds':'two epsilon pairs/parent; only one parent generator purpose per split','impact_time_domain':'see paired MSE/tail63/last','impact_spectrum':'see complex_mse_main, not FRF','impact_frf':'FRF_NOT_MEASURED','score_or_sampler_evidence':'not uniquely identified; posterior separate','hypothesis':selection.get(fid,{}).get('mechanism_hypothesis','unresolved'),'alternatives':'different prior checkpoint, intrinsic posterior-mean shrinkage, boundary circularity, finite data','status':state,'priority':'1' if fid=='F2' and valid else ('2' if fid=='F1' and valid else 'local or blocked'),'supporting_files':'TIME_DOMAIN_DENOISING; SPECTRAL_VALIDATION; FAILURE_CHECKS.json','limitations':'single generator family, synthetic noise, no measured force'})
 csvout('FAILURE_INVENTORY.csv',inv)
 lines=['# Failure inventory','', 'DEV selection was frozen in `FAILURE_SELECTION_LOCKED.json` before CONFIRM opened. Harm refers to the explicitly named comparator; DSM0 may be worse than BASE20 while both improve on noisy data.','', '|ID|State|Key contrast|', '|---|---|---|']
 for r in inv:lines.append(f"|{r['failure_id']}|{r['status']}|{r['title']}|")
 (D/'FAILURE_INVENTORY.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 status('failures','DONE',['FAILURE_SELECTION_LOCKED.json','FAILURE_CHECKS.json','FAILURE_INVENTORY.csv','FAILURE_INVENTORY.md','TIME_DOMAIN_DENOISING/confirm_parent_metrics.csv']);return inv
def wavelet():
 from wavelet_bridge import band_slices
 W=wave(np.eye(2048,dtype=np.float64));v=rng(501).standard_normal((8,2048));c=wave(v);parse=float(np.max(np.abs(np.sum(v*v,axis=1)-np.sum(c*c,axis=1))/np.sum(v*v,axis=1)));recon=float(np.max(np.abs(c@W.T-v)));inner=float(np.max(np.abs((c@c.T)-(v@v.T))))
 white=wave(rng(502).standard_normal((512,2048)));variance={b:float(np.var(white[:,ii])) for b,ii in band_slices().items()};ok=bool(parse<1e-12 and recon<1e-10 and inner<1e-9 and all(abs(z-1)<.08 for z in variance.values()))
 tests={'operator':'periodic db4 five-level 2048 orthogonal analysis','band_widths':{b:len(ii) for b,ii in band_slices().items()},'parseval_max_relative':parse,'reconstruction_max_absolute':recon,'inner_product_max_absolute':inner,'transformed_white_variance_by_band':variance,'white_theoretical_covariance':'I by orthogonality; finite Monte Carlo variance not exact I','pass':ok,'boundary':'first/last 64 sample support flags computed from W matrix; coarse atoms may span both'}
 savej('DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json',tests)
 if not ok:status('wavelet','BLOCKED',['DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json']);return tests
 z=loadsplit('DEV');x=z['x'];rows=[];summ=[];touch_head=np.any(np.abs(W[:64])>1e-13,axis=0);touch_tail=np.any(np.abs(W[-64:])>1e-13,axis=0)
 for fid,tau,aa,bb in [('F1',.01,'fixed_filter','noisy'),('F2',.01,'DSM0_D','BASE20_D'),('F2',.05,'DSM0_D','BASE20_D'),('F2',.1,'DSM0_D','BASE20_D')]:
  with np.load(D/f'TIME_DOMAIN_DENOISING/DEV_tau{tau:.3f}.npz') as data:
   e1=data[aa].astype(float)-x[:,None].astype(float);e0=data[bb].astype(float)-x[:,None].astype(float);c1=wave(e1);c0=wave(e0)
   assert np.allclose(np.sum(e1*e1,axis=-1),np.sum(c1*c1,axis=-1),rtol=1e-10,atol=1e-8)
   for band,ii in band_slices().items():
    for name,coeff,err in [(aa,c1,e1),(bb,c0,e0)]:
     e=np.mean(coeff[:,:,ii]**2,axis=(1,2));bias=np.mean(np.mean(coeff[:,:,ii],axis=1)**2,axis=1);var=e-bias;boundary=np.mean(coeff[:,:,ii][:,:,touch_head[ii]|touch_tail[ii]]**2,axis=(1,2)) if np.any(touch_head[ii]|touch_tail[ii]) else np.zeros(len(x))
     for i in range(len(x)):rows.append({'failure_id':fid,'tau':tau,'method':name,'band':band,'parent_id':str(z['sample_id'][i]),'branch':str(z['branch'][i]),'band_mse_per_coefficient':float(e[i]),'bias2':float(bias[i]),'variance':float(var[i]),'boundary_touching_coefficient_mse':float(boundary[i]),'boundary_touching_count':int(np.sum(touch_head[ii]|touch_tail[ii])),'band_coefficient_count':len(ii)})
     summ.append({'failure_id':fid,'tau':tau,'method':name,'band':band,'mean_band_mse':float(e.mean()),'mean_bias2':float(bias.mean()),'mean_variance':float(var.mean()),'mean_boundary_touching_mse':float(boundary.mean())})
 csvout('WAVELET_FAILURE_LOCALIZATION.csv',rows);savej('DIAGNOSTICS/WAVELET/summary.json',summ)
 # Leave-one-parent-out influence on the original, additive time-domain comparison.
 metrics=tab('TIME_DOMAIN_DENOISING/parent_metrics.csv');loo=[]
 for fid,tau,aa,bb,metric in [('F1',.01,'fixed_filter','noisy','tail63_mse'),('F2',.01,'DSM0_D','BASE20_D','mse'),('F2',.05,'DSM0_D','BASE20_D','mse'),('F2',.1,'DSM0_D','BASE20_D','mse')]:
  a={r['parent_id']:float(r[metric]) for r in metrics if float(r['tau'])==tau and r['method']==aa};b={r['parent_id']:float(r[metric]) for r in metrics if float(r['tau'])==tau and r['method']==bb};ids=sorted(a);delta=np.array([a[i]-b[i] for i in ids]);full=delta.mean();lo=np.array([(delta.sum()-z)/(len(delta)-1) for z in delta]);j=int(np.argmax(np.abs(lo-full)));loo.append({'failure_id':fid,'tau':tau,'full_paired_mean':float(full),'largest_influence_parent':ids[j],'change_if_removed':float(lo[j]-full),'max_abs_change_fraction_of_full':float(abs((lo[j]-full)/full)) if full else None})
 savej('DIAGNOSTICS/WAVELET/leave_one_out.json',loo)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 for fid,tau,aa,bb in [('F1',.01,'fixed_filter','noisy'),('F2',.05,'DSM0_D','BASE20_D')]:
  a=[r for r in summ if r['failure_id']==fid and r['tau']==tau and r['method']==aa];b=[r for r in summ if r['failure_id']==fid and r['tau']==tau and r['method']==bb];fig,ax=plt.subplots(figsize=(8,4));xx=np.arange(6);ax.plot(xx,[r['mean_band_mse'] for r in a],'o-',label=aa);ax.plot(xx,[r['mean_band_mse'] for r in b],'o-',label=bb);ax.set_xticks(xx,[r['band'] for r in a]);ax.set_yscale('log');ax.set_ylabel('mean residual squared per wavelet coefficient');ax.set_title(f'{fid}, tau={tau}: offline periodic db4');ax.legend();fig.tight_layout();fig.savefig(D/f'DIAGNOSTICS/WAVELET/{fid}_tau{tau:.3f}.png',dpi=150);plt.close(fig)
 status('wavelet','DONE',['DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json','DIAGNOSTICS/WAVELET/summary.json','DIAGNOSTICS/WAVELET/leave_one_out.json','WAVELET_FAILURE_LOCALIZATION.csv','DIAGNOSTICS/WAVELET/F1_tau0.010.png','DIAGNOSTICS/WAVELET/F2_tau0.050.png']);return tests
def discrimination():
 prot={'locked_before_new_forward':True,'test1':{'H0':'BASE20 D response risk insensitive to sigma conditioning on same y','H1':'mismatched sigma produces worse risk','only_variable':'network sigma and Tweedie coefficient, fixed y and weights','data':'DEV tau=.05 all parents and four paired noise realizations','criterion':'paired parent MSE and complex spectrum error, CI and harm fraction; negative control not a proposed fix','forward_equiv_max':512},'test2':{'H0':'periodic FFT wrap has no tail effect','H1':'same fixed filter kernel with zero extension changes tail while interior remains close','only_variable':'boundary extension, fixed impulse kernel and y','data':'DEV tau=.01 paired','criterion':'tail63 and total MSE plus circular-vs-linear RMS by region; no selection as deployed filter','forward_equiv_max':0},'confirmation':'no CONFIRM reuse; these are DEV mechanism probes only'}
 savej('DISCRIMINATION_TESTS/protocol.json',prot)
 z=loadsplit('DEV');x=z['x'];y=observations(z,.05);flat=y.reshape(-1,2048);net=model('BASE20');rows=[];pred={}
 for sig in (.01,.05,.1):
  pred[sig]=(flat+np.float32(sig)*q(net,flat,sig)).reshape(y.shape).astype(np.float32);charge(tweedie_forward_equivalents=len(flat))
  m=response_metrics(pred[sig],x,y)
  for i in range(len(x)):rows.append({'test':'sigma_condition_negative_control','parent_id':str(z['sample_id'][i]),'branch':str(z['branch'][i]),'tau_observation':.05,'sigma_condition':sig,'mse':float(m['mse'][i])})
 csvout('DISCRIMINATION_TESTS/sigma_condition_parent_metrics.csv',rows)
 report=[]
 for sig in (.01,.1):
  v=np.mean((pred[sig].astype(float)-x[:,None])**2,axis=(1,2))-np.mean((pred[.05].astype(float)-x[:,None])**2,axis=(1,2));report.append({'test':'sigma_condition','candidate_sigma':sig,'matched_sigma':.05,'paired_mse_difference':float(v.mean()),'CI95':boot_ci(v,z['branch'],seed=601+int(sig*1000)),'fraction_harmed':float(np.mean(v>0))})
 with np.load(D/'TIME_DOMAIN_DENOISING/DEV_tau0.010.npz') as cached:circular=cached['fixed_filter'].astype(float)
 yy=observations(z,.01).astype(float);ff=np.fft.rfftfreq(2048,1/512);ww=np.ones_like(ff);ix=(ff>230)&(ff<240);ww[ix]=.5*(1+np.cos(np.pi*(ff[ix]-230)/10));ww[ff>=240]=0;h=np.roll(np.fft.fftshift(np.fft.irfft(ww,n=2048)),-1)
 linear=signal.fftconvolve(yy,h[None,None,:],mode='same',axes=-1);difference=circular-linear
 mlin=response_metrics(linear,x,yy);mcirc=response_metrics(circular,x,yy)
 for metric in ('tail63_mse','middle_mse','mse'):
  v=mcirc[metric]-mlin[metric];report.append({'test':'boundary_extension','metric':metric,'circular_mean':float(mcirc[metric].mean()),'zero_extension_mean':float(mlin[metric].mean()),'paired_circular_minus_zero':float(v.mean()),'CI95':boot_ci(v,z['branch'],seed=701+len(metric)),'fraction_circular_harmed':float(np.mean(v>0))})
 report.append({'test':'boundary_extension','circular_minus_zero_rms_middle':float(np.sqrt(np.mean(difference[:,:,1:-64]**2))),'circular_minus_zero_rms_tail63':float(np.sqrt(np.mean(difference[:,:,-64:-1]**2))),'kernel':'same fixed 230-240Hz cosine-taper frequency response; linear zero-extension vs original circular wrap; no new tuned cutoff'})
 savej('DISCRIMINATION_TESTS/results.json',report)
 status('discrimination','DONE',['DISCRIMINATION_TESTS/protocol.json','DISCRIMINATION_TESTS/sigma_condition_parent_metrics.csv','DISCRIMINATION_TESTS/results.json']);return report
def mapping():
 ck=torch.load(E.ckpath('DSM_MATCHED',0,8000),map_location='cpu',weights_only=False);idfile={'BASE20_checkpoint_sha256':sha(S.C.CK),'BASE20_EMA_parameter_sha256':S.C.EMA_SHA,'DSM0_checkpoint_sha256':sha(E.ckpath('DSM_MATCHED',0,8000)),'DSM1_checkpoint_sha256':sha(E.ckpath('DSM_MATCHED',1,8000)),'DSM0_EMA_parameter_sha256':E.M.B.B.L.R.parameter_hash(ck['ema']),'normalization_scale':float(E.M.SCALE),'sigma_data':1.0,'source_files_unchanged_since_audit':hashes()==read('SOURCE_IDENTITIES.json')['files'],'script_sha256':sha(__file__)}
 assert idfile['source_files_unchanged_since_audit'];savej('BASELINE_CONTRACTS/model_state_identities.json',idfile)
 contract='''# Frozen source, observation, and inference contracts

- Source: `diagnostics/cross_scale_martingale_pilot_v1/FROZEN_GENERATOR_ASSETS/pilot.py:46-60` samples local/global modal parameters and sums damped sinusoidal ideal impulse responses using randomly oriented modal coordinates. `diagnostics/cross_scale_martingale_pilot_v1/seal.py:6-12` applies `JREF*h/SCALE` once, with 1/2 local and 1/2 global parents. 2048 samples at 512 Hz mean four seconds; first sample is zero. Fixed SCALE is recorded in model identities. These files do not generate or retain a synchronized force waveform. The response's acceleration/velocity/displacement calibration is not specified, so only normalized response units are claimed.
- Source model identities are separately hashed in `model_state_identities.json`: BASE20 at 20k EMA; DSM_MATCHED seed0 at 8k EMA. They have different training histories. No raw/EMA mixture was used.
- New observation contract: `y=x+tau*epsilon`, tau=.01/.05/.1 in the same normalized coordinate, independent standard Gaussian and paired antithetic signs. This models synthetic white output noise, not established instrument noise. `DATA_MANIFESTS/identities.json` records new DEV/CONFIRM seeds and SHA. Only new-set duplicate clean rows were exhaustively tested; historical row overlap is not claimed.
- Score contract: `train_score.py:456-477` gives `raw(u,sigma)=backbone(u/sqrt(sigma²+sd²),sigma)` and stable `q=-sigma*u/a+sd*F/sqrt(a)`, `D=u+sigma*q`, with `a=sigma²+sd²`. `train_score.py:480-486` stable DSM label is `sigma*x/(sd*sqrt(a))-sd*epsilon/sqrt(a)` for any positive sd. `experiments/dsm_vs_flow_matching_mechanical_v1/run_experiment.py:56-70` uses the sd=1 specialization and a 1/a weighted raw-F residual. Neither network receives modal truth; trained sigma is log-uniform [.003,1] in the sealed DSM protocol. This audit used actual network forward and model sigma_data, not isolated formula values.
- Conditional path: `diagnostics/corrected_sigma_single_impact_posterior_v1/posterior_common.py:57-77` is the positive-noise-layer stable q and grid. Our paired Euler implementation uses descending v=sigma², `u_next=u+delta_v*q(u,sigma)/sigma+sqrt(delta_v)*xi`, same y initially for each path, independent Brownian increments, and paired half/full grids. Endpoint rho=.003; no terminal D. Exact Gaussian toy to v=0 verifies the posterior algorithm with exact score. Mechanical path is a frozen-network conditional positive-layer approximation, not a proven clean posterior sampler.
- Conventional baseline is fixed zero-phase FFT taper 230–240 Hz on a 512-Hz grid. It has circular-periodic extension and no in-band 10–220Hz attenuation by design; end wrapping is a known boundary assumption, not measured sensor physics. Its cutoff was fixed before seeing DEV data.
- Response full/time-region MSE and Hann complex spectrum are evaluated on the same clean/noisy/denoised arrays. No synchronized force means `FRF_UNAVAILABLE_NO_MATCHED_INPUT`; response spectra are never renamed as FRFs. No modal identification is performed.
'''
 (D/'BASELINE_CONTRACTS/CONTRACTS.md').write_text(contract,encoding='utf8')
 rows=[
 {'failure_id':'F1','original_time_domain_observation':'At tau=.01 fixed circular FFT filter raises tail63 error relative to noisy; minority high-effect parents drive mean','wavelet_signature':'D1 increase and boundary-touching coefficients; see WAVELET_FAILURE_LOCALIZATION.csv','image_problem_name':'DFT periodic-wrap boundary artifact','why_mathematically_corresponding':'1D rFFT filtering and 2D FFT image restoration both impose periodic convolution across opposite borders','alternative_explanations':'finite filter ripple, signal energy near record ends','image_method_and_primary_reference':'Aghdasi and Ward, Reduction of boundary artifacts in image restoration, IEEE TIP 1996, https://pubmed.ncbi.nlm.nih.gov/18285149/','method_assumptions':'linear shift-invariant filter; boundary extension specified','required_translation_to_1d_time_domain':'for the same fixed impulse kernel h, compare circular y*h versus linear zero-extended y*h; no wavelet in estimator','expected_effect_on_response_denoising':'reduce filter tail wrap on affected parents; not a neural Score fix','predicted_effect_on_spectrum_or_FRF':'complex response spectrum may change; FRF unknown without force','minimal_discriminating_test':'already run same-kernel boundary-only DEV contrast; independent CONFIRM of revised filter would be future work','potential_harms_and_falsification':'zero extension can distort early peak; no gain if matched-force FRF or independent response risk worsens','implementation_cost':'low comparator-only','confidence_level':'EXACT_MATH_ANALOGY for circular convolution, not an image-diffusion training migration'},
 {'failure_id':'F2','original_time_domain_observation':'DSM0 one-step D has larger MSE and complex spectrum error than BASE20 across three synthetic tau, though both improve on noisy','wavelet_signature':'error difference spans A5 through D1; not a localized wavelet or single frequency failure','image_problem_name':'imperfect score / noise-conditioning mismatch in diffusion restoration','why_mathematically_corresponding':'same Tweedie map D=y+tau²*s_tau used for Gaussian-corruption denoising; risk depends on score approximation and sigma input','alternative_explanations':'checkpoints have distinct optimizer budgets, data streams, and objectives; posterior-mean shrinkage; network error; no isolated cause','image_method_and_primary_reference':'Song et al., Score-Based Generative Modeling through SDEs, ICLR 2021, https://arxiv.org/abs/2011.13456 ; Chung et al., Diffusion Posterior Sampling, ICLR 2023, https://arxiv.org/abs/2209.14687','method_assumptions':'matched white Gaussian corruption; valid score family; clean posterior for exact terminal only','required_translation_to_1d_time_domain':'retain original u,sigma and stable q/DSM; any later single-factor test must hold initialization, data, budget and evaluation fixed','expected_effect_on_response_denoising':'unknown until controlled comparison; no migration justified from these cross-checkpoint observations','predicted_effect_on_spectrum_or_FRF':'response spectrum effect measurable; FRF unknown','minimal_discriminating_test':'matched versus mismatched sigma negative control ran on same y; does not explain cross-checkpoint difference','potential_harms_and_falsification':'new objective or frequency weighting could alter distribution or remove weak modes; avoid untested transplant','implementation_cost':'moderate or high if retraining','confidence_level':'TESTABLE_MECHANISM_ANALOGY only'},
 {'failure_id':'F3','original_time_domain_observation':'BASE20 last point sometimes worsens, but paired mean last-point error on DEV was lower than noisy and CONFIRM interval crossed zero','wavelet_signature':'not selected for high-value localization','image_problem_name':'image border artifacts','why_mathematically_corresponding':'a final sample is a boundary coordinate, but local residual alone cannot establish same cause','alternative_explanations':'noise realization, intrinsic clean endpoint, local padding or feature dependence','image_method_and_primary_reference':'no method selected; no source attribution warranted','method_assumptions':'requires demonstrated downstream harm first','required_translation_to_1d_time_domain':'none now','expected_effect_on_response_denoising':'unknown','predicted_effect_on_spectrum_or_FRF':'one coordinate contributes 1/2048 to mean-square response and may still affect spectrum; empirical harm not established','minimal_discriminating_test':'paired parent response and spectrum difference before any boundary intervention','potential_harms_and_falsification':'hard zeroing/trim changes signal and is prohibited','implementation_cost':'none now','confidence_level':'VISUAL_OR_TERMINOLOGICAL_SIMILARITY_ONLY'}]
 csvout('IMAGE_METHOD_EVIDENCE_MATRIX.csv',rows)
 (D/'WAVELET_IMAGE_MAPPING.md').write_text('# 小波桥梁与图像方法映射\n\n'+ '\n\n'.join(f"## {r['failure_id']}: {r['image_problem_name']}\n\n本地证据：{r['original_time_domain_observation']}。小波：{r['wavelet_signature']}。\n\n数学连接：{r['why_mathematically_corresponding']}。参考：{r['image_method_and_primary_reference']}。\n\n分类：**{r['confidence_level']}**。替代解释：{r['alternative_explanations']}。1D 转换/测试：{r['required_translation_to_1d_time_domain']}；{r['minimal_discriminating_test']}。风险：{r['potential_harms_and_falsification']}。" for r in rows)+'\n\n小波始终仅离线分析；它没有进入训练、网络或采样器。Steffensen 等的 FRF 不确定性论文只说明同步输入输出测量的重要性，不是神经去噪训练方法： https://www.sciencedirect.com/science/article/pii/S0022460X25002421 。\n',encoding='utf8')
 status('mapping','DONE',['BASELINE_CONTRACTS/model_state_identities.json','BASELINE_CONTRACTS/CONTRACTS.md','IMAGE_METHOD_EVIDENCE_MATRIX.csv','WAVELET_IMAGE_MAPPING.md']);return rows
def conversion_check():
 z=loadsplit('DEV');u=observations(z,.05)[:2,0];net=model('BASE20');before=S.C.M.B.B.L.R.parameter_hash(net.state_dict())
 with torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
  x=torch.as_tensor(u[:,None],device='cuda');s=torch.full((2,),.05,device='cuda');f=net.raw(x,s);d,score=net.from_raw(x,s,f);a=s[:,None,None].square()+net.sigma_data**2;q=-s[:,None,None]*x/a+net.sigma_data*f/a.sqrt();du=x+s[:,None,None]*q
  err_d=float((d-du).abs().max());err_s=float((score-q/s[:,None,None]).abs().max());err_q=float((q-s[:,None,None]*score).abs().max())
 after=S.C.M.B.B.L.R.parameter_hash(net.state_dict());assert before==after and err_d<2e-6 and err_q<2e-6 and err_s<2e-5
 out={'model':'BASE20 EMA','sigma':.05,'n':2,'sigma_data':net.sigma_data,'D_from_raw_vs_u_plus_sigma_q_max_abs':err_d,'stable_score_vs_q_over_sigma_max_abs':err_s,'q_vs_sigma_score_max_abs':err_q,'state_hash_before':before,'state_hash_after':after,'pass':True}
 savej('BASELINE_CONTRACTS/NUMERIC_CONVERSION_CHECK.json',out);charge(tweedie_forward_equivalents=2);return out
def report():
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 conversion=conversion_check()
 time_summary=read('TIME_DOMAIN_DENOISING/summary.json');spec=read('SPECTRAL_VALIDATION/summary.json');checks=read('FAILURE_CHECKS.json');disc=read('DISCRIMINATION_TESTS/results.json');toy=read('TOY_POSTERIOR_TESTS/results.json');wavecheck=read('DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json');ids=read('BASELINE_CONTRACTS/model_state_identities.json');post=tab('POSTERIOR_SAMPLING_VALIDATION/metrics.csv');led=read('COMPUTE_LEDGER.json');p=read('PROTOCOL_LOCKED.json');times=[json.loads(l) for l in (D/'TIMING_LOG.jsonl').read_text().splitlines()]
 assert hashes()==read('SOURCE_IDENTITIES.json')['files'] and ids['source_files_unchanged_since_audit'] and led['optimizer_updates']==0
 def gitrun(*args):
  v=subprocess.run(['git','-C',str(ROOT),*args],capture_output=True,text=True,encoding='utf8',errors='replace');return {'returncode':v.returncode,'stdout':v.stdout.strip(),'stderr':v.stderr.strip()[:500]}
 gitstate={'root':gitrun('rev-parse','--show-toplevel'),'HEAD':gitrun('rev-parse','--verify','HEAD'),'status_tracked_only':gitrun('status','--short','--branch','--untracked-files=no'),'note':'No HEAD commit exists in this repository; source file and checkpoint SHA-256 are the reproducible identity.'}
 savej('BASELINE_CONTRACTS/GIT_STATE.json',gitstate)
 locked=datetime.datetime.fromisoformat(p['locked_utc'].replace('Z','+00:00'));elapsed=(datetime.datetime.now(datetime.timezone.utc)-locked).total_seconds()
 # Correct an automatic label from the first inventory pass without reopening CONFIRM.
 inventory=tab('FAILURE_INVENTORY.csv')
 for r in inventory:
  if r['failure_id']=='F3':r['status']='NO_EVIDENCE_OF_HARM';r['reproducible_across_parents']='False; CONFIRM last-point CI includes zero'
  if r['failure_id']=='F1':r['reproducible_across_parents']='Mean effect replicated; 36.7% of CONFIRM parents individually harmed'
 csvout('FAILURE_INVENTORY.csv',inventory)
 (D/'FAILURE_INVENTORY.md').write_text('# Failure inventory\n\nDEV selection was frozen before CONFIRM was opened. F1 is a traditional fixed-filter artifact affecting a minority of parents; F2 is a relative difference between checkpoints with distinct training histories.\n\n|ID|State|Meaning|\n|---|---|---|\n'+ '\n'.join(f"|{r['failure_id']}|{r['status']}|{r['title']}|" for r in inventory)+'\n\nF3 was corrected from the first automatic `CONFIRMED_LOCAL_DIAGNOSTIC_ONLY` label: CONFIRM did not establish harm, so `NO_EVIDENCE_OF_HARM` is the supported status. Original check values and timing log are retained.\n',encoding='utf8')
 rs=read('RUN_STATUS.json');rs['failures']['assets']['FAILURE_INVENTORY.csv']=sha(D/'FAILURE_INVENTORY.csv');rs['failures']['assets']['FAILURE_INVENTORY.md']=sha(D/'FAILURE_INVENTORY.md');savej('RUN_STATUS.json',rs)
 figdir=D/'FIGURES';figdir.mkdir(exist_ok=True)
 methods=['noisy','fixed_filter','BASE20_D','DSM0_D'];colors=['gray','darkorange','tab:blue','tab:green']
 fig,ax=plt.subplots(figsize=(7,4))
 for name,color in zip(methods,colors):ax.plot([.01,.05,.1],[next(r['mse'] for r in time_summary if r['method']==name and r['tau']==t) for t in (.01,.05,.1)],'o-',label=name,color=color)
 ax.set(xlabel='tau, normalized Gaussian noise SD',ylabel='response mean squared error',title='DEV time-domain denoising');ax.set_xscale('log');ax.set_yscale('log');ax.legend();fig.tight_layout();fig.savefig(figdir/'time_mse.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4))
 for name,color in zip(methods,colors):ax.plot([.01,.05,.1],[next(r['complex_mse'] for r in spec if r['method']==name and r['tau']==t and r['band']=='main') for t in (.01,.05,.1)],'o-',label=name,color=color)
 ax.set(xlabel='tau',ylabel='Hann complex response-spectrum MSE, 10–220Hz',title='DEV response spectrum, not FRF');ax.set_xscale('log');ax.set_yscale('log');ax.legend();fig.tight_layout();fig.savefig(figdir/'complex_spectrum_mse.png',dpi=160);plt.close(fig)
 z=loadsplit('DEV');y=observations(z,.05);f=np.load(D/'TIME_DOMAIN_DENOISING/DEV_tau0.050.npz');fig,ax=plt.subplots(figsize=(10,4));tt=np.arange(2048)/512
 for arr,name in [(z['x'][0],'clean'),(y[0,0],'noisy'),(f['BASE20_D'][0,0],'BASE20 D'),(f['DSM0_D'][0,0],'DSM0 D')]:ax.plot(tt,arr,label=name,linewidth=.9,alpha=.85)
 ax.set(xlabel='time, s',ylabel='normalized response',title='Predeclared DEV_000, tau=.05');ax.legend();fig.tight_layout();fig.savefig(figdir/'example_response.png',dpi=160);plt.close(fig);f.close()
 qpost=lambda k:float(np.mean([float(r[k]) for r in post]));matched=next(r for r in time_summary if r['tau']==.05 and r['method']=='BASE20_D')
 lines=['# 锤击响应去噪故障清查：实际结果','', '## 首页结论','',
  '- **合法性：**解析非等方差 Gaussian toy 通过；冻结 BASE20 对固定同一观测执行了实际随机条件反向路径，但止于 ρ=0.003。因此只确认正噪声层条件采样路径可运行，严格 clean 后验校准尚未验证。',
  '- **去噪：**在新的合成白噪声 DEV 中，BASE20 与 DSM0 一步 D 均大幅改善总体 MSE 和 10–220 Hz 复响应谱误差。DSM0 相对 BASE20 更差，此比较涉及不同训练历史，不能归因为单一机制。',
  '- **可重复故障：**F1 固定圆周 FFT 滤波器在 tau=.01 尾63点带来正向误差；CONFIRM 平均效应由约36.7%受损父结构驱动。F2 DSM0 对 BASE20 的相对风险差在 DEV/CONFIRM 三噪声层复现。末1点 F3 在 CONFIRM 未证实伤害，标为 `NO_EVIDENCE_OF_HARM`。',
  '- **FRF：**没有同步力时序；只测了响应复谱，`FRF_UNAVAILABLE_NO_MATCHED_INPUT`。本轮没有模态辨识。',
  '- **迁移决策：**滤波器圆周边界与图像 FFT 边界伪影是精确数学类比；这不说明网络需要改 padding。DSM0 劣于 BASE20 的成因未隔离，故没有足够证据迁移图像扩散训练法。',
  '', '## 来源、协议与实际计算','',
  f"- BASE20 SHA `{ids['BASE20_checkpoint_sha256']}`；DSM0 SHA `{ids['DSM0_checkpoint_sha256']}`；源文件前后SHA一致。全局 SCALE={ids['normalization_scale']:.15g}，sigma_data={ids['sigma_data']}. 真实 `raw→from_raw` 与稳定 q/D/Score 数值核验最大 D 差 {conversion['D_from_raw_vs_u_plus_sigma_q_max_abs']:.3g}，模型状态前后同哈希。代码、模型、观测与单位见 [CONTRACTS.md](BASELINE_CONTRACTS/CONTRACTS.md) 和 [数值核验](BASELINE_CONTRACTS/NUMERIC_CONVERSION_CHECK.json)。",
  '- 源为4秒、512 Hz、2048点纯机械理想冲量响应，local/global各半；未见传感器单位校准。新DEV64父、CONFIRM128父，二者各用两组独立epsilon及各自antithetic，共每tau每父4条观测；CONFIRM在DEV故障选择封存后只读取一次。tau=.01/.05/.1均为归一化合成白噪声，并非实测仪器噪声。',
  f"- 训练更新 {led['optimizer_updates']}；一步D前向样本等价 {led['tweedie_forward_equivalents']}；条件路径前向样本等价 {led['posterior_forward_equivalents']}，上限 {p['limits']['posterior_forward_equivalents']}。toy 4096固定y路径、64独立y校准，机械8观测×16路径×256/512耦合步。从封存到报告的实际墙钟约 {elapsed/60:.1f} 分钟；各阶段计算计时和一次索引错误/修复见 [TIMING_LOG.jsonl](TIMING_LOG.jsonl)。仓库没有HEAD提交，Git状态见 [GIT_STATE.json](BASELINE_CONTRACTS/GIT_STATE.json)；以SHA为源身份。",
  '', '## DEV 响应与复谱绝对误差','', '|tau|方法|响应MSE|尾63 MSE|末点MSE|10–220Hz复谱MSE|谱偏差²/总误差|','|---:|---|---:|---:|---:|---:|---:|']
 for t in (.01,.05,.1):
  for name in methods:
   a=next(r for r in time_summary if r['tau']==t and r['method']==name);b=next(r for r in spec if r['tau']==t and r['method']==name and r['band']=='main')
   lines.append(f"|{t:g}|{name}|{a['mse']:.7g}|{a['tail63_mse']:.7g}|{a['last_mse']:.7g}|{b['complex_mse']:.7g}|{b['complex_bias2']/b['complex_mse']:.3f}|")
 lines+=['','复谱偏差/方差是对同一父的4个反向配对噪声实现计算，非4个独立父；所有模型用同一个Hann窗和复rFFT。相位只在clean参考幅度本父同带上四分位以上的频点计算；原始逐父数值与掩码数见CSV。响应图：[时域MSE](FIGURES/time_mse.png)、[复谱MSE](FIGURES/complex_spectrum_mse.png)、[示例波形](FIGURES/example_response.png)。','', '## DEV→CONFIRM 配对故障','', '|故障|split|tau|指标|候选−参照|95%父结构区间|受损父比例|','|---|---|---:|---|---:|---|---:|']
 for r in checks:
  if r['failure_id'] in ('F1','F2'):
   lines.append(f"|{r['failure_id']}|{r['split']}|{r['tau']:g}|{r['metric']}|{r['paired_difference']:.7g}|[{r['CI95'][0]:.4g}, {r['CI95'][1]:.4g}]|{r['fraction_parents_harmed']:.1%}|")
 lines+=['','F1是传统固定滤波器问题，不是 BASE20 或 DSM0 网络故障；F2以更好的冻结模型为参照，两网络相对 noisy 均改善。F1 的 `reproducible_across_parents` 表示在独立DEV/CONFIRM父面板中均值效应复现，**不表示多数父均受损**。FRF状态见 [STATUS.md](FRF_VALIDATION/STATUS.md)。','', '## Toy、实际条件路径和数值界限','',
  f"- Gaussian toy: Tweedie最大绝对误差 {toy['tweedie_max_abs_error']:.3g}；固定y后验均值偏差 {toy['mean_max_standard_errors']:.2f} 个MC标准误，协方差Frobenius相对差 {toy['cov_relative_Frobenius']:.3%}；两坐标名义90%覆盖 {toy['nominal_90pct_coverage_by_coordinate']}。toy通过仅校验精确score下的数值采样器。",
  f"- 机械 tau=.05，8个DEV观测（**均为local分支**）：一步D对其生成clean的均方误差均值 {qpost('one_step_D_mse'):.7g}；正噪声层样本均值误差 {qpost('positive_layer_mean_mse'):.7g}；路径方差逐点均值 {qpost('path_variance_mean'):.7g}；clean落在经验5–95%区间的逐点比例 {qpost('pointwise_nominal90_clean_coverage_proxy'):.3f}。这只是截断层描述，不是严格后验覆盖，也不能推广到global分支。耦合粗细网格的后验均值RMS差 {qpost('fine_coarse_mean_rms'):.3g}，D与路径均值RMS差 {qpost('mean_minus_D_rms'):.3g}，其中包含ρ截断、MC误差与近似score。",
  '', '## 小波离线定位与不训练判别','',
  f"- 固定周期db4五层，Parseval最大相对差 {wavecheck['parseval_max_relative']:.3g}、重构最大绝对差 {wavecheck['reconstruction_max_absolute']:.3g}；白噪声系数方差与带宽见 [合同测试](DIAGNOSTICS/WAVELET/WAVELET_CONTRACT_TESTS.json)。F1增量集中D1和触及首尾64点的系数，F2在A5–D1多个带均可见。周期边界与粗尺度支持使小波带不能等同于精确机械频带或末63点。原始配对系数见 [CSV](WAVELET_FAILURE_LOCALIZATION.csv)，[F1图](DIAGNOSTICS/WAVELET/F1_tau0.010.png)、[F2图](DIAGNOSTICS/WAVELET/F2_tau0.050.png)。",
  '- 两项预锁定、未训练的判别：同y改变sigma条件为.01/.1相对正确.05均显著恶化，说明sigma入口确实影响结果，但不证明任何源模型的当前sigma用错；同一固定滤波核仅改变圆周/零延拓，尾段差明显、主体差接近0，支持F1边界机制。具体值见 [判别结果](DISCRIMINATION_TESTS/results.json)。',
  '', '## 限制','', '- DEV/CONFIRM属于同一模拟机械律；CONFIRM不是实测锤击。没有真实力输入、FRF、真实传感器噪声、严格clean后验、跨多模型训练种子的机制归因。固定滤波器的边界测试没有将线性延拓版本部署或重复确认。没有任何模型权重变化、wavelet修补、SDE新训练、模态识别或质量验收变更。']
 (D/'RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 priority='''# 研究优先级与下一步单因素

1. **F2 冻结模型相对误差差异（高下游影响，中等复现证据，机制低确定性）**：在全部三档tau上响应与主带复谱均有配对损害，CONFIRM多数父受损。BASE20/DSM0训练历史不同，因此不能把差异归因于某个网络结构、DSM标签或小波带，也不能立即迁移图像训练方法。先补同源、同预算的受控比较设计，或维持已表现更好的BASE20；不得事后挑CONFIRM调参。
2. **F1 固定滤波器圆周边界（尾段高局部效应、总体较小、精确机制）**：首尾卷积环绕数学机制明确，DEV尾63与独立CONFIRM均值受损，但仅约三分之一父结构受损；这是传统比较器而非弱先验故障。若未来继续用此基线，可单因素比较同核的非圆周边界处理，重新锁定独立确认数据。不可直接修改网络padding或对生成结果删末点。
3. **FRF输入缺口（评价阻塞）**：没有同步力记录，故FRF分数无法定义。对于最终机械应用，最小行动是提供同一击次、同步采样的力和响应记录及单位、时间对齐、重复击次/噪声；之后固定模型和评价合同，测复H1误差与偏差/方差。不能凭响应谱外推FRF收益。

敏感性：若按影响父比例排序，F2更强；若只看尾63绝对误差，F1可能前移，但它不作用于网络且整体风险小。若优先最终FRF可评性，数据缺口前移。末点F3不升级为修复目标。

本轮**唯一最小后续行动**：建立同步力-响应的独立评价接口与数据，保持冻结模型/观测合同，先测现有BASE20和传统基线的响应及复FRF。没有这些数据前不启动图像方法训练迁移。真实力不得由现有响应倒算后称为测量力。
'''
 (D/'RESEARCH_PRIORITY.md').write_text(priority,encoding='utf8')
 protocol='''# 后续单因素协议（本轮未执行）

**首选数据/评价单因素：**新增真实或标明合成且同一系统的同步力输入，冻结BASE20 EMA、原sigma条件、观测噪声、D和频谱窗口；比较原响应、D与固定传统基线在同一击次上的复H1，`S_yf/S_ff`只在预锁定充分激励频点定义。独立重复击次作为不确定性单位；主终点为复FRF误差，响应MSE及弱峰保真为保护项。验收界限须在看到新集前按物理容差确定；目前没有可辩护的数值非劣界限，不编造。

**F1 将来比较器边界单因素：**A固定圆周FFT滤波，B相同核的明示非圆周延拓；同一y、相同滤波核和噪声种子；事先锁定DEV/CONFIRM、尾63及整体响应/复谱终点，并检查早期冲量受损。源模型和优化器均不参与，因为这是传统基线的边界机制。

**F2 后续网络方案：**目前没有已隔离的唯一变更或合适的图像方法；BASE20/DSM0不是配对训练。若将来提出受控训练，A/B必须同一初始EMA、新优化器与状态、训练步数、数据流和原目标，仅改变一个假设明确的因素；同时预锁定总体与弱分量、复谱、非劣物理界限、FRF（仅有匹配力后）。本轮不授权此训练，也不写预期收益。

图像文献参考与迁移等级见 `WAVELET_IMAGE_MAPPING.md`。小波仅离线诊断，不是新输入、loss或采样域。
'''
 (D/'NEXT_SINGLE_FACTOR_PROTOCOLS.md').write_text(protocol,encoding='utf8')
 decision='''# DECISION

状态：`NO_MIGRATION_JUSTIFIED_YET` + `NEED_MORE_DIAGNOSTIC_EVIDENCE` + `FRF_REFERENCE_UNAVAILABLE`。

精确Gaussian toy通过且机械固定观测的随机反向路径实际运行到ρ=.003，故不是“完全没有条件采样器”；但**严格clean后验校准未验证**。冻结模型的一步D对新模拟白噪声观测在整体响应和主带复谱明显有效。F2跨不同训练历史的相对差异真实，机制未隔离；F1圆周滤波边界问题明确，但只属于传统比较器。二者均不支持立即改时间域Score网络或引入小波/图像扩散训练法。

唯一下一步：取得同一击次同步力-响应的独立评估材料，先测冻结方法的复FRF保真。不开展模态参数识别。报告中全部FRF、真实传感器噪声和严格clean后验结论保持未验证。
'''
 (D/'DECISION.md').write_text(decision,encoding='utf8')
 repro=f'''# Reproduce

Interpreter: `{sys.executable}`. Run from `{ROOT}`. GPU is used only for frozen network forward; optimizer updates remain zero.

```powershell
$py = '{sys.executable}'
'''+ '\n'.join(f"& $py 'experiments/hammer_denoising_failure_inventory_v1/run.py' --stage {s} --resume" for s in STAGES)+'''\n```

`--stage all --resume --dry-run` shows planned/cached states. DONE assets and frozen source SHA are checked before reuse. To preserve sealed CONFIRM and input identities, do not delete or regenerate panels. `TIMING_LOG.jsonl` retains the first failed spectrum index calculation and corrected rerun; it did not change sealed data or checkpoints.
'''
 (D/'REPRODUCE.md').write_text(repro,encoding='utf8')
 savej('COMPLETION_SUMMARY.json',{'source_unchanged':True,'training_updates':0,'wall_seconds_seal_to_report':elapsed,'compute_seconds_before_report':float(sum(r['seconds'] for r in times)),'failed_index_attempts':int(sum(r['state']=='FAILED' for r in times)),'final_script_sha256':sha(__file__),'model_checkpoint_hashes':{'BASE20':ids['BASE20_checkpoint_sha256'],'DSM0':ids['DSM0_checkpoint_sha256']},'data_hashes':read('DATA_MANIFESTS/identities.json')['splits'],'decision':['NO_MIGRATION_JUSTIFIED_YET','NEED_MORE_DIAGNOSTIC_EVIDENCE','FRF_REFERENCE_UNAVAILABLE']})
 status('report','DONE',['RESULTS_REPORT.md','DECISION.md','RESEARCH_PRIORITY.md','NEXT_SINGLE_FACTOR_PROTOCOLS.md','REPRODUCE.md','COMPLETION_SUMMARY.json','BASELINE_CONTRACTS/NUMERIC_CONVERSION_CHECK.json','BASELINE_CONTRACTS/GIT_STATE.json','FIGURES/time_mse.png','FIGURES/complex_spectrum_mse.png','FIGURES/example_response.png']);return 'DONE'
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=(*STAGES,'all'),default='all');p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 stages=STAGES if a.stage=='all' else (a.stage,)
 if a.dry_run:
  print(json.dumps({'planned':stages,'existing_status':read('RUN_STATUS.json') if (D/'RUN_STATUS.json').exists() else None},default=str));return
 for st in stages:
  if st!='audit' and not (D/'PROTOCOL_LOCKED.json').exists():raise RuntimeError('run audit first')
  if st!='audit':
   assert hashes()==read('SOURCE_IDENTITIES.json')['files'],'frozen source identity changed'
   prior=read('RUN_STATUS.json')[st]
   if prior['state']=='DONE':
    old=prior['assets'];assert all(sha(D/k)==v for k,v in old.items())
    if a.resume:print(st,'CACHED',flush=True);continue
    raise RuntimeError(f'{st} already DONE; use --resume to read cache')
   if prior['state']=='FAILED' and not a.resume:raise RuntimeError(f'{st} failed earlier; explicit --resume required')
  t=time.perf_counter()
  try:
   fn=globals().get(st)
   if fn is None:raise RuntimeError(f'stage {st} not yet implemented')
   result=fn();log('TIMING_LOG.jsonl',{'stage':st,'seconds':time.perf_counter()-t,'state':'DONE','result_summary':str(result)[:300]});print(st,'DONE',flush=True)
  except Exception as ex:
   log('TIMING_LOG.jsonl',{'stage':st,'seconds':time.perf_counter()-t,'state':'FAILED','error':repr(ex),'traceback':traceback.format_exc()})
   if (D/'RUN_STATUS.json').exists():status(st,'FAILED')
   raise
if __name__=='__main__':main()
