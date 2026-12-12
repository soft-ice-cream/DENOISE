"""Frozen BASE20 V3 OOD fidelity test. All output stays in this directory."""
from __future__ import annotations
import csv, hashlib, importlib.util, json, math, os, sys, time, uuid
from pathlib import Path
import numpy as np
from scipy.signal import hilbert

D=Path(__file__).resolve().parent; ROOT=D.parents[1]
OLD=ROOT/'experiments/hammer_ood_fidelity_qc_v2'
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
O=module('v2_ood',OLD/'run.py'); B=O.B; V=O.V
FAMILIES=('ID','freq_low','damping_low','mdof_light_calibrated','mdof_strong_calibrated','near_degenerate','weak_mode','duffing_hard')
TAUS=(.05,.1); ROOT_SEED=2026111203; N=2048
def sha(p):return B.sha(p)
def arrsha(x):return B.arrsha(np.asarray(x))
def rng(*p):return np.random.default_rng(np.random.SeedSequence([ROOT_SEED,*p]))
def write(name,obj):
 p=D/name;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(t,p)
def read(name):return json.loads((D/name).read_text(encoding='utf8'))
def table(name,rows):
 p=D/name;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 os.replace(t,p)
def archive(name,**a):
 p=D/name;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**a)
 os.replace(t,p)
def status(stage,state,detail=None):
 z=read('STATUS.json') if (D/'STATUS.json').exists() else {};z[stage]={'state':state,'detail':detail,'time':time.time()};write('STATUS.json',z)
def audit():
 assert sha(V.S.C.CK)=='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7'
 files=[V.S.C.CK,OLD/'run.py',OLD/'DATASETS/CONFIRM.npz',OLD/'PREDICTIONS/CONFIRM.npz',OLD/'POSTERIOR_SELECTION_LOCKED.json',OLD/'POSTERIOR_INDEX.json',OLD/'POSTERIOR_ASSET_SHA.json',ROOT/'diagnostics/cross_scale_martingale_pilot_v1/FROZEN_GENERATOR_ASSETS/pilot.py']
 write('SOURCE_IDENTITIES.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
 lock=json.loads((OLD/'POSTERIOR_SELECTION_LOCKED.json').read_text());idx=json.loads((OLD/'POSTERIOR_INDEX.json').read_text());hashes=json.loads((OLD/'POSTERIOR_ASSET_SHA.json').read_text());a=np.load(OLD/'DATASETS/CONFIRM.npz');pred=np.load(OLD/'PREDICTIONS/CONFIRM.npz');clean_all=a['x'];pred_all=pred['outputs'];rows=[];bad=[]
 for fam,indices in lock['selection'].items():
  for i in indices:
   for ti in (1,2):
    for rep in (0,1):
     key=f'{i}-{ti}-{rep}';state='MISSING';reason=''
     if key in idx:
      p=OLD/idx[key]
      try:
       assert sha(p)==hashes[key];v=np.load(p);assert v['z'].shape==(16,N) and v['terminal_D'].shape==(16,N);assert np.array_equal(v['clean'],clean_all[i]);assert np.array_equal(v['y'],pred_all[i,ti,rep,0]);assert np.array_equal(v['one_step_D'],pred_all[i,ti,rep,1]);state='VERIFIED'
      except Exception as e:state='INVALID';reason=repr(e);bad.append(key)
     rows.append({'key':key,'family':fam,'sample_id':str(a['sample_id'][i]),'tau':O.TAUS[ti],'noise_repeat':rep,'state':state,'reason':reason,'old_asset':idx.get(key),'retrospective':True})
 table('LEGACY_COMPLETION_MANIFEST.csv',rows)
 write('LEGACY_AUDIT.json',{'planned':len(rows),'verified':sum(r['state']=='VERIFIED' for r in rows),'missing':sum(r['state']=='MISSING' for r in rows),'invalid':bad,'old_status':json.loads((OLD/'POSTERIOR_PARTIAL_STATUS.json').read_text()),'old_results_explored':True})
 (D/'SOURCE_AUDIT.md').write_text('# 源与旧路径审计\n\nBASE20 EMA SHA 核对通过。旧路径资产按原锁定选择逐项核查哈希、clean、noisy、一步D、16条终点及形状；结果见 `LEGACY_AUDIT.json` 和清单。旧数据均是已探索材料，缺失项未自动补算。训练更新为零。原生成律、全局SCALE及 local/global 等权见冻结 `pilot.py`；V3复用原 `V.grid`、`V.integrate`、`V.D_np`，后者使用 q=-σu/a+σ_data F/√a 和 D=u+σq。反向路径的方差时间 v=σ² 递减，更新为 dv*sθ+sqrt(dv)ξ，终点 rho=.003。\n',encoding='utf8')
 status('audit','DONE',{'legacy':read('LEGACY_AUDIT.json')})
def weak_audit():
 rows=[]
 for split in ('DEV','CONFIRM'):
  p=OLD/f'GENERATOR_QC/weak_truth_{split}.npz';q=np.load(p);basis=q['basis'];sids=q['sample_id'];data=np.load(OLD/f'DATASETS/{split}.npz');lookup={str(k):i for i,k in enumerate(data['sample_id'])}
  for j,sid in enumerate(sids):
   A=basis[j].astype(np.float64);x=data['x'][lookup[str(sid)]].astype(np.float64);coef=np.linalg.lstsq(A,x,rcond=None)[0];sv=np.linalg.svd(A,compute_uv=False);cond=sv[0]/sv[-1];gram=np.linalg.solve(A.T@A,np.eye(3))
   for tau in TAUS:
    se=float(tau*np.sqrt(gram[-1,-1]));rows.append({'split':split,'sample_id':str(sid),'tau':tau,'clean_oracle_weak_error':float(coef[-1]-1),'condition':float(cond),'noise_oracle_weak_sd':se,'weak_identifiable':bool(cond<1e5 and se<.5),'weak_basis_rms':float(np.sqrt(np.mean(A[:,-1]**2))),'reconstruction_rms':float(np.sqrt(np.mean((A.sum(1)-x)**2)))})
 table('WEAK_PROJECTION_AUDIT.csv',rows)
 (D/'WEAK_PROJECTION_AUDIT.md').write_text('# 弱分量投影审计\n\n使用旧归档中按生成随机流重建并逐值验证的三列模板。clean oracle 与解析高斯 noise oracle 量级见 CSV。预锁定逐系数可辨识门槛为 cond<1e5 且弱系数噪声标准差<0.5；其余只评估整体子空间/谱/包络。此门槛不等同于模型成功。旧 CONFIRM 仅作历史审计，不替代新 V3 确认集。\n',encoding='utf8')
 status('weak_projection','DONE',{'rows':len(rows)})
def plan():
 hw=V.backend();n=V.net();x,_,_=V.S.clean(1,ROOT_SEED+3);t=time.perf_counter();V.D_np(n,np.repeat(x,16,axis=0),.05);import torch;torch.cuda.synchronize();bench=(time.perf_counter()-t)/16
 parent_count=12;path_count=len(FAMILIES)*parent_count*len(TAUS)*2*16*256
 assert path_count==1572864
 write('DATASET_PLAN_LOCKED.json',{'families':FAMILIES,'root_seed':ROOT_SEED,'DEV_parents_each':32,'CONFIRM_parents_each':64,'posterior_parents_each':parent_count,'posterior_selection':'first 12 per family by clean SHA before model output','tau':TAUS,'noise_repeat':2,'M':16,'K':256,'split_streams':{'DEV':1,'CONFIRM':2},'primary_families':['freq_low','damping_low','mdof_light_calibrated'],'ID_control':True,'harm_definition':'paired MSE(method)-MSE(one_step_D)>0 and positive clean spectral or tail risk change; cluster by root system','MC_independent_subset':'first SHA parent each family, first noise observation, both taus','coarse_fine_subset':'first SHA parent each family, first noise observation, both taus'})
 write('BUDGET_LOCK.json',{'hardware':hw,'D_seconds_per_sample_benchmark':bench,'ordinary_cap':30000,'path_cap':1900000,'main_path_planned':path_count,'MC_path_planned':8*2*16*256,'fine_path_planned':8*2*8*512,'wall_soft_hours':4,'priority':'new balanced CONFIRM before old 92'})
 write('COMPUTE_LEDGER.json',{'optimizer_updates':0,'ordinary_forward_equiv':16,'path_forward_equiv':0})
 status('plan','DONE',{'bench_seconds_per_sample':bench,'path_planned':path_count})
def charge(kind,n):
 z=read('COMPUTE_LEDGER.json');key='ordinary_forward_equiv' if kind=='ordinary' else 'path_forward_equiv';cap=read('BUDGET_LOCK.json')['ordinary_cap' if kind=='ordinary' else 'path_cap'];assert z[key]+n<=cap;(z.__setitem__(key,z[key]+n));write('COMPUTE_LEDGER.json',z)
def protocol():
 assert (D/'DATASET_PLAN_LOCKED.json').exists() and (D/'BUDGET_LOCK.json').exists()
 write('PROTOCOL_LOCKED.json',{'pre_outcome_family_set':FAMILIES,'primary_families':['freq_low','damping_low','mdof_light_calibrated'],'control':'ID','unit':'root_system_id; noise repetitions and paths nested','new_clean_seed_root':ROOT_SEED,'matched_observation':'y=x+tau*N(0,I)','tau':TAUS,'DEV_roots_per_family':32,'CONFIRM_roots_per_family':64,'path_roots_per_family':12,'path_observations_per_root_tau':2,'path_M':16,'path_grid':256,'primary_delta':'MSE(TERMINAL_D_MEAN,x)-MSE(ONE_STEP_D,x)','primary_cluster_bootstrap':2000,'multiple_comparison':'family/tau cell intervals descriptive; no universal OOD claim from isolated significance','risk':{'NOISY':'known noise baseline','ZERO':'near-zero response diagnostic','ONE_STEP_D':'frozen D_tau(y)','TRUNCATED_MEAN':'positive-noise-layer conditional mean estimate','TERMINAL_D_MEAN':'mean of endpoint D_rho; approximate clean conditional mean'},'spectrum':'complex rFFT 10..220 Hz of response only, no FRF','weak_identifiability':'cond<1e5 and Gaussian weak coefficient SE<0.5','posterior_path_seed_root':ROOT_SEED,'old_panel_role':'retrospective explored; not independent confirmation','no_confirm_selection_after_outcomes':True})
 status('protocol','DONE',{'sha':sha(D/'PROTOCOL_LOCKED.json')})
def generate():
 gains=json.loads((OLD/'GENERATOR_QC/calibration.json').read_text())['sensor_gains'];plan=read('DATASET_PLAN_LOCKED.json');manifest=[];seen=set()
 old={arrsha(x) for sp in ('DEV','CONFIRM') for x in np.load(OLD/f'DATASETS/{sp}.npz')['x']}
 for split,scode in [('DEV',1),('CONFIRM',2)]:
  xs=[];ids=[];families=[];pars=[];branches=[]
  for fi,fam in enumerate(FAMILIES):
   for i in range(plan[f'{split}_parents_each']):
    if fam=='ID':
     xx,bb,th=V.S.clean(2,int(rng(10,scode,fi,i).integers(1,2**31)));j=i%2;x=xx[j];param=th[j];branch=str(bb[j]);param=json.loads(json.dumps(param,default=lambda z:z.tolist()))
    else:
     r=rng(10,scode,fi,i);native=fam.replace('_calibrated','');x,param,_=(B.modal(r,native) if fam in ('freq_low','damping_low','near_degenerate','weak_mode') else B.mechanical(r,native));branch='n/a'
     if fam.endswith('_calibrated'):x=(x*gains[native]).astype(np.float32);param={**param,'sensor_gain_hypothetical':gains[native]}
    x=np.asarray(x,np.float32);assert x.shape==(N,) and np.isfinite(x).all();h=arrsha(x);assert h not in seen and h not in old;seen.add(h)
    sid=f'V3_{split}_{fam}_{i:03d}';xs.append(x);ids.append(sid);families.append(fam);pars.append(json.dumps(param,default=lambda z:z.tolist(),allow_nan=False));branches.append(branch)
    manifest.append({'split':split,'root_system_id':sid,'signal_variant_id':sid,'family_id':fam,'family_version':'V3','params_json':pars[-1],'validity':'finite generator output; physical SI unverified','qc_status':'PASS_FINITE_UNIQUE','fs':512,'N':N,'SCALE':B.SCALE,'clean_rms':float(np.sqrt(np.mean(x.astype(float)**2))),'clean_peak':float(np.max(np.abs(x))),'forcing':'ideal impulse' if fam!='duffing_hard' else 'initial velocity impulse analogue','output_type':'normalized response','clean_sha':h,'branch':branch})
  archive(f'DATASETS/{split}.npz',x=np.stack(xs),sample_id=np.array(ids),family=np.array(families),params_json=np.array(pars),branch=np.array(branches))
 table('MANIFEST.csv',manifest);status('data','DONE',{'DEV':256,'CONFIRM':512,'historical_clean_overlap':0})
def generator_qc():
 from scipy.integrate import solve_ivp
 rows=[]
 for split in ('DEV','CONFIRM'):
  a=np.load(D/f'DATASETS/{split}.npz');x=a['x'];fam=a['family'];params=a['params_json'];ids=a['sample_id']
  for i in range(len(x)):
   y=x[i];p=json.loads(str(params[i]));state='PASS_FINITE';reldiff=None
   if str(fam[i]).startswith('mdof_'):
    state='PASS_STABLE_POLES' if float(p['eigen_real_max'])<0 else 'FAIL_UNSTABLE_POLES'
   if str(fam[i])=='duffing_hard':
    f=float(p['f_hz']);w=2*np.pi*f;v0=float(p['initial_velocity']);alpha=.012*w;tt=np.arange(N)/512
    def rhs(t,z):return [z[1],-2*alpha*z[1]-w*w*z[0]-.5*w*w*z[0]**3]
    sol=solve_ivp(rhs,(0,tt[-1]),[0,v0],t_eval=tt,method='DOP853',rtol=1e-9,atol=1e-11,max_step=1/1024)
    reldiff=float(np.sqrt(np.mean((sol.y[0]-y.astype(float))**2))/max(np.sqrt(np.mean(sol.y[0]**2)),1e-12));state='PASS_HIGH_PRECISION' if sol.success and reldiff<.01 else 'UNVERIFIED_CLEAN'
   rows.append({'split':split,'root_system_id':str(ids[i]),'family':str(fam[i]),'qc_state':state,'finite':bool(np.isfinite(y).all()),'relative_high_precision_RMS_difference':reldiff,'all_2048_samples':len(y)==N})
 table('GENERATOR_QC.csv',rows);status('generator_qc','DONE' if all(r['qc_state']!='UNVERIFIED_CLEAN' and r['qc_state']!='FAIL_UNSTABLE_POLES' for r in rows) else 'PARTIAL',{'unverified':sum(r['qc_state']=='UNVERIFIED_CLEAN' for r in rows)})
def one_step():
 n=V.net();before=V.model_state_hash(n);rows=[]
 for split,scode in [('DEV',1),('CONFIRM',2)]:
  a=np.load(D/f'DATASETS/{split}.npz');x=a['x'];out=np.empty((len(x),2,2,2,N),np.float32);eps=np.empty((len(x),2,2,N),np.float32)
  for ti,tau in enumerate(TAUS):
   for rep in range(2):
    eps[:,ti,rep]=rng(20,scode,ti,rep).standard_normal(x.shape,dtype=np.float32);y=(x+np.float32(tau)*eps[:,ti,rep]).astype(np.float32);charge('ordinary',len(x));d=V.D_np(n,y,tau);out[:,ti,rep,0]=y;out[:,ti,rep,1]=d
    for i in range(len(x)):
     clean=x[i].astype(float);rr=lambda z:float(np.mean((z.astype(float)-clean)**2));rows.append({'split':split,'root_system_id':str(a['sample_id'][i]),'family':str(a['family'][i]),'tau':tau,'noise_repeat':rep,'NOISY_MSE':rr(y[i]),'ZERO_MSE':float(np.mean(clean**2)),'ONE_STEP_D_MSE':rr(d[i]),'clean_sha':arrsha(x[i]),'noisy_sha':arrsha(y[i]),'actual_SNR_dB':float(20*np.log10(max(np.sqrt(np.mean(clean**2)),1e-12)/tau))})
  archive(f'PREDICTIONS/{split}.npz',outputs=out,epsilon=eps,sample_id=a['sample_id'])
 assert V.model_state_hash(n)==before;table('ONE_STEP_PAIRED.csv',rows);status('one_step','DONE',{'observations':len(rows)})
def path():
 a=np.load(D/'DATASETS/CONFIRM.npz');p=np.load(D/'PREDICTIONS/CONFIRM.npz');x=a['x'];out=p['outputs'];sel={f:sorted(np.flatnonzero(a['family']==f),key=lambda i:arrsha(x[i]))[:12] for f in FAMILIES};write('PATH_SELECTION_LOCKED.json',{f:[int(i) for i in v] for f,v in sel.items()});idx=read('PATH_INDEX.json') if (D/'PATH_INDEX.json').exists() else {};n=V.net();before=V.model_state_hash(n);records=[]
 for f in FAMILIES:
  for i in sel[f]:
   for ti,tau in enumerate(TAUS):
    grid=V.grid(tau,256)
    for rep in range(2):
     key=f'{i}-{ti}-{rep}';asset=f'PATHS/{key}.npz';y=out[i,ti,rep,0];d=out[i,ti,rep,1]
     if key not in idx:
      rr=rng(30,int(i),ti,rep);inc=rr.standard_normal((256,16,N),dtype=np.float32)*np.sqrt(-np.diff(grid)).astype(np.float32)[:,None,None];charge('path',4096);z=V.integrate(n,np.tile(y,(16,1)),grid,inc);charge('ordinary',16);term=V.D_np(n,z,V.RHO);archive(asset,z=z,terminal_D=term,clean=x[i],y=y,one_step_D=d,grid=grid);idx[key]=sha(D/asset);write('PATH_INDEX.json',idx)
     q=np.load(D/asset);clean=x[i].astype(float);methods={'NOISY':y,'ZERO':np.zeros(N),'ONE_STEP_D':d,'TRUNCATED_MEAN':q['z'].mean(0),'TERMINAL_D_MEAN':q['terminal_D'].mean(0)}
     for name,pred in methods.items():records.append({'key':key,'family':f,'root_system_id':str(a['sample_id'][i]),'tau':tau,'rep':rep,'method':name,'MSE':float(np.mean((pred.astype(float)-clean)**2)),'complex_10_220_MSE':float(np.mean(np.abs(np.fft.rfft(pred.astype(float)-clean))**2)),'tail_MSE':float(np.mean((pred[-512:].astype(float)-clean[-512:])**2))})
 table('PATH_PAIRED.csv',records);assert V.model_state_hash(n)==before;status('path','DONE',{'observations':len(idx),'rows':len(records)})
def risk_metrics(pred,clean):
 pred=np.asarray(pred,np.float64);clean=np.asarray(clean,np.float64);err=pred-clean
 freq=np.fft.rfftfreq(N,1/512);sp=np.fft.rfft(err)/N;mask=(freq>=10)&(freq<=220)
 csp=np.fft.rfft(clean)/N;psp=np.fft.rfft(pred)/N;power=np.abs(csp)**2;reliable=mask&(power>=np.quantile(power[mask],.75))
 return {'mse':float(np.mean(err**2)),'spectrum_complex_mse':float(np.sum(2*np.abs(sp[mask])**2)),'tail_mse':float(np.mean(err[-512:]**2)),'rms':float(np.sqrt(np.mean(pred**2))),'tail_rms':float(np.sqrt(np.mean(pred[-512:]**2))),'envelope_mae':float(np.mean(np.abs(np.abs(hilbert(pred))-np.abs(hilbert(clean))))),'phase_error_reliable':float(np.sqrt(np.mean(np.angle(psp[reliable]*np.conj(csp[reliable]))**2))) if np.any(reliable) else None,'corr':float(np.dot(pred,clean)/(max(np.linalg.norm(pred)*np.linalg.norm(clean),1e-15)))}
def summarize():
 a=np.load(D/'DATASETS/CONFIRM.npz');p=np.load(D/'PREDICTIONS/CONFIRM.npz');pred_all=p['outputs'];idx=read('PATH_INDEX.json') if (D/'PATH_INDEX.json').exists() else {};selection=read('PATH_SELECTION_LOCKED.json');rows=[];weak=[]
 from scipy.signal import butter,sosfiltfilt
 sos=butter(4,230,fs=512,output='sos')
 for fam,ii in selection.items():
  for i in ii:
   clean=a['x'][i];sid=str(a['sample_id'][i])
   for ti,tau in enumerate(TAUS):
    for rep in range(2):
     key=f'{i}-{ti}-{rep}'
     if key not in idx:continue
     q=np.load(D/f'PATHS/{key}.npz');assert sha(D/f'PATHS/{key}.npz')==idx[key];y=pred_all[i,ti,rep,0];d=pred_all[i,ti,rep,1];assert np.array_equal(q['clean'],clean) and np.array_equal(q['y'],y) and np.array_equal(q['one_step_D'],d)
     preds={'NOISY':y,'ZERO':np.zeros_like(y),'ONE_STEP_D':d,'SIMPLE_BASELINE':sosfiltfilt(sos,y),'TRUNCATED_MEAN':q['z'].mean(0),'TERMINAL_D_MEAN':q['terminal_D'].mean(0)}
     for method,pred in preds.items():rows.append({'key':key,'root_system_id':sid,'family':fam,'tau':tau,'noise_repeat':rep,'method':method,**risk_metrics(pred,clean)})
 table('PARENT_PAIRED_RISK.csv',rows);table('MECHANICAL_FIDELITY.csv',rows)
 famrows=[];rngb=rng(700)
 for fam in FAMILIES:
  for tau in TAUS:
   group=[r for r in rows if r['family']==fam and r['tau']==tau];by={}
   for r in group:by.setdefault(r['root_system_id'],{}).setdefault(r['noise_repeat'],{})[r['method']]=r
   complete=[];harm_noisy=[];harm_zero=[];structure=[]
   for sid,observations in by.items():
    if len(observations)==2 and all('ONE_STEP_D' in obs and 'TERMINAL_D_MEAN' in obs for obs in observations.values()):
     complete.append(np.mean([obs['TERMINAL_D_MEAN']['mse']-obs['ONE_STEP_D']['mse'] for obs in observations.values()]));harm_noisy.append(np.mean([obs['TERMINAL_D_MEAN']['mse']>obs['NOISY']['mse'] for obs in observations.values()]));harm_zero.append(np.mean([obs['TERMINAL_D_MEAN']['mse']>obs['ZERO']['mse'] for obs in observations.values()]));structure.append(np.mean([obs['TERMINAL_D_MEAN']['spectrum_complex_mse']-obs['ONE_STEP_D']['spectrum_complex_mse'] for obs in observations.values()]))
   if not complete:continue
   v=np.asarray(complete);boots=np.mean(v[rngb.integers(0,len(v),(2000,len(v)))],axis=1)
   famrows.append({'family':fam,'tau':tau,'n_root_system':len(v),'mean_delta_multi_minus_one_MSE':float(v.mean()),'CI95_low':float(np.quantile(boots,.025)),'CI95_high':float(np.quantile(boots,.975)),'harm_rate':float(np.mean(v>0)),'harm_vs_noisy_rate':float(np.mean(harm_noisy)),'harm_vs_zero_rate':float(np.mean(harm_zero)),'mean_delta_complex_spectrum':float(np.mean(structure)),'complete_12_parent_protocol':len(v)==12})
 table('FAMILY_PAIRED_SUMMARY.csv',famrows)
 failures=[]
 for r in famrows:
  if r['complete_12_parent_protocol'] and r['CI95_low']>0 and r['mean_delta_complex_spectrum']>0:failures.append(f"- {r['family']} τ={r['tau']}: paired MSE and complex spectrum both worse; family cell, uncorrected multiple comparisons.")
 (D/'FAILURE_CASES.md').write_text('# 可核查失败清单\n\n'+('\n'.join(failures) if failures else '目前没有同时满足完整均衡、系统聚类区间大于0与复谱误差增加的家族单元；不得强行列为确认失败。')+'\n',encoding='utf8')
 status('analysis','DONE' if all(r['complete_12_parent_protocol'] for r in famrows) and len(famrows)==16 else 'PARTIAL',{'n_paired_rows':len(rows),'n_complete_cells':sum(r['complete_12_parent_protocol'] for r in famrows)})
 write('MECHANISM_DECISION.json',{'state':'UNRESOLVED_NUMERICAL' if not all(r['complete_12_parent_protocol'] for r in famrows) or len(famrows)!=16 else 'PENDING_MC_GRID_CONTROLS','claim':'family deltas are paired system-level estimates, not proof of prior mismatch','no_training':True})
def numerical_controls():
 a=np.load(D/'DATASETS/CONFIRM.npz');p=np.load(D/'PREDICTIONS/CONFIRM.npz');sel=read('PATH_SELECTION_LOCKED.json');idx=read('PATH_INDEX.json');n=V.net();before=V.model_state_hash(n);mc=[];fine=[]
 for fam in FAMILIES:
  i=sel[fam][0]
  for ti,tau in enumerate(TAUS):
   key=f'{i}-{ti}-0'
   if key not in idx:continue
   old=np.load(D/f'PATHS/{key}.npz');grid=old['grid'];y=old['y'];clean=old['clean'];z0=old['terminal_D'];rr=rng(40,int(i),ti,0)
   inc=rr.standard_normal((256,16,N),dtype=np.float32)*np.sqrt(-np.diff(grid)).astype(np.float32)[:,None,None]
   charge('path',4096);z1=V.integrate(n,np.tile(y,(16,1)),grid,inc);charge('ordinary',16);d1=V.D_np(n,z1,V.RHO)
   for m in (8,16):
    mean0=z0[:m].mean(0);mean1=d1[:m].mean(0);se=np.sqrt((np.var(z0[:m].astype(float),axis=0,ddof=1)+np.var(d1[:m].astype(float),axis=0,ddof=1))/m)
    mc.append({'family':fam,'root_system_id':str(a['sample_id'][i]),'tau':tau,'M_each_group':m,'mean_group_distance_RMS':float(np.sqrt(np.mean((mean0-mean1)**2))),'path_mc_error_RMS_estimate':float(np.sqrt(np.mean(se**2))),'MSE_group0':risk_metrics(mean0,clean)['mse'],'MSE_group1':risk_metrics(mean1,clean)['mse']})
   # Split the original prelocked coarse Brownian increment; first eight paths remain coupled.
   oldinc=rng(30,int(i),ti,0).standard_normal((256,16,N),dtype=np.float32)[:,:8]*np.sqrt(-np.diff(grid)).astype(np.float32)[:,None,None]
   bridge=rng(41,int(i),ti,0).standard_normal((256,8,N),dtype=np.float32)*np.sqrt(-np.diff(grid)/4).astype(np.float32)[:,None,None]
   inc1=(oldinc/2+bridge).astype(np.float32);inc2=(oldinc-inc1).astype(np.float32);finc=np.empty((512,8,N),np.float32);finc[0::2]=inc1;finc[1::2]=inc2
   vf=V.grid(tau,512);assert np.allclose(vf[::2],grid,atol=1e-15,rtol=1e-12);assert np.max(np.abs(finc[0::2]+finc[1::2]-oldinc))<1e-6
   charge('path',4096);zf=V.integrate(n,np.tile(y,(8,1)),vf,finc);charge('ordinary',8);df=V.D_np(n,zf,V.RHO);coarse=old['terminal_D'][:8].mean(0);fmean=df.mean(0)
   fine.append({'family':fam,'root_system_id':str(a['sample_id'][i]),'tau':tau,'M':8,'K_coarse':256,'K_fine':512,'brownian_coupling_exact':True,'coarse_MSE':risk_metrics(coarse,clean)['mse'],'fine_MSE':risk_metrics(fmean,clean)['mse'],'paired_output_RMS':float(np.sqrt(np.mean((coarse-fmean)**2)))})
 table('MC_PATH_DECOMPOSITION.csv',mc);table('COARSE_FINE_COUPLING.csv',fine);assert V.model_state_hash(n)==before;status('numerical_controls','DONE',{'cells':len(fine),'independent_groups':len(mc)//2})
def factor_controls():
 n=V.net();before=V.model_state_hash(n);rows=[]
 for factor in ('freq_low','damping_low'):
  for j in range(8):
   seed=(ROOT_SEED,80,0 if factor=='freq_low' else 1,j);x0,p0,_=B.modal(np.random.default_rng(np.random.SeedSequence(seed)),'base');x1,p1,_=B.modal(np.random.default_rng(np.random.SeedSequence(seed)),factor)
   for ti,tau in enumerate(TAUS):
    eps=rng(81,j,ti).standard_normal(N,dtype=np.float32)
    for state,x,params in [('in_support',x0,p0),('changed',x1,p1)]:
     y=(x+np.float32(tau)*eps).astype(np.float32);charge('ordinary',1);d=V.D_np(n,y[None],tau)[0]
     rows.append({'factor':factor,'paired_system_id':f'{factor}_{j}','state':state,'tau':tau,'clean_rms':float(np.sqrt(np.mean(x.astype(float)**2))),'noisy_MSE':risk_metrics(y,x)['mse'],'one_step_MSE':risk_metrics(d,x)['mse'],'f_hz':json.dumps(params.get('f_hz')),'zeta':json.dumps(params.get('zeta')),'matched_epsilon':True,'amplitude_and_SNR_not_matched':True})
 table('FACTOR_CONTROLS_DEV.csv',rows);assert V.model_state_hash(n)==before;status('factor_controls','DONE',{'paired_systems_each':8,'factors':['freq_low','damping_low'],'limitation':'amplitude and SNR not matched; descriptive only'})
def wavelet():
 W=module('frozen_wavelet_bridge',ROOT/'diagnostics/wavelet_diagnostic_bridge_v1/wavelet_bridge.py')
 a=np.load(D/'DATASETS/CONFIRM.npz');p=np.load(D/'PREDICTIONS/CONFIRM.npz');sel=read('PATH_SELECTION_LOCKED.json');idx=read('PATH_INDEX.json');rows=[]
 with (D/'FAMILY_PAIRED_SUMMARY.csv').open(encoding='utf-8-sig') as f:family_summary=list(csv.DictReader(f))
 eligible={(r['family'],float(r['tau'])) for r in family_summary if r['complete_12_parent_protocol']=='True' and float(r['CI95_low'])>0 and float(r['mean_delta_complex_spectrum'])>0}
 for fam in FAMILIES:
  i=sel[fam][0]
  for ti,tau in enumerate(TAUS):
   if (fam,tau) not in eligible:continue
   key=f'{i}-{ti}-0'
   if key not in idx:continue
   q=np.load(D/f'PATHS/{key}.npz');clean=a['x'][i].astype(float);preds={'NOISY':p['outputs'][i,ti,0,0],'ONE_STEP_D':p['outputs'][i,ti,0,1],'TERMINAL_D_MEAN':q['terminal_D'].mean(0)}
   for method,pred in preds.items():
    e=np.asarray(pred,float)-clean;coeff=W.wave(e);assert abs(float(np.sum(coeff*coeff))-float(np.sum(e*e)))<1e-8
    for band,ix in W.band_slices().items():rows.append({'family':fam,'root_system_id':str(a['sample_id'][i]),'tau':tau,'method':method,'band':band,'coefficient_energy_per_signal_sample':float(np.sum(coeff[ix]**2)/N),'coefficient_count':len(ix),'actual_time_MSE':float(np.mean(e*e))})
 if rows:table('WAVELET_FIDELITY_LOCALIZATION.csv',rows)
 status('wavelet','DONE' if rows else 'NOT_RUN',{'reason':None if rows else 'no family cell met preregistered confirmed-harm rule','representative_prelocked_cells':len(rows)//(3*6),'orthogonality':'tested per signal' if rows else None})
 (D/'WAVELET_IMAGE_MAPPING.md').write_text('# 小波与图像扩散机制映射\n\n固定周期正交 db4 level5 仅在缓存残差离线使用，Parseval 与重构逐条验证。各带能量不构成独立因果证据，也不能精确定位触边原子。当前没有经独立确认、数值控制和可辨识性三重支持的图像领域机制对应：`NO_SUPPORTED_IMAGE_ANALOGY`。不得据热图加入小波损失或后处理。\n',encoding='utf8')
 (D/'NEXT_SINGLE_FACTOR_PROTOCOL.md').write_text('# 下一轮单因素协议\n\n先完成 V3 均衡确认、独立路径与网格核对，并针对被确认的失败类型建立新 DEV/CONFIRM。若数值差异与效应同量级，优先只改变网格密度并固定模型/观测/随机流；若可辨识的 OOD 结构损伤在数值控制后持续，先比较相同系统的幅值/SNR匹配控制。此处不预选训练修复。\n',encoding='utf8')
def report():
 z=read('STATUS.json');audit=read('LEGACY_AUDIT.json') if (D/'LEGACY_AUDIT.json').exists() else None
 fam=[]
 if (D/'FAMILY_PAIRED_SUMMARY.csv').exists():
  with (D/'FAMILY_PAIRED_SUMMARY.csv').open(encoding='utf-8-sig') as f:fam=list(csv.DictReader(f))
 lines=['# V3 OOD 后验保真机制诊断','',f'状态：{json.dumps({k:v["state"] for k,v in z.items()},ensure_ascii=False)}','',f'旧路径：{audit}','',f'新路径计算：{read("COMPUTE_LEDGER.json") if (D/"COMPUTE_LEDGER.json").exists() else "未锁定"}','','## 已完成配对结果','', '|家族|τ|系统数|多步−一步 MSE|95%区间|多步伤害率|','|---|---:|---:|---:|---:|---:|']
 for r in fam:lines.append(f'|{r["family"]}|{r["tau"]}|{r["n_root_system"]}|{float(r["mean_delta_multi_minus_one_MSE"]):.5g}|[{float(r["CI95_low"]):.5g}, {float(r["CI95_high"]):.5g}]|{float(r["harm_rate"]):.3f}|')
 lines+=['','## 解释边界','','`TRUNCATED_MEAN` 是正噪声层条件均值的蒙特卡洛估计；`TERMINAL_D_MEAN` 是逐路径 Tweedie 映射后均值，并非已认证的 clean 后验样本。单一真值的偏差可来自条件均值收缩。只在完整均衡确认集与独立路径/网格检查都支持时，才进一步考虑先验错配。','']
 (D/'RESULTS_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
def main():
 stages={'audit':audit,'weak':weak_audit,'plan':plan,'protocol':protocol,'data':generate,'generator_qc':generator_qc,'one_step':one_step,'path':path,'summarize':summarize,'numerical_controls':numerical_controls,'factor_controls':factor_controls,'wavelet':wavelet,'report':report}
 for name in sys.argv[1:] or stages:
  try:stages[name]()
  except Exception as e:status(name,'FAILED',repr(e));raise
if __name__=='__main__':main()
