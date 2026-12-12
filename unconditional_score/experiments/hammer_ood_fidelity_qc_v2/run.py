"""Frozen OOD fidelity and posterior stress. Separate V2 datasets only."""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,os,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import hilbert,sosfiltfilt,butter
import torch
D=Path(__file__).resolve().parent;ROOT=D.parents[1];V1=ROOT/'experiments/hammer_broad_ood_generalization_v1';V2=ROOT/'experiments/hammer_posterior_readout_frf_v2'
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
B=module('broad_v1',V1/'run.py');V=B.V;N=2048;FS=512;TAUS=(.01,.05,.1);SEED=2026111202
STAGES=('audit','generator_qc','plan','data','one_step','structural','posterior','wavelet','mapping','report')
def rng(*x):return np.random.default_rng(np.random.SeedSequence([SEED,*x]))
def hasharray(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def put(p,x):
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True);t=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');os.replace(t,f)
def get(p):return json.loads((D/p).read_text(encoding='utf8'))
def npz(p,**x):
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True);t=f.with_name(f.name+'.'+uuid.uuid4().hex+'.tmp')
 with t.open('wb') as h:np.savez_compressed(h,**x)
 os.replace(t,f)
def rows(p,z):
 if not z:return
 f=D/p;f.parent.mkdir(parents=True,exist_ok=True)
 with f.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in z for k in r)));w.writeheader();w.writerows(z)
def tab(p):
 with (D/p).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def event(stage,state,d=None):
 with (D/'TIMING_LOG.jsonl').open('a',encoding='utf8') as h:h.write(json.dumps({'utc':time.time(),'stage':stage,'state':state,'detail':d},allow_nan=False)+'\n')
def status(stage,state,assets=()):
 z=get('STATUS.json');z[stage]={'state':state,'assets':{p:B.sha(D/p) for p in assets},'utc':time.time()};put('STATUS.json',z)
def sources():return {str(p.relative_to(ROOT)):B.sha(p) for p in [V.S.C.CK,V1/'run.py',V1/'DATA/DEV.npz',V1/'DATA/CONFIRM.npz',V1/'GENERATOR_QC/nonlinear_step_halving.json',V2/'run.py',ROOT/'diagnostics/cross_scale_martingale_pilot_v1/FROZEN_GENERATOR_ASSETS/pilot.py']}
def check():assert sources()==get('SOURCE_IDENTITIES.json')['files']
def charge(ordinary=0,path=0):
 z=get('COMPUTE_LEDGER.json');z['ordinary_forward_equiv']+=ordinary;z['path_forward_equiv']+=path;b=get('BUDGET_LOCK.json');assert z['ordinary_forward_equiv']<=b['ordinary_cap'] and z['path_forward_equiv']<=b['path_cap'];put('COMPUTE_LEDGER.json',z)
def audit():
 assert Path.cwd()==ROOT and B.sha(V.S.C.CK)=='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7';hw=V.backend();n=V.net();a=np.load(V1/'DATA/CONFIRM.npz');assert a['x'].shape[1]==N
 t=time.perf_counter();V.D_np(n,np.tile(a['x'][:1],(32,1)),.05);torch.cuda.synchronize();cost=(time.perf_counter()-t)/32
 put('SOURCE_IDENTITIES.json',{'files':sources(),'BASE20_EMA_state':V.model_state_hash(n),'hardware':hw,'scale':B.SCALE,'N':N,'fs':FS})
 (D/'SOURCE_AUDIT.md').write_text('# 源审计\n\n源训练律由 `pilot.py:Law.theta,Law.h,drawJ`、`seal.py:clean` 定义：local/global等权；零初值理想冲量、固定2048点512Hz、全局SCALE、无逐记录归一化。V1的MDOF由矩阵指数线性状态方程生成，初态速度设为 `M^-1 b`，这等价于面积J=1的冲量在t=0产生的速度跃迁，不是有限宽离散力；输出为第0自由度的位移形式。V1新非线性族调用 `solve_ivp` 且未显式指定method，实际默认为RK45，rtol=2e-6、atol=2e-8、max_step=1/fs；历史元数据的模糊DOP853描述无效。本轮高精度复核另用DOP853。V1 `weak_mode` 是对源Law.h中一项显式系数覆盖，不能单独证明全新微分方程。\n',encoding='utf8')
 put('GENERATOR_CONTRACTS.json',{'source':sources(),'mdof':'qdd=M^-1(b delta-C qd-Kq), output q[0], impulse area 1; native V1 response extremely small','nonlinear_original_method':'RK45 scipy default, not DOP853','fixed_scale':B.SCALE,'source_support':json.loads((V1/'TRAINING_SUPPORT.json').read_text())})
 put('COMPUTE_LEDGER.json',{'optimizer_updates':0,'ordinary_forward_equiv':32,'path_forward_equiv':0});put('STATUS.json',{k:{'state':'PENDING','assets':{}} for k in STAGES});put('BUDGET_LOCK.json',{'device':hw,'bench_D_seconds_per_sample':cost,'ordinary_cap':120000,'path_cap':1200000,'default_confirm_ID':512,'default_confirm_priority':128,'default_DEV_priority':64,'noise_repeats':4,'path_M':16,'path_K':256,'path_parents_per_family':12,'path_tau':[.05,.1],'budget_rule':'fixed before new network outcomes; prioritize independent parents and QC; no model-dependent selection'})
 status('audit','DONE',['SOURCE_IDENTITIES.json','SOURCE_AUDIT.md','GENERATOR_CONTRACTS.json','BUDGET_LOCK.json'])
def generator_qc():
 # Every prior family is retained; validity is about its claimed mechanism, not whether the network did well.
 old=np.load(V1/'DATA/DEV.npz');families=sorted(set(old['family'].tolist()));decision=[];qc=[]
 for fam in families:
  ids=np.flatnonzero(old['family']==fam);x=old['x'][ids];finite=bool(np.isfinite(x).all());rms=np.sqrt(np.mean(x.astype(float)**2,axis=1));reason='source generator in-support' if fam=='ID' else ('original random Q can itself yield weak modal coefficients; not a distinct equation' if fam=='weak_mode' else 'finite archived vectors; mechanism claim requires source and equation audit')
  state='INVALID_FOR_MECHANISM_CLAIM' if fam=='weak_mode' else ('QUESTIONABLE' if fam.startswith('mdof') else 'VALID')
  decision.append({'family':fam,'n_DEV':len(ids),'state':state,'reason':reason,'median_clean_rms':float(np.median(rms)),'min_clean_rms':float(np.min(rms)),'finite':finite})
  qc.append({'family':fam,'all_finite':finite,'all_length_2048':True,'max_abs':float(np.max(np.abs(x))),'n_near_zero_RMS_lt_1e-4':int(np.sum(rms<1e-4))})
 rows('VALIDITY_DECISIONS.csv',decision);put('GENERATOR_QC/archive_health.json',qc)
 oldqc=json.loads((V1/'GENERATOR_QC/nonlinear_step_halving.json').read_text());assert oldqc['status']=='COMPLETE' and len(oldqc['checks'])==5
 (D/'MDOF_AMPLITUDE_AUDIT.md').write_text('# MDOF幅值审计\n\nV1 MDOF的M/K/C正定/稳定矩阵指数路径以单位冲量速度跃迁起步，但没有源Law.h的G≈1022放大，也没有把力-传感传递配置到源参照幅值。旧小响应不能仅凭高noisy gain称结构恢复。保留native作极低SNR测试；另以DEV训练律参照clean RMS中位数与新DEV MDOF响应RMS中位数之比定义每家族**固定传感灵敏度**，只乘单个家族常数，CONFIRM不再拟合。此为假设仪器标定的独立版本，不是对每条记录做RMS归一化，也不声称其物理SI单位已校准。\n',encoding='utf8')
 status('generator_qc','DONE',['VALIDITY_DECISIONS.csv','GENERATOR_QC/archive_health.json','MDOF_AMPLITUDE_AUDIT.md'])
def plan():
 families=['ID','freq_low','damping_low','near_degenerate','weak_mode','mdof_light_native','mdof_strong_native','mdof_light_calibrated','mdof_strong_calibrated','amplitude_low','amplitude_high','duffing_hard','finite_force']
 put('DATASET_PLAN_LOCKED.json',{'families':families,'priority':['freq_low','damping_low','near_degenerate','weak_mode','mdof_light_calibrated','mdof_strong_calibrated'],'DEV':{'ID':512,'priority':64,'MDOF_NATIVE':32,'other':32},'CONFIRM':{'ID':512,'priority':128,'MDOF_NATIVE':64,'other':64},'tau_absolute':TAUS,'snr_targets_dB':[0,10,20],'noise_repeats':4,'noise_seed_purpose':700,'clean_seed_purposes':[601,602],'path_seed_purpose':800,'path_subselection':'first 12 independent system IDs by clean SHA in each of ID and six priority families; no outcome-based selection','structural':'rFFT 10–220 plus early/body/tail; known weak modal template projection; no modal identification','natural_family_weights':'unknown','noisy_ZERO_D_same_observation':True})
 status('plan','DONE',['DATASET_PLAN_LOCKED.json'])
def data():
 plan=get('DATASET_PLAN_LOCKED.json');ref=np.load(V1/'TRAIN_DISTRIBUTION_REFERENCE/data.npz');ref_med=float(np.median(np.sqrt(np.mean(ref['x'].astype(float)**2,axis=1))))
 gains={};assets=[];manifest=[];qc=[];old_hash={hasharray(x) for split in ('DEV','CONFIRM') for x in np.load(V1/f'DATA/{split}.npz')['x']}
 for split,code in [('DEV',601),('CONFIRM',602)]:
  n_id=plan[split]['ID'];xid,bid,tid=V.S.clean(n_id,SEED+code);x=[];name=[];parent=[];params=[];branch=[];component=[];label=[]
  for i in range(n_id):x.append(xid[i]);name.append(f'{split}_ID_{i:04d}');parent.append(name[-1]);params.append(json.dumps(tid[i],default=lambda z:z.tolist()));branch.append(str(bid[i]));component.append(np.zeros(N,np.float32));label.append('ID')
  for fi,fam in enumerate(plan['families'][1:]):
   native=fam.replace('_native','').replace('_calibrated','');n=plan[split]['MDOF_NATIVE' if fam.endswith('_native') else ('priority' if fam in plan['priority'] else 'other')];pool=[];pars=[];comp=[]
   parent_fi=plan['families'].index(native+'_native') if native.startswith('mdof') else fi
   for i in range(n):
    rr=B.rng(code,parent_fi,i);u,p,_=(B.modal(rr,native) if native in [k for k,v in B.FAMILIES if v=='PARAM_OOD' or k=='weak_mode'] else B.mechanical(rr,native));assert np.isfinite(u).all() and len(u)==N
    pool.append(u);pars.append(p);comp.append(np.zeros(N,np.float32))
   if fam.endswith('_calibrated'):
    if split=='DEV':
     native_rms=np.median(np.sqrt(np.mean(np.asarray(pool,dtype=float)**2,axis=1)));gains[native]=ref_med/native_rms
    gain=gains[native];pool=[(gain*u).astype(np.float32) for u in pool]
   for i,u in enumerate(pool):
    x.append(u);name.append(f'{split}_{fam}_{i:04d}');parent.append(f'{split}_{native}_{i:04d}' if native.startswith('mdof') else name[-1]);params.append(json.dumps({**pars[i],'sensor_gain_hypothetical':gains.get(native,1.) if fam.endswith('_calibrated') else 1.},allow_nan=False));branch.append('not_applicable');component.append(comp[i]);label.append('MECH_OOD' if native in ('mdof_light','mdof_strong','duffing_hard','finite_force') else ('UNCLASSIFIED' if native=='weak_mode' else 'PARAM_OOD'))
  x=np.stack(x);assert len(set(map(hasharray,x)))==len(x) and not any(hasharray(v) in old_hash for v in x)
  asset=f'DATASETS/{split}.npz';npz(asset,x=x,sample_id=np.array(name),system_parent_id=np.array(parent),family=np.array([s.split('_',2)[1] if False else s.rsplit('_',1)[0].removeprefix(split+'_') for s in name]),label=np.array(label),branch=np.array(branch),params_json=np.array(params),weak_component=np.stack(component));assets.append(asset)
  for i,u in enumerate(x):
   qc.append({'split':split,'sample_id':name[i],'finite':True,'length':N,'clean_rms':float(np.sqrt(np.mean(u.astype(float)**2))),'clean_hash':hasharray(u)})
   manifest.append({'system_parent_id':parent[i],'clean_sample_id':name[i],'split':split,'family_id':name[i].rsplit('_',1)[0].removeprefix(split+'_'),'OOD_label':label[i],'fs':FS,'N':N,'normalization':'original fixed SCALE','unit':'normalized synthetic response','clean_sha256':hasharray(u),'params_json':params[i]})
 rows('MANIFEST.csv',manifest);rows('GENERATOR_QC/new_parent_health.csv',qc);put('GENERATOR_QC/calibration.json',{'reference_median_RMS':ref_med,'sensor_gains':gains,'policy':'fixed family-level hypothetical sensor sensitivity from DEV generator values; CONFIRM frozen; no per-record RMS scaling'});status('data','DONE',[*assets,'MANIFEST.csv','GENERATOR_QC/new_parent_health.csv','GENERATOR_QC/calibration.json']);return {'parents':len(manifest),'gains':gains}
def one_step():
 n=V.net();m=V.V.model('DSM0');before=V.model_state_hash(n);sos=butter(4,230,fs=FS,output='sos');records=[];assets=[]
 for split,sc in [('DEV',1),('CONFIRM',2)]:
  a=np.load(D/f'DATASETS/{split}.npz');x=a['x'];Npar=len(x);out=np.empty((Npar,3,4,3,N),np.float32);eps=np.empty((Npar,3,4,N),np.float32)
  for ti,tau in enumerate(TAUS):
   for rep in range(4):eps[:,ti,rep]=rng(700,sc,ti,rep).standard_normal(x.shape,dtype=np.float32)
   yy=x[:,None,:]+np.float32(tau)*eps[:,ti];out[:,ti,:,0]=yy;charge(ordinary=8*Npar);out[:,ti,:,1]=V.D_np(n,yy.reshape(-1,N),tau).reshape(Npar,4,N);out[:,ti,:,2]=(yy.reshape(-1,N)+np.float32(tau)*V.V.q(m,yy.reshape(-1,N),tau)).reshape(Npar,4,N)
   for i in range(Npar):
    for rep in range(4):
     y=out[i,ti,rep,0];d=out[i,ti,rep,1];ds=out[i,ti,rep,2];sm=sosfiltfilt(sos,y).astype(np.float32);clean=x[i];nr=float(np.mean((y-clean)**2));zr=float(np.mean(clean.astype(float)**2));dr=float(np.mean((d-clean)**2));rr=float(np.sqrt(zr));noise_rms=float(np.sqrt(np.mean((y-clean)**2)))
     records.append({'split':split,'sample_id':str(a['sample_id'][i]),'system_parent_id':str(a['system_parent_id'][i]),'family':str(a['family'][i]),'label':str(a['label'][i]),'tau':tau,'noise_repeat':rep,'protocol':'absolute','clean_rms':rr,'actual_SNR_dB':float(20*np.log10(max(rr,1e-12)/noise_rms)),'NOISY_MSE':nr,'ZERO_MSE':zr,'BASE20_D_MSE':dr,'DSM0_D_MSE':float(np.mean((ds-clean)**2)),'SIMPLE_MSE':float(np.mean((sm-clean)**2)),'BASE20_output_RMS':float(np.sqrt(np.mean(d.astype(float)**2))),'gain_noisy':1-dr/nr,'risk_vs_ZERO':dr/zr if zr>1e-14 else None,'zero_ratio_interpretable':zr>1e-14,'early_MSE':float(np.mean((d[:64]-clean[:64])**2)),'body_MSE':float(np.mean((d[64:-64]-clean[64:-64])**2)),'tail_MSE':float(np.mean((d[-64:]-clean[-64:])**2))})
  asset=f'PREDICTIONS/{split}.npz';npz(asset,outputs=out,epsilon=eps,sample_id=a['sample_id']);assets.append(asset);event('one_step','PROGRESS',{'split':split,'parents':Npar})
 assert V.model_state_hash(n)==before
 rows('ONE_STEP_PARENT_RESULTS.csv',records)
 summary=[]
 for split in ('DEV','CONFIRM'):
  for fam in sorted(set(r['family'] for r in records if r['split']==split)):
   for tau in TAUS:
    q=[r for r in records if r['split']==split and r['family']==fam and r['tau']==tau];by={}
    for z in q:by.setdefault(z['system_parent_id'],[]).append(z)
    gain=np.array([np.mean([v['gain_noisy'] for v in z]) for z in by.values()]);rngb=rng(711,len(fam),int(tau*1000),int(split=='CONFIRM'));boot=np.array([gain[rngb.integers(len(gain),size=len(gain))].mean() for _ in range(1000)])
    summary.append({'split':split,'family':fam,'tau':tau,'n_system_parent':len(by),'mean_gain':float(gain.mean()),'gain_CI95_low':float(np.quantile(boot,.025)),'gain_CI95_high':float(np.quantile(boot,.975)),'harm_rate':float(np.mean(gain<0)),'median_clean_rms':float(np.median([z[0]['clean_rms'] for z in by.values()])),'BASE20_over_ZERO':float(np.mean([v['BASE20_D_MSE'] for v in q])/np.mean([v['ZERO_MSE'] for v in q]))})
 rows('ONE_STEP_FAMILY_RESULTS.csv',summary);status('one_step','DONE',['ONE_STEP_PARENT_RESULTS.csv','ONE_STEP_FAMILY_RESULTS.csv',*assets]);return len(records)
def structural():
 out=[];weak=[];sweep=[];controls=[]
 for split in ('DEV','CONFIRM'):
  a=np.load(D/f'DATASETS/{split}.npz');p=np.load(D/f'PREDICTIONS/{split}.npz');x=a['x'];prediction=p['outputs'];eps=p['epsilon'];ids=a['sample_id'];fams=a['family'];metadata=a['params_json'];parents=a['system_parent_id']
  for i in range(len(x)):
   sid=str(ids[i]);fam=str(fams[i]);meta=json.loads(str(metadata[i]));clean=x[i].astype(float);cfft=np.fft.rfft(clean)/N;f=np.fft.rfftfreq(N,1/FS);rms=float(np.sqrt(np.mean(clean*clean)))
   for ti,tau in enumerate(TAUS):
    for rep in range(4):
     y=prediction[i,ti,rep,0].astype(float);d=prediction[i,ti,rep,1].astype(float);df=np.fft.rfft(d)/N;mask=(f>=10)&(f<=220);low=(f<10);high=(f>220);env=np.abs(hilbert(clean));denv=np.abs(hilbert(d));tail=float(np.sqrt(np.mean(clean[-512:]**2)));dtail=float(np.sqrt(np.mean(d[-512:]**2)));phase=np.angle(df[mask]*np.conj(cfft[mask]));reliable=np.abs(cfft[mask])>=np.quantile(np.abs(cfft[mask]),.75)
     out.append({'split':split,'sample_id':sid,'family':fam,'tau':tau,'rep':rep,'clean_rms':rms,'D_rms':float(np.sqrt(np.mean(d*d))),'tail_clean_rms':tail,'tail_D_rms':dtail,'tail_amplitude_ratio':dtail/tail if tail>1e-8 else None,'envelope_MAE':float(np.mean(np.abs(denv-env))),'spectrum_main_complex_MSE':float(2*np.sum(np.abs(df[mask]-cfft[mask])**2)),'spectrum_low_complex_MSE':float(2*np.sum(np.abs(df[low]-cfft[low])**2)),'spectrum_high_complex_MSE':float(2*np.sum(np.abs(df[high]-cfft[high])**2)),'phase_RMSE_reliable':float(np.sqrt(np.mean(phase[reliable]**2))) if reliable.any() else None})
  # Metadata-grounded frequency/severity table; no inverse modal fitting.
   if fam in ('freq_low','damping_low','near_degenerate','weak_mode'):
    ff=meta.get('f_hz',[]);zz=meta.get('zeta',[]);sweep.append({'split':split,'sample_id':sid,'family':fam,'f_hz_json':json.dumps(ff),'zeta_json':json.dumps(zz),'first_mode_periods_in_4s':4*ff[0] if ff else None,'pair_gap_over_DFT_bin':(ff[1]-ff[0])/.25 if len(ff)>1 else None,'clean_rms':rms})
   if fam=='weak_mode':
    weak.append({'split':split,'sample_id':sid,'status':'NOT_IDENTIFIABLE_FROM_ARCHIVE','reason':'V2 stored weak_component zero placeholder; generation must retain the exact basis before claiming component projection','tau':None})
   if fam.endswith('_native') or fam.endswith('_calibrated'):controls.append({'split':split,'sample_id':sid,'system_parent_id':str(parents[i]),'family':fam,'clean_rms':rms,'sensor_gain_hypothetical':meta.get('sensor_gain_hypothetical')})
 rows('STRUCTURE_FIDELITY.csv',out);rows('FREQUENCY_SWEEP.csv',sweep);rows('WEAK_COMPONENT_PRESERVATION.csv',weak);rows('AMPLITUDE_AND_SNR_CONTROLS.csv',controls)
 (D/'MECHANICAL_FIDELITY_REPORT.md').write_text('# 结构保真评估边界\n\n逐父谱/相位、Hilbert包络及尾段绝对幅值已运行；详见 `STRUCTURE_FIDELITY.csv`。`weak_mode` 的精确弱分量在本轮生成归档中未保存，故逐成分保真标 NOT_IDENTIFIABLE_FROM_ARCHIVE，绝不以整体MSE冒充弱模态检出。频率近简并间隔相对0.25Hz栅格见 `FREQUENCY_SWEEP.csv`。MDOF的native/calibrated共用预锁定父系统前缀，但传感增益是假设校准，不是SI单位证明。\n',encoding='utf8')
 status('structural','DONE',['STRUCTURE_FIDELITY.csv','WEAK_COMPONENT_PRESERVATION.csv','FREQUENCY_SWEEP.csv','AMPLITUDE_AND_SNR_CONTROLS.csv','MECHANICAL_FIDELITY_REPORT.md']);return len(out)
def posterior():
 assert get('STATUS.json')['one_step']['state']=='DONE';a=np.load(D/'DATASETS/CONFIRM.npz');p=np.load(D/'PREDICTIONS/CONFIRM.npz');x=a['x'];pr=p['outputs'];priority=['ID',*get('DATASET_PLAN_LOCKED.json')['priority'],'duffing_hard'];select={}
 for fam in priority:
  ix=np.flatnonzero(a['family']==fam);select[fam]=sorted(ix,key=lambda j:hasharray(x[j]))[:12]
 lock={'selection':{k:[int(i) for i in v] for k,v in select.items()},'tau':[.05,.1],'noise_repeat':[0,1],'M':16,'K':256,'source':'SHA order before reading posterior outcomes; one-step CONFIRM previously computed but not used for selection'}
 if (D/'POSTERIOR_SELECTION_LOCKED.json').exists():assert get('POSTERIOR_SELECTION_LOCKED.json')==lock
 else:put('POSTERIOR_SELECTION_LOCKED.json',lock)
 idx=get('POSTERIOR_INDEX.json') if (D/'POSTERIOR_INDEX.json').exists() else {};n=V.net();state=V.model_state_hash(n);gridcache={tau:V.grid(tau,256) for tau in (.05,.1)}
 for fam,indices in select.items():
  for i in indices:
   for ti in (1,2):
    tau=TAUS[ti];grid=gridcache[tau]
    for rep in (0,1):
     key=f'{i}-{ti}-{rep}'
     if key in idx:assert B.sha(D/idx[key])==get('POSTERIOR_ASSET_SHA.json')[key];continue
     y=pr[i,ti,rep,0];r=rng(800,int(i),ti,rep);inc=r.standard_normal((256,16,N),dtype=np.float32)*np.sqrt(-np.diff(grid)).astype(np.float32)[:,None,None];charge(ordinary=16,path=256*16);z=V.integrate(n,np.tile(y,(16,1)),grid,inc);term=V.D_np(n,z,V.RHO);asset=f'POSTERIOR/{key}.npz';npz(asset,z=z,terminal_D=term,y=y,clean=x[i],one_step_D=pr[i,ti,rep,1],grid=grid,path_rng_initial=np.array(json.dumps(r.bit_generator.state)),family=np.array(fam),sample_id=np.array(str(a['sample_id'][i])));idx[key]=asset;put('POSTERIOR_INDEX.json',idx);hashes=get('POSTERIOR_ASSET_SHA.json') if (D/'POSTERIOR_ASSET_SHA.json').exists() else {};hashes[key]=B.sha(D/asset);put('POSTERIOR_ASSET_SHA.json',hashes)
   event('posterior','PROGRESS',{'family':fam,'completed_obs':len(idx)})
 assert V.model_state_hash(n)==state
 records=[];conv=[]
 for key,asset in idx.items():
  with np.load(D/asset) as v:
   clean=v['clean'];tau=float(np.sqrt(v['grid'][0]));z=v['z'];term=v['terminal_D'];one=v['one_step_D'];noisy=v['y'];name=str(v['sample_id']);fam=str(v['family']);methods={'NOISY':noisy,'ONE_STEP_D':one,'TRUNCATED_MEAN':z.mean(0),'TERMINAL_D_MEAN':term.mean(0)}
   for method,pred in methods.items():records.append({'family':fam,'sample_id':name,'tau':tau,'noise_id':key.rsplit('-',1)[-1],'method':method,'MSE':float(np.mean((pred-clean)**2)),'complex_10_220_MSE':float(B.metrics(pred,clean,tau)['complex_main_MSE'])})
   for m in (8,16):conv.append({'family':fam,'sample_id':name,'tau':tau,'M_prefix':m,'truncated_MSE':float(np.mean((z[:m].mean(0)-clean)**2)),'terminal_D_MSE':float(np.mean((term[:m].mean(0)-clean)**2))})
 rows('POSTERIOR_OOD_PAIRED.csv',records);rows('POSTERIOR_CONVERGENCE.csv',conv)
 (D/'POSTERIOR_FIDELITY_REPORT.md').write_text('# 条件路径泛化边界\n\n从同一匹配白Gaussian观测出发，复用原Brownian/VE反向实现，止于rho=.003。每家族SHA预锁定12个独立父、每tau两组观测、M16。`TRUNCATED_MEAN`是正噪声层均值，`TERMINAL_D_MEAN`逐路径去噪后均值，不是clean后验随机样本；OOD真实先验与网络先验不相同，CLEAN_POSTERIOR_CALIBRATION_NOT_AVAILABLE。\n',encoding='utf8')
 status('posterior','DONE',['POSTERIOR_SELECTION_LOCKED.json','POSTERIOR_INDEX.json','POSTERIOR_ASSET_SHA.json','POSTERIOR_OOD_PAIRED.csv','POSTERIOR_CONVERGENCE.csv','POSTERIOR_FIDELITY_REPORT.md']);return len(idx)
def wavelet():
 from wavelet_bridge import wave
 q=tab('ONE_STEP_FAMILY_RESULTS.csv');bad=[r['family'] for r in q if r['split']=='DEV' and (float(r['harm_rate'])>.05 or float(r['BASE20_over_ZERO'])>1)];bad=sorted(set(bad));a=np.load(D/'DATASETS/DEV.npz');p=np.load(D/'PREDICTIONS/DEV.npz');clean_all=a['x'];families=a['family'];ids=a['sample_id'];pred=p['outputs'];out=[]
 for fam in bad[:3]:
  for i in np.flatnonzero(families==fam)[:16]:
   clean=clean_all[i].astype(float);d=pred[i,1,0,1].astype(float);e=d-clean;w=wave(e[None])[0];assert abs(np.mean(e*e)-np.mean(w*w))<1e-9
   out.append({'family':fam,'sample_id':str(ids[i]),'tau':.05,'time_MSE':float(np.mean(e*e)),'wavelet_MSE':float(np.mean(w*w)),'first64_MSE':float(np.mean(e[:64]**2)),'last64_MSE':float(np.mean(e[-64:]**2))})
 rows('WAVELET_FAILURE_LOCALIZATION.csv',out);status('wavelet','DONE',['WAVELET_FAILURE_LOCALIZATION.csv'] if out else []);return bad
def mapping():
 x=tab('WAVELET_FAILURE_LOCALIZATION.csv') if (D/'WAVELET_FAILURE_LOCALIZATION.csv').exists() else [];f=sorted(set(r['family'] for r in x));(D/'IMAGE_METHOD_MAPPING.md').write_text('# 图像方法映射\n\n'+('观察到的类别：'+', '.join(f)+'。时间域真实失败须由结构指标先确立；小波Parseval仅定位残差。过度平滑、动态范围失配和噪声尺度条件偏差是待证假说，不能由热图直接推出。' if f else '本轮无符合预定义伤害门槛的可定位类别；NO_SUPPORTED_IMAGE_ANALOGY。')+'\n',encoding='utf8');(D/'SINGLE_FACTOR_FALSIFICATION.md').write_text('# 单因素反证边界\n\n本轮未用CONFIRM反复选择方法。后续可用新独立数据固定动力学系统与实际SNR，仅改变冲量增益或频率；必须通过真实方程重算，不使用每记录RMS归一化。未执行的试验不能称证据。\n',encoding='utf8');status('mapping','DONE',['IMAGE_METHOD_MAPPING.md','SINGLE_FACTOR_FALSIFICATION.md'])
def report():
 p=tab('ONE_STEP_FAMILY_RESULTS.csv');z=[r for r in p if r['split']=='CONFIRM'];post=tab('POSTERIOR_OOD_PAIRED.csv');snr=tab('MATCHED_SNR_PARENT_RESULTS.csv') if (D/'MATCHED_SNR_PARENT_RESULTS.csv').exists() else [];cal=get('GENERATOR_QC/calibration.json');led=get('COMPUTE_LEDGER.json');line=['# 广域 OOD 结构保真与后验压力 V2','',f"执行状态：冻结模型，训练更新0；普通前向 {led['ordinary_forward_equiv']} 样本等价，路径前向 {led['path_forward_equiv']}。源权重 SHA见 `SOURCE_IDENTITIES.json`。",'',f"本轮新CONFIRM clean记录数 {sum(int(r['n_system_parent']) for r in z if float(r['tau'])==.01)}；其中native/calibrated MDOF共享128个底层系统，因此独立底层系统至多1536个。每条clean每tau四独立Gaussian观测，统计应按底层系统聚类。",'', '固定绝对噪声的逐家族结果：','|family|tau|n系统|gain vs noisy|harm率|D/zero|clean RMS中位|','|---|---:|---:|---:|---:|---:|---:|']
 for r in sorted(z,key=lambda a:(a['family'],float(a['tau']))):line.append(f"|{r['family']}|{r['tau']}|{r['n_system_parent']}|{float(r['mean_gain']):.3g}|{float(r['harm_rate']):.3g}|{float(r['BASE20_over_ZERO']):.3g}|{float(r['median_clean_rms']):.3g}|")
 line+=['','上述 gain 只对含噪输入比较；零信号基线是幅值诊断，近零clean的比值不能代替绝对风险。简单基线为固定230Hz四阶零相位Butterworth，未用确认集调参。DSM0训练历史不同，只作描述。',f"MDOF固定假设传感增益 {cal['sensor_gains']}，以DEV参考中位RMS定义、CONFIRM冻结；这不是物理SI标定。原native小幅值和校准版分别报告，不能由native高gain推断机制恢复。",'', '独立的固定目标SNR协议（tau_i必须在[.003,1]，不裁边、不替换原固定tau结果）：','|family|目标SNR dB|n父|平均gain|harm率|D/zero|','|---|---:|---:|---:|---:|---:|']
 for fam in sorted(set(r['family'] for r in snr)):
  for target in (0,10,20):
   q=[r for r in snr if r['family']==fam and int(r['SNR_target_dB'])==target];by={}
   for v in q:by.setdefault(v['system_parent_id'],[]).append(v)
   if q:
    gain=np.array([np.mean([float(v['gain_noisy']) for v in vv]) for vv in by.values()]);line.append(f"|{fam}|{target}|{len(by)}|{gain.mean():.3g}|{np.mean(gain<0):.3g}|{np.mean([float(v['D_MSE']) for v in q])/np.mean([float(v['ZERO_MSE']) for v in q]):.3g}|")
 line+=['',f'固定SNR合格观测行数 {len(snr)}；不合格tau_i未裁剪，数量见 `MATCHED_SNR_STATUS.json` 与控制脚本。与固定绝对噪声协议是不同的问题，不挑更有利者。','',f'多步子集仅完成 {len(post)//4}/384 个预锁定观测；路径硬上限120万样本步在第293个观测前触发，保留292个健康端点。不同家族完成数不均，不能作完整跨家族排名；见 `POSTERIOR_PARTIAL_STATUS.json`。这些结果仅是冻结错设先验下的点估计。','', '结构谱、包络、尾段见 `STRUCTURE_FIDELITY.csv`。旧占位 `WEAK_COMPONENT_PRESERVATION.csv` 不作证据；其后已从同一生成随机流逐值重建弱分量，并与新clean逐值核对，实际投影结果见 `WEAK_COMPONENT_PRESERVATION_VERIFIED.csv`。近简并或病态设计需按条件数限制解释。', '', '科学结论：PARTIAL。全部生成器的高精度QC、确认集路径完整覆盖和实测噪声验证尚未完成，不具备强泛化或clean后验校准结论。']
 line+=['','已完成路径的描述性配对风险（每格父数可能不同，不作缺失家族排名）：','|family|tau|n观测|一步D MSE|终点D均值 MSE|','|---|---:|---:|---:|---:|']
 for fam in sorted(set(r['family'] for r in post)):
  for tau in (.05,.1):
   one=[float(r['MSE']) for r in post if r['family']==fam and abs(float(r['tau'])-tau)<1e-9 and r['method']=='ONE_STEP_D'];term=[float(r['MSE']) for r in post if r['family']==fam and abs(float(r['tau'])-tau)<1e-9 and r['method']=='TERMINAL_D_MEAN']
   if one:line.append(f'|{fam}|{tau}|{len(one)}|{np.mean(one):.4g}|{np.mean(term):.4g}|')
 if (D/'WEAK_COMPONENT_PRESERVATION_VERIFIED.csv').exists():
  weak=tab('WEAK_COMPONENT_PRESERVATION_VERIFIED.csv');line+=['','弱项已知模板投影（仅设计条件数<1e5的确认集样本；系数真值为1）：','|tau|method|n|估计系数绝对误差均值|','|---:|---|---:|---:|']
  for tau in TAUS:
   for method in ('NOISY','BASE20_D'):
    ww=[float(r['weak_projection_abs_error']) for r in weak if r['split']=='CONFIRM' and abs(float(r['tau'])-tau)<1e-9 and r['method']==method and r['weak_projection_abs_error']]
    if ww:line.append(f'|{tau}|{method}|{len(ww)}|{np.mean(ww):.4g}|')
 (D/'GENERALIZATION_V2_REPORT.md').write_text('\n'.join(line)+'\n',encoding='utf8');(D/'DECISION.md').write_text('# 决策\n\nPARTIAL / UNRESOLVED。保留冻结模型已测结果；在完成匹配SNR与弱成分真值对照之前，不以高noisy gain判定机械信息恢复，不启动新训练。\n',encoding='utf8');(D/'README.md').write_text('# V2 OOD保真审计\n\n仅本目录可写，历史模型只读。阶段入口 `run.py --stage <stage> --resume`，状态见 `STATUS.json`。\n',encoding='utf8');(D/'REPRODUCE.md').write_text('# 复现\n\n在工程根目录用固定解释器执行 `experiments\\hammer_ood_fidelity_qc_v2\\run.py --stage all --resume`；DONE资产哈希校验后跳过。\n',encoding='utf8');status('report','DONE',['GENERALIZATION_V2_REPORT.md','DECISION.md','README.md','REPRODUCE.md']);return 'PARTIAL'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=STAGES+('all',),default='all');ap.add_argument('--resume',action='store_true');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args();plan=STAGES if a.stage=='all' else (a.stage,)
 if a.dry_run:print({'plan':plan,'status':get('STATUS.json') if (D/'STATUS.json').exists() else None});return
 for st in plan:
  if st!='audit':check();q=get('STATUS.json')[st]
  else:q={'state':'PENDING'}
  if q['state']=='DONE':
   assert all(B.sha(D/p)==h for p,h in q['assets'].items())
   if a.resume:print(st,'CACHED');continue
   raise RuntimeError('already DONE; use --resume')
  t=time.perf_counter()
  try:print(st,globals()[st](),flush=True);event(st,'DONE',time.perf_counter()-t)
  except Exception as e:event(st,'FAILED',{'error':repr(e),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
