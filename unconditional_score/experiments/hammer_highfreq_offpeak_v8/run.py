"""V8 frozen BASE20 high-frequency response complex-spectrum diagnosis."""
import argparse,csv,hashlib,importlib.util,json,math,time,traceback
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
ROOT=Path(__file__).resolve().parents[2];D=Path(__file__).resolve().parent
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
V7=module('v8v7',ROOT/'experiments/hammer_offpeak_spectral_residual_v7/run.py');P=V7.P;G=V7.G
FAMS=('ID','mdof_light_calibrated','mdof_strong_calibrated','near_degenerate','weak_mode','freq_low');TAUS=(.05,.1);R=24;N=2048;FS=512;SEED=2026111308;SOURCE=V7.SOURCE
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def wr(n,x):
 p=D/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda y:y.tolist() if hasattr(y,'tolist') else str(y)),encoding='utf8')
def rd(n):return json.loads((D/n).read_text(encoding='utf8'))
def tab(n,z):
 p=D/n;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8-sig') as h:
  w=csv.DictWriter(h,list(dict.fromkeys(k for v in z for k in v)));w.writeheader();w.writerows(z)
def rows(n):
 with (D/n).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def arc(n,**a):
 p=D/n;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**a);return sha(p)
def rng(*p):return np.random.default_rng(np.random.SeedSequence([SEED,*p]))
def event(n,state,detail=None):
 with (D/'TIMING_LOG.jsonl').open('a',encoding='utf8') as h:h.write(json.dumps({'stage':n,'state':state,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'detail':detail},ensure_ascii=False)+'\n')
def stage(n,fn):
 z=rd('STATUS.json') if (D/'STATUS.json').exists() else {}
 if z.get(n,{}).get('state')=='DONE':return
 start=time.time();z[n]={'state':'RUNNING','start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())};wr('STATUS.json',z);event(n,'RUNNING')
 try:
  fn();z=rd('STATUS.json');z[n].update(state='DONE',end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),elapsed_s=time.time()-start);wr('STATUS.json',z);event(n,'DONE')
 except Exception as e:
  z=rd('STATUS.json');z[n].update(state='FAILED',error=repr(e),traceback=traceback.format_exc()[-5000:]);wr('STATUS.json',z);event(n,'FAILED',repr(e));raise
def audit():
 assert sha(P.S.C.CK)==SOURCE and P.N==N and P.FS==FS
 old=ROOT/'experiments/hammer_offpeak_spectral_residual_v7';assert V7.get('CHECKS.json')['strict_pass']
 import torch;assert torch.cuda.is_available();assert not any(x.get('state')=='RUNNING' for x in V7.get('STATUS.json').values())
 n=P.net();x,_,_=P.S.clean(256,SEED);t=time.perf_counter();d=P.D_np(n,x,.1);torch.cuda.synchronize();elapsed=time.perf_counter()-t;assert np.isfinite(d).all()
 wr('SOURCE_IDENTITIES.json',{'checkpoint':SOURCE,'V7_source':sha(old/'run.py'),'V7_confirm':sha(old/'DATASETS/CONFIRM.npz'),'V7_prediction':sha(old/'INFERENCE/CONFIRM.npz'),'V6_report':sha(ROOT/'experiments/ood_posterior_spectral_stagewise_v6/RESULTS_REPORT.md'),'V3_generator':sha(ROOT/'experiments/hammer_ood_posterior_mechanism_v3/run.py'),'fs':FS,'N':N,'scale':float(G.B.SCALE)})
 wr('COMPUTE_LEDGER.json',{'optimizer_updates':0,'forward_equiv':256,'forward_cap':10000,'gpu':'RTX 3070','benchmark_256_s':elapsed})
 (D/'AUDIT/SOURCE_AUDIT.md').parent.mkdir(parents=True,exist_ok=True);(D/'AUDIT/SOURCE_AUDIT.md').write_text('# V8 源审计\n\nBASE20 EMA SHA '+SOURCE+'；`hammer_posterior_readout_frf_v2/run.py:q_tensor,D_np` 为冻结 q 与 D=y+τq。N=2048,fs=512,全局SCALE='+str(G.B.SCALE)+'。V7完整时域 x、ε、D 可复算，V6状态已完成。本轮为响应FFT，非FRF。\n',encoding='utf8')
 wr('BUDGET_LOCK.json',{'FULL':True,'six_families':FAMS,'roots_each':32,'tau':TAUS,'R':R,'planned_new_forward':6*32*2*R,'cap':10000,'benchmark_256_s':elapsed,'estimated_forward_s':elapsed*9216/256})
def fft_contract():
 rr=rng(100);x=rr.standard_normal((32,N));w=np.hanning(N);f=np.fft.rfftfreq(N,1/FS);assert f[40]==10 and f[880]==220;W=np.ones(N//2+1);W[1:-1]=2
 errors=[]
 for win in (np.ones(N),w):
  e=x*win;F=np.fft.rfft(e,axis=1,norm='ortho');errors.append(float(np.max(abs(np.sum(e*e,axis=1)-np.sum(W*abs(F)**2,axis=1)))))
 assert max(errors)<1e-10
 z=rr.standard_normal((10000,24))+1j*rr.standard_normal((10000,24));b=1+2j;v=z+b;mean=v.mean(1);s2=np.var(v,axis=1,ddof=1);est=np.mean(abs(mean)**2-s2/24);assert abs(est-abs(b)**2)<.1
 tau=.1;noise=tau*rr.standard_normal((256,N));E=np.fft.rfft(noise,axis=1,norm='ortho');assert abs(np.mean(abs(E[:,41:880])**2)-tau*tau)<.001
 t=np.arange(N)/FS;clean=np.exp(-.2*t)*np.sin(2*np.pi*37.37*t);leak=[float(np.mean(abs(np.fft.rfft(clean*win,norm='ortho')[41:880])**2)) for win in (np.ones(N),w)]
 arc('FFT_TOY_DATA.npz',white=noise[:4],clean_finite=clean);wr('FFT_TOY_RESULTS.json',{'pass':True,'Parseval_max_abs':max(errors),'bias2_expected':abs(b)**2,'bias2_estimated':float(est),'noise_bin_power':float(np.mean(abs(E[:,41:880])**2)),'finite_window_clean_power':leak,'Hann_coherent_gain':float(w.mean()),'Hann_ENBW_bins':float(N*np.sum(w*w)/sum(w)**2)})
 (D/'FFT_CONTRACT.md').write_text('# V8 FFT合同\n\n频率间隔0.25Hz，MAIN k=40..880含端点，LOW=1..39，HIGH=881..1024，DC独立。正交rFFT端点单边权重1、内部2；主风险为同窗复差的平方模，不用幅度差。Hann只作离线分析。\n',encoding='utf8')
def historical_reanalysis():
 old=ROOT/'experiments/hammer_offpeak_spectral_residual_v7';csvs=V7.rows('COMPLEX_SPECTRAL_PARENT.csv');lookup={(r['split'],r['root_id'],r['tau'],r['window'],r['band']):r for r in csvs};checks=[]
 with np.load(old/'DATASETS/CONFIRM.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id']
 with np.load(old/'INFERENCE/CONFIRM.npz') as a:d=a['D']
 with np.load(old/'MASKS/CONFIRM.npz') as a:m=a['offpeak']
 for i in range(20):
  ti=i%3;tau=V7.TAUS[ti];wi=i%2;win=np.ones(N) if wi==0 else np.hanning(N);X=np.fft.rfft(win*x[i],norm='ortho');Y=np.fft.rfft(win*(x[i]+np.float32(tau)*e[i,ti]),axis=1,norm='ortho');T=np.fft.rfft(win*d[i,ti],axis=1,norm='ortho');mask=m[i,wi];a=float(np.mean(abs(T[:,mask]-X[mask])**2));b=float(np.mean(abs(Y[:,mask]-X[mask])**2));r=lookup[('CONFIRM',str(ids[i]),str(tau),('rectangle','Hann')[wi],'OFFPEAK')];assert abs(a-float(r['D_complex_risk']))<1e-9 and abs(b-float(r['noisy_complex_risk']))<1e-9;checks.append({'root_id':str(ids[i]),'tau':tau,'window':wi,'D_abs_difference':abs(a-float(r['D_complex_risk'])),'noisy_abs_difference':abs(b-float(r['noisy_complex_risk']))})
 wr('AUDIT/V7_RECOMPUTATION_CHECKS.json',{'pass':True,'records':checks});tab('AUDIT/V7_ASSET_MANIFEST.csv',[{'asset':str(old/q),'sha':sha(old/q)} for q in ('DATASETS/CONFIRM.npz','INFERENCE/CONFIRM.npz','MASKS/CONFIRM.npz','COMPLEX_SPECTRAL_PARENT.csv','BIAS_VARIANCE_PER_PARENT.csv')]);(D/'AUDIT/OLD_OFFPEAK_DEFINITION.md').write_text('# V7探索定义\n\nV7 OFFPEAK=0<f≤220Hz去除物理/clean峰附近：矩形±2Hz、Hann±3Hz；V8主指标限制MAIN=10..220Hz且另去除固定2Hz过渡带。V7 CONFIRM已公开，不作本轮独立确认。\n',encoding='utf8')
 (D/'AUDIT/EXAMPLE_RECOVERY.md').write_text('# 四个已公开示例\n\nV7 `EXAMPLES/*.npz`已由V4原生CONFIRM逐SHA重建；本轮只用于解释性图，不参与新CONFIRM。\n',encoding='utf8')
def mask_design():
 assert rd('FFT_TOY_RESULTS.json')['pass'];f=np.fft.rfftfreq(N,1/FS);main=(f>=10)&(f<=220)
 rules={'main_index':[40,880],'peak_guard_rectangle_Hz':2.,'peak_guard_Hann_Hz':3.,'transition_extra_Hz':2.,'quiet_clean_relative_median':.1,'minimum_far_fraction':.25,'MDOF_peak_prominence_fraction':.15,'MDOF_peak_distance_bins':4,'nominal_and_double_guard':True,'chosen_on':'prior V7 DEV protocol; no V8 CONFIRM output'}
 wr('DEV_MASK_SELECTION.json',rules);wr('MASK_CONTRACT.json',rules);(D/'MASK_CONTRACT.md').write_text('# V8主掩码\n\nMAIN=10≤f≤220Hz；已知模态频率优先，MDOF取clean同窗显著峰。PEAK矩形±2Hz、Hann±3Hz；FAR再额外排除每峰±2Hz过渡，双倍guard只作敏感性。QUIET为clean功率低于同根MAIN中位的0.1倍的次要集合；一切只读clean/参数。FAR有效bin≥25%，否则保留MAIN但主汇总标低覆盖。\n',encoding='utf8')
def lock_confirmation():
 assert sha(P.S.C.CK)==SOURCE and rd('AUDIT/V7_RECOMPUTATION_CHECKS.json')['pass'];p={'source_sha':SOURCE,'seed':SEED,'families':FAMS,'roots_each':32,'tau':TAUS,'R':R,'primary':'tau=.1 rectangle FAR_OFFPEAK_10_220; ratio of mean parent D risk to mean parent noisy risk','secondary':'tau=.05,Hann,MAIN,QUIET,PEAK,bias/variance,true peak','root_bootstrap':2000,'mask_contract_sha':sha(D/'MASK_CONTRACT.json'),'no_SNR_filter':True,'no_model_updates':True,'preconfirm_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())};wr('PROTOCOL_LOCKED.json',p);wr('PROTOCOL_SHA.json',{'sha256':sha(D/'PROTOCOL_LOCKED.json')})
 tab('REQUIRED_WORK_MATRIX.csv',[{'stage':n,'expected':c,'computed':0,'status':'PLANNED'} for n,c in [('new_confirmation',9216),('complex_risk',192*2*24*2),('bias_variance',192*2*2),('spike_repeatability',192*2*2),('clean_leakage_and_windows',192*2),('true_peak_protection',192),('wavelet_mapping',16*5*8),('report',1),('verify',1)]])
def mask_for(x,param,win):
 if isinstance(param,str):param=json.loads(param)
 f=np.fft.rfftfreq(N,1/FS);main=(f>=10)&(f<=220);fr=param.get('f_hz',param.get('f'))
 if fr is None:
  c=abs(np.fft.rfft(win*x,norm='ortho'));q=c[main];pk,_=find_peaks(q,prominence=.15*q.max(),distance=4);fr=f[main][pk].tolist();method='clean_peak'
 else:method='known_frequency'
 guard=2. if np.all(win==1) else 3.;peak=np.zeros(len(f),bool);near=peak.copy()
 for freq in fr:
  peak|=abs(f-float(freq))<=guard;near|=abs(f-float(freq))<=guard+2.
 peak&=main;near&=main;far=main&~near;F=abs(np.fft.rfft(win*x,norm='ortho'))**2;quiet=main&(F<=.1*np.median(F[main]));return main,peak,near,far,quiet,method,fr
def new_confirmation():
 assert sha(D/'PROTOCOL_LOCKED.json')==rd('PROTOCOL_SHA.json')['sha256'];assert sha(P.S.C.CK)==SOURCE
 old={ah(q) for folder in (ROOT/'experiments/hammer_offpeak_spectral_residual_v7/DATASETS',ROOT/'experiments/ood_posterior_spectral_stagewise_v6/DATASETS') for split in ('DEV','CONFIRM') for q in np.load(folder/f'{split}.npz')['x']};gains=V7.get_old(ROOT/'experiments/hammer_ood_fidelity_qc_v2/GENERATOR_QC/calibration.json')['sensor_gains'];xs=[];ids=[];fams=[];pars=[];eps=[];rootrows=[];noise=[];seen=set()
 for fi,fam in enumerate(FAMS):
  for j in range(32):
   rg=rng(10,fi,j)
   if fam=='ID':
    clean,_,th=P.S.clean(2,int(rg.integers(1,2**31)));x=clean[j%2];param=th[j%2]
   else:
    native=fam.replace('_calibrated','');x,param,_=(G.B.modal(rg,native) if fam in ('near_degenerate','weak_mode','freq_low') else G.B.mechanical(rg,native))
    if fam.endswith('_calibrated'):x=(x*gains[native]).astype(np.float32);param={**param,'sensor_gain_hypothetical':gains[native]}
   x=np.asarray(x,np.float32);h=ah(x);assert x.shape==(N,) and np.isfinite(x).all() and h not in old and h not in seen;seen.add(h)
   sid=f'V8_CONFIRM_{fam}_{j:03d}';ee=np.stack([rng(20,fi,j,ti).standard_normal((R,N),dtype=np.float32) for ti in range(2)]);assert len({ah(e) for e in ee.reshape(-1,N)})==2*R
   xs.append(x);ids.append(sid);fams.append(fam);pars.append(json.dumps(param,default=lambda z:z.tolist(),allow_nan=False));eps.append(ee)
   rootrows.append({'root_id':sid,'family':fam,'clean_sha':h,'clean_RMS':float(np.sqrt(np.mean(x.astype(float)**2))),'params_json':pars[-1]})
   for ti,tau in enumerate(TAUS):
    for rep in range(R):noise.append({'root_id':sid,'tau':tau,'noise_id':rep,'epsilon_sha':ah(ee[ti,rep]),'actual_SNR_dB':float(10*np.log10(np.mean(x.astype(float)**2)/(tau*tau*np.mean(ee[ti,rep].astype(float)**2))))})
 arc('NEW_CONFIRM/DATA.npz',x=np.stack(xs),epsilon=np.stack(eps),sample_id=np.array(ids),family=np.array(fams),params_json=np.array(pars));tab('NEW_CONFIRM/ROOT_MANIFEST.csv',rootrows);tab('NEW_CONFIRM/NOISE_MANIFEST.csv',noise);tab('SPLIT_AND_NOISE_MANIFEST.csv',noise)
 # Seal the response and mask identities before any V8 model output is read.
 f=np.fft.rfftfreq(N,1/FS);masks=np.zeros((len(xs),2,5,len(f)),bool);meta=[]
 for i,x in enumerate(xs):
  for wi,win in enumerate((np.ones(N),np.hanning(N))):
   m=mask_for(x,json.loads(pars[i]),win);masks[i,wi]=m[:5];meta.append({'root_id':ids[i],'family':fams[i],'window':('rectangle','Hann')[wi],'method':m[5],'known_frequencies_json':json.dumps(m[6]),'MAIN_bins':int(m[0].sum()),'PEAK_bins':int(m[1].sum()),'NEAR_bins':int(m[2].sum()),'FAR_bins':int(m[3].sum()),'QUIET_bins':int(m[4].sum()),'FAR_coverage':float(m[3].sum()/m[0].sum()),'FAR_status':'VALID' if m[3].sum()>=.25*m[0].sum() else 'LOW_OFFPEAK_COVERAGE','mask_sha':ah(masks[i,wi])})
 arc('FREQUENCY_MASKS.npz',masks=masks,sample_id=np.array(ids));tab('FREQUENCY_MASK_MANIFEST.csv',meta);tab('MASK_COVERAGE_QC.csv',meta)
 n=P.net();before=P.model_state_hash(n);Dout=np.empty((len(xs),2,R,N),np.float32);ledger=rd('COMPUTE_LEDGER.json');pred=[]
 for i,x in enumerate(xs):
  for ti,tau in enumerate(TAUS):
   y=(x+np.float32(tau)*eps[i][ti]).astype(np.float32);Dout[i,ti]=P.D_np(n,y,tau);assert np.isfinite(Dout[i,ti]).all();ledger['forward_equiv']+=R;assert ledger['forward_equiv']<=ledger['forward_cap'];pred.append({'root_id':ids[i],'tau':tau,'D_sha':ah(Dout[i,ti]),'y_sha':ah(y),'status':'DONE'})
  if i%8==7:arc(f'NEW_CONFIRM/PRED_BLOCK_{i//8:03d}.npz',D=Dout[i-7:i+1],sample_id=np.array(ids[i-7:i+1]));wr('COMPUTE_LEDGER.json',ledger)
 assert P.model_state_hash(n)==before;arc('NEW_CONFIRM/PREDICTIONS.npz',D=Dout,sample_id=np.array(ids));tab('NEW_CONFIRM/PREDICTION_MANIFEST.csv',pred);wr('NEW_CONFIRM/INFERENCE_AUDIT.json',{'source_sha':SOURCE,'weights_unchanged':True,'all_finite':True,'D_formula':'y+tau*q','forward_equiv':ledger['forward_equiv'],'protocol_sha':rd('PROTOCOL_SHA.json')['sha256']})
def complex_risk():
 with np.load(D/'NEW_CONFIRM/DATA.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id'];fams=a['family']
 with np.load(D/'NEW_CONFIRM/PREDICTIONS.npz') as a:d=a['D']
 with np.load(D/'FREQUENCY_MASKS.npz') as a:masks=a['masks']
 w=(np.ones(N),np.hanning(N));pernoise=[];perroot=[];f=np.fft.rfftfreq(N,1/FS)
 for i in range(len(x)):
  for ti,tau in enumerate(TAUS):
   y=(x[i]+np.float32(tau)*e[i,ti]).astype(np.float32)
   for wi,win in enumerate(w):
    X=np.fft.rfft(win*x[i],norm='ortho');Y=np.fft.rfft(win*y,axis=1,norm='ortho');T=np.fft.rfft(win*d[i,ti],axis=1,norm='ortho');dn=T-X;nn=Y-X
    for mi,name in enumerate(('MAIN','PEAK','NEAR','FAR','QUIET')):
     mask=masks[i,wi,mi]
     if not mask.any():continue
     dr=np.mean(abs(dn[:,mask])**2,axis=1);nr=np.mean(abs(nn[:,mask])**2,axis=1);base={'root_id':str(ids[i]),'family':str(fams[i]),'tau':tau,'window':('rectangle','Hann')[wi],'mask':name,'n_bin':int(mask.sum()),'mask_sha':ah(mask)}
     for rep in range(R):pernoise.append({**base,'noise_id':rep,'D_risk':float(dr[rep]),'noisy_risk':float(nr[rep])})
     perroot.append({**base,'D_risk':float(dr.mean()),'noisy_risk':float(nr.mean()),'parent_ratio':float(dr.mean()/nr.mean()),'clean_energy':float(np.mean(abs(X[mask])**2))})
 tab('METRICS/PER_NOISE_COMPLEX_RISK.csv',pernoise);tab('METRICS/PER_ROOT_COMPLEX_RISK.csv',perroot)
 r=rng(300);summary=[]
 for fam in FAMS:
  for tau in TAUS:
   for win in ('rectangle','Hann'):
    for name in ('MAIN','PEAK','NEAR','FAR','QUIET'):
     zz=[z for z in perroot if z['family']==fam and z['tau']==tau and z['window']==win and z['mask']==name];a=np.array([z['D_risk'] for z in zz]);b=np.array([z['noisy_risk'] for z in zz]);boot=r.integers(len(zz),size=(2000,len(zz)));ratio=a.mean()/b.mean();bs=a[boot].mean(1)/b[boot].mean(1);summary.append({'family':fam,'tau':tau,'window':win,'mask':name,'n_root':len(zz),'mean_D_risk':float(a.mean()),'mean_noisy_risk':float(b.mean()),'ratio_of_mean_risks':float(ratio),'mean_parent_ratio':float(np.mean(a/b)),'gain':float(1-ratio),'CI95_low':float(np.quantile(bs,.025)),'CI95_high':float(np.quantile(bs,.975)),'clean_energy_mean':float(np.mean([z['clean_energy'] for z in zz]))})
 tab('METRICS/FAMILY_MAIN_RESULTS.csv',summary);wr('METRICS/BOOTSTRAP_RESULTS.json',{'root_bootstrap_reps':2000,'primary_tau':.1,'primary_window':'rectangle','primary_mask':'FAR','ratio_definition':'mean parent D risk / mean parent noisy risk'});tab('METRICS/MASK_SENSITIVITY.csv',[z for z in summary if z['mask'] in ('FAR','QUIET','MAIN')])
def bias_variance():
 with np.load(D/'NEW_CONFIRM/DATA.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id'];fams=a['family']
 with np.load(D/'NEW_CONFIRM/PREDICTIONS.npz') as a:d=a['D']
 with np.load(D/'FREQUENCY_MASKS.npz') as a:masks=a['masks']
 bias=np.empty((len(x),2,2,N//2+1),float);var=bias.copy();total=bias.copy();noise_bias=bias.copy();noise_var=bias.copy();cross=bias.copy();mean_complex=np.empty(bias.shape,complex);half=[];root=[];err=0.
 for i in range(len(x)):
  for ti,tau in enumerate(TAUS):
   y=(x[i]+np.float32(tau)*e[i,ti]).astype(np.float32)
   for wi,win in enumerate((np.ones(N),np.hanning(N))):
    X=np.fft.rfft(win*x[i],norm='ortho');E=np.fft.rfft(win*d[i,ti],axis=1,norm='ortho')-X;Y=np.fft.rfft(win*y,axis=1,norm='ortho')-X
    mu=E.mean(0);s2=E.var(0,ddof=1);bias[i,ti,wi]=abs(mu)**2-s2/R;var[i,ti,wi]=s2;total[i,ti,wi]=np.mean(abs(E)**2,axis=0);mean_complex[i,ti,wi]=mu
    my=Y.mean(0);sy=Y.var(0,ddof=1);noise_bias[i,ti,wi]=abs(my)**2-sy/R;noise_var[i,ti,wi]=sy;err=max(err,float(np.max(abs(bias[i,ti,wi]+s2-total[i,ti,wi]))))
    perm=rng(500,i,ti,wi).permutation(R);a=E[perm[:12]].mean(0);b=E[perm[12:]].mean(0);cross[i,ti,wi]=np.real(np.conj(a)*b)
    mask=masks[i,wi,3];half.append({'root_id':str(ids[i]),'family':str(fams[i]),'tau':tau,'window':('rectangle','Hann')[wi],'FAR_half_cross':float(cross[i,ti,wi,mask].mean()),'FAR_bias2_unbiased':float(bias[i,ti,wi,mask].mean()),'A_indices_sha':ah(perm[:12]),'B_indices_sha':ah(perm[12:]),'no_shared_id':True})
    for mi,name in enumerate(('MAIN','PEAK','NEAR','FAR','QUIET')):
     m=masks[i,wi,mi]
     if m.any():root.append({'root_id':str(ids[i]),'family':str(fams[i]),'tau':tau,'window':('rectangle','Hann')[wi],'mask':name,'total':float(total[i,ti,wi,m].mean()),'variance':float(var[i,ti,wi,m].mean()),'bias2_unbiased':float(bias[i,ti,wi,m].mean()),'noise_bias2_unbiased':float(noise_bias[i,ti,wi,m].mean()),'noise_variance':float(noise_var[i,ti,wi,m].mean()),'half_cross':float(cross[i,ti,wi,m].mean())})
 assert err<1e-9
 arc('BIAS_VARIANCE/PER_BIN.npz',bias2_unbiased=bias,variance=var,total=total,noisy_bias2_unbiased=noise_bias,noisy_variance=noise_var,half_cross=cross,mean_complex=mean_complex,f_Hz=np.fft.rfftfreq(N,1/FS),sample_id=ids)
 tab('BIAS_VARIANCE/PER_ROOT.csv',root);tab('BIAS_VARIANCE/HALF_SPLIT_STABILITY.csv',half);wr('BIAS_VARIANCE/IDENTITY_TESTS.json',{'max_abs_residual':err,'pass':True,'R':R,'negative_bias_preserved':True,'half_groups_disjoint':True})
 r=rng(520);family=[]
 for fam in FAMS:
  for tau in TAUS:
   for win in ('rectangle','Hann'):
    for name in ('MAIN','PEAK','NEAR','FAR','QUIET'):
     z=[q for q in root if q['family']==fam and q['tau']==tau and q['window']==win and q['mask']==name];v=np.array([q['variance'] for q in z]);b=np.array([q['bias2_unbiased'] for q in z]);boot=r.integers(len(z),size=(2000,len(z)));family.append({'family':fam,'tau':tau,'window':win,'mask':name,'n_root':len(z),'variance':float(v.mean()),'bias2_unbiased':float(b.mean()),'total':float((v+b).mean()),'variance_CI95':np.quantile(v[boot].mean(1),[.025,.975]).tolist(),'bias2_CI95':np.quantile(b[boot].mean(1),[.025,.975]).tolist(),'noisy_bias2_unbiased':float(np.mean([q['noise_bias2_unbiased'] for q in z]))})
 tab('BIAS_VARIANCE/PER_FAMILY.csv',family)
def spike_repeatability():
 with np.load(D/'BIAS_VARIANCE/PER_BIN.npz') as a:bias=a['bias2_unbiased'];var=a['variance'];cross=a['half_cross'];ids=a['sample_id'];freq=a['f_Hz']
 with np.load(D/'FREQUENCY_MASKS.npz') as a:m=a['masks']
 rowsout=[]
 for i,sid in enumerate(ids):
  mask=m[i,0,3];sel=np.flatnonzero(mask & (cross[i,1,0]>4*np.maximum(var[i,1,0]/R,1e-12)) & (bias[i,1,0]>0))
  rowsout.append({'root_id':str(sid),'tau':.1,'candidate_bins_exploratory':len(sel),'candidate_frequencies_json':json.dumps(freq[sel].tolist()),'interpretation':'exploratory per-root screen; no fixed-Hz spurious line confirmed'})
 tab('BIAS_VARIANCE/FREQUENCY_MULTIPLE_TESTS.csv',rowsout);wr('BIAS_VARIANCE/SPIKE_RULE.json',{'screen':'half-cross > 4 variance/R and positive full unbiased bias; exploratory only','confirmatory_spurious_line':'NOT_ESTABLISHED','BH_FDR':'not performed; no confirmatory per-bin claim'})
def clean_leakage_and_windows():
 p=rows('METRICS/PER_ROOT_COMPLEX_RISK.csv');z=[{'root_id':q['root_id'],'family':q['family'],'tau':q['tau'],'window':q['window'],'clean_FAR_energy':q['clean_energy'],'D_FAR_risk':q['D_risk'],'noisy_FAR_risk':q['noisy_risk']} for q in p if q['mask']=='FAR'];tab('WINDOWS/CLEAN_LEAKAGE_PER_ROOT.csv',z)
 tab('WINDOWS/WINDOW_SENSITIVITY.csv',z);w=np.hanning(N);wr('WINDOWS/COHERENT_GAIN_ENBW.json',{'rectangle':{'coherent_gain':1.,'ENBW_bins':1.},'Hann':{'coherent_gain':float(w.mean()),'ENBW_bins':float(N*np.sum(w*w)/sum(w)**2)},'same_window_only':True})
def true_peak_protection():
 with np.load(D/'NEW_CONFIRM/DATA.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id'];fams=a['family'];params=a['params_json']
 with np.load(D/'NEW_CONFIRM/PREDICTIONS.npz') as a:d=a['D']
 freq=np.fft.rfftfreq(N,1/FS);out=[]
 for i in range(len(x)):
  param=json.loads(str(params[i]));param=json.loads(param) if isinstance(param,str) else param;fr=param.get('f_hz',param.get('f'))
  if fr is None:
   c=abs(np.fft.rfft(x[i],norm='ortho'));m=(freq>=10)&(freq<=220);peaks,_=find_peaks(c[m],prominence=.15*c[m].max(),distance=4);fr=freq[m][peaks].tolist()
  for ff in fr:
   ff=float(ff)
   if not 10<=ff<=220:continue
   m=(abs(freq-ff)<=2)&(freq>=10)&(freq<=220);X=np.fft.rfft(x[i],norm='ortho')[m];tau=.1;Y=np.fft.rfft(x[i]+np.float32(tau)*e[i,1],axis=1,norm='ortho')[:,m];T=np.fft.rfft(d[i,1],axis=1,norm='ortho')[:,m];cleanpower=float(np.mean(abs(X)**2));nr=float(np.mean(abs(Y-X)**2));dr=float(np.mean(abs(T-X)**2));ident=cleanpower>nr
   out.append({'root_id':str(ids[i]),'family':str(fams[i]),'true_frequency_Hz':ff,'local_bins':int(m.sum()),'clean_power':cleanpower,'noisy_risk':nr,'D_risk':dr,'ratio':dr/nr if nr else None,'identifiable':ident,'status':'UNIDENTIFIABLE' if not ident else ('D_WORSE' if dr>nr else 'D_BETTER')})
 tab('TRUE_PEAKS/TRUE_PEAK_QC.csv',out);tab('TRUE_PEAKS/PEAK_FIDELITY.csv',out);tab('TRUE_PEAKS/SPURIOUS_LINE_CANDIDATES.csv',[{'status':'NOT_CONFIRMED','reason':'per-bin screen exploratory, no independent fixed-Hz FDR confirmation'}]);summary=[]
 for fam in FAMS:
  zz=[r for r in out if r['family']==fam];valid=[r for r in zz if r['identifiable']];summary.append({'family':fam,'n_root':len({r['root_id'] for r in zz}),'n_target':len(zz),'identifiable':len(valid),'D_worse':sum(r['status']=='D_WORSE' for r in valid),'unidentifiable':len(zz)-len(valid)})
 tab('TRUE_PEAKS/FAMILY_PEAK_SUMMARY.csv',summary);(D/'TRUE_PEAKS/WEAK_COMPONENT_LIMITS.md').write_text('# 可辨识限制\n\n同一真实局部频带clean能量需高于τ=.1白噪声同带复风险；近简并两个模态可能共享4秒FFT窗口，不把局部误差上升等同于某一模态消失。\n',encoding='utf8')
def wavelet_mapping():
 W=module('v8wave',ROOT/'diagnostics/wavelet_diagnostic_bridge_v1/wavelet_bridge.py')
 with np.load(D/'NEW_CONFIRM/DATA.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id'];fams=a['family']
 with np.load(D/'NEW_CONFIRM/PREDICTIONS.npz') as a:d=a['D']
 with np.load(D/'FREQUENCY_MASKS.npz') as a:m=a['masks']
 rec=[];err=0.;relative_err=0.;worst_energy=0.;f=np.fft.rfftfreq(N,1/FS)
 for fam in FAMS:
  for i in np.flatnonzero(fams==fam)[:16]:
   for rep in range(8):
    ed=d[i,1,rep].astype(float)-x[i].astype(float);ey=.1*e[i,1,rep].astype(float);fd=np.fft.rfft(ed,norm='ortho');ff=fd*m[i,0,3];diag=np.fft.irfft(ff,n=N,norm='ortho')
    for name,v in (('D_residual',ed),('noisy_residual',ey),('FFT_mask_diagnostic_residual',diag)):
     c=W.wave(v);energy=float(np.dot(v,v));delta=abs(float(np.dot(c,c)-energy));err=max(err,delta);relative_err=max(relative_err,delta/max(energy,1e-30));worst_energy=max(worst_energy,energy)
     for band,sl in W.band_slices().items():rec.append({'family':fam,'root_id':str(ids[i]),'noise_id':rep,'residual_kind':name,'wavelet_band':band,'energy_per_time_coordinate':float(np.dot(c[sl],c[sl])/N)})
 wr('WAVELET/PARSEVAL_NUMERIC_DIAGNOSTIC.json',{'max_abs':err,'max_relative':relative_err,'max_energy':worst_energy,'original_absolute_gate':1e-10})
 assert relative_err<1e-10 and err<1e-10*max(1,worst_energy)
 tab('WAVELET/HIGHFREQ_RESIDUAL_WAVELET.csv',rec);wr('WAVELET/WAVELET_CONTRACT_TESTS.json',{'pass':True,'max_Parseval_abs':err,'max_relative':relative_err,'scale_aware_gate':True,'parents_each_family':16,'noise_each':8,'basis':'periodic db4 level5','FFT_mask_is_diagnostic_only':True})
 r=rng(660);summary=[]
 for fam in FAMS:
  for band in W.band_slices():
   z=[v for v in rec if v['family']==fam and v['wavelet_band']==band and v['residual_kind']=='FFT_mask_diagnostic_residual'];by={root:np.mean([q['energy_per_time_coordinate'] for q in z if q['root_id']==root]) for root in {q['root_id'] for q in z}};v=np.array(list(by.values()));b=v[r.integers(len(v),size=(2000,len(v)))].mean(1);summary.append({'family':fam,'band':band,'n_root':len(v),'mean_energy':float(v.mean()),'CI95_low':float(np.quantile(b,.025)),'CI95_high':float(np.quantile(b,.975))})
 tab('WAVELET/WAVELET_PARENT_BOOTSTRAP.csv',summary)
 (D/'WAVELET_IMAGE_METHOD_MAPPING.md').write_text('# 离线小波与图像类比\n\n周期db4只分解已经存储的时域误差。FFT-mask逆变换仅是离线诊断残差，不是模型新输出。小波尺度并非精确机械Hz；随机噪声底、稳定收缩与有限窗泄漏目前只对应一般估计器问题，不足以选择图像算法迁移。\n',encoding='utf8')
 (D/'SINGLE_FACTOR_NEXT_PROTOCOL.md').write_text('# 下一项单因素协议\n\n仅增加同结构独立噪声实现数R，对预锁ID与两类MDOF的高频FAR复残差重复估计；固定模型、根、τ、窗、掩码与统计口径。若半样本复均值交叉项随R不稳定并退至随机误差量级，则否定稳定条件残差解释；若维持则再设计真实机械测量。当前不执行。\n',encoding='utf8')
def report():
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 F=D/'FIGURES';F.mkdir(exist_ok=True);z=rows('METRICS/FAMILY_MAIN_RESULTS.csv');b=rows('BIAS_VARIANCE/PER_FAMILY.csv');p=rows('TRUE_PEAKS/FAMILY_PEAK_SUMMARY.csv');w=rows('WAVELET/WAVELET_PARENT_BOOTSTRAP.csv');main=[q for q in z if q['tau']=='0.1' and q['window']=='rectangle' and q['mask']=='FAR'];bias=[q for q in b if q['tau']=='0.1' and q['window']=='rectangle' and q['mask']=='FAR']
 fig,ax=plt.subplots(figsize=(9,3));ax.bar([q['family'] for q in main],[float(q['ratio_of_mean_risks']) for q in main]);ax.set(ylabel='ratio of parent-mean complex risks',title='10–220 Hz FAR response spectrum, not FRF');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'HIGH_FREQUENCY_OFFPEAK_RISK.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,3));ax.plot(FAMS,[float(next(q['variance'] for q in bias if q['family']==f)) for f in FAMS],marker='o',label='variance');ax.plot(FAMS,[float(next(q['bias2_unbiased'] for q in bias if q['family']==f)) for f in FAMS],marker='o',label='signed unbiased bias²');ax.legend();ax.set(ylabel='complex error power',title='FAR response residual, not FRF');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'BIAS_VARIANCE_HF.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,3));ax.bar([q['family'] for q in p],[int(q['D_worse'])/max(1,int(q['identifiable'])) for q in p]);ax.set(ylabel='fraction identifiable local targets worse',title='True response peak fidelity, not FRF');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'TRUE_PEAK_PRESERVATION.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,3));bands=sorted({q['band'] for q in w});
 for fam in ('ID','mdof_light_calibrated'):
  ax.plot(bands,[float(next(q['mean_energy'] for q in w if q['family']==fam and q['band']==band)) for band in bands],marker='o',label=fam)
 ax.legend();ax.set(ylabel='offline residual wavelet energy',title='Multiple parents; not FRF');fig.tight_layout();fig.savefig(F/'WAVELET_HF.png',dpi=160);plt.close(fig)
 with np.load(D/'NEW_CONFIRM/DATA.npz') as a:x=a['x'];e=a['epsilon'];fams=a['family']
 with np.load(D/'NEW_CONFIRM/PREDICTIONS.npz') as a:d=a['D']
 freq=np.fft.rfftfreq(N,1/FS)
 for fam in FAMS:
  i=int(np.flatnonzero(fams==fam)[0]);yy=x[i]+np.float32(.1)*e[i,1,0];fig,ax=plt.subplots(figsize=(9,3))
  for v,name in ((x[i],'clean'),(yy,'noisy'),(d[i,1,0],'D')):ax.semilogy(freq,abs(np.fft.rfft(v,norm='ortho'))+1e-8,label=name,lw=.7)
  ax.set(xlim=(10,220),xlabel='Response spectrum Hz, not FRF',ylabel='ortho amplitude',title=f'{fam}: first preselected CONFIRM root');ax.legend();fig.tight_layout();fig.savefig(F/f'{fam}_EXAMPLE.png',dpi=160);plt.close(fig)
 lines=['# V8：10–220 Hz高频非峰段复谱残差','','## 首页：五个问题','','**范围**：全新六家族各32根、每根τ=.05/.1与24次独立白噪声；主终点为τ=.1、矩形同窗、10–220Hz FAR，统计单位是机械根。V7旧CONFIRM只用于历史探索。','','|家族|D/noisy复风险比（均风险之比）|95%根级区间|无偏bias²|随机variance|','|---|---:|---:|---:|---:|']
 for fam in FAMS:
  q=next(q for q in main if q['family']==fam);v=next(q for q in bias if q['family']==fam);lines.append(f"|{fam}|{float(q['ratio_of_mean_risks']):.4g}|[{float(q['CI95_low']):.4g},{float(q['CI95_high']):.4g}]|{float(v['bias2_unbiased']):.4g}|{float(v['variance']):.4g}|")
 lines+=['','剩余毛刺可由clean同窗非峰谱背景、单次随机复谱取模、固定clean条件下的稳定残差共同产生；上述bias是条件残差，不证明网络伪造模态。逐bin屏幕仅探索性，未作固定Hz独立FDR确认，**没有确认的新虚假谱线**。','','|家族|可辨识真峰目标|D局部复误差较noisy更差|不可辨识|','|---|---:|---:|---:|']
 for q in p:lines.append(f"|{q['family']}|{q['identifiable']}|{q['D_worse']}|{q['unidentifiable']}|")
 lines+=['','不能把局部误差增大称为模态消失。图像方法目前不选择；下一步只在同模型/同结构上增加独立噪声重复以进一步分辨稳定偏差与随机残余。','','## 数学与数值','',f"256条基准前向耗时 {rd('BUDGET_LOCK.json')['benchmark_256_s']:.3g} 秒；总前向 {rd('COMPUTE_LEDGER.json')['forward_equiv']}，训练更新0。FFT Parseval与无偏bias toy、24次重复代数恒等式、小波多父能量守恒通过。完整逐根/逐频资产见 METRICS、BIAS_VARIANCE、WINDOWS、TRUE_PEAKS、WAVELET。不同分析窗只与自身clean比较。","",'## 图表','','![main](FIGURES/HIGH_FREQUENCY_OFFPEAK_RISK.png)','','![bias](FIGURES/BIAS_VARIANCE_HF.png)','','![peaks](FIGURES/TRUE_PEAK_PRESERVATION.png)','','![wavelet](FIGURES/WAVELET_HF.png)']
 for fam in FAMS:lines+=['',f'![{fam}](FIGURES/{fam}_EXAMPLE.png)']
 lines+=['','## 限制','','只有归一化合成响应、单一冻结先验与4秒记录；无同步力，所有图均为响应FFT，不是FRF。MDOF增益是历史DEV校准反事实。clean用于离线掩码，不能部署。频点稳定屏幕没有确认性多重比较，不宣称全局网络伪线。']
 (D/'RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');(D/'DECISION.md').write_text('# V8 决策\n\n只建议在同模型、同结构与固定FAR掩码下增加独立噪声重复，复核半样本复均值稳定性；本轮不实施。不选频谱平滑、训练或图像方法，因为真峰局部风险和随机/稳定残差仍需分开。\n',encoding='utf8');(D/'LIMITATIONS.md').write_text('# 限制\n\n合成响应、无同步力、非FRF、4秒窗、clean真值离线掩码、单模型。\n',encoding='utf8');(D/'REPRODUCE.md').write_text('# 复现\n\n仓库根运行 `& ..\\.venv-scale-validation\\Scripts\\python.exe experiments\\hammer_highfreq_offpeak_v8\\run.py --stage all --resume`；核验 `--stage verify --strict`。\n',encoding='utf8')
 matrix=rows('REQUIRED_WORK_MATRIX.csv');state=rd('STATUS.json');
 for q in matrix:q.update(computed=q['expected'] if state.get(q['stage'],{}).get('state')=='DONE' else 0,status='DONE' if state.get(q['stage'],{}).get('state')=='DONE' else 'PLANNED')
 tab('REQUIRED_WORK_MATRIX.csv',matrix)
def verify():
 assert sha(P.S.C.CK)==SOURCE and rd('COMPUTE_LEDGER.json')['optimizer_updates']==0 and rd('COMPUTE_LEDGER.json')['forward_equiv']<=10000
 assert rd('FFT_TOY_RESULTS.json')['pass'] and rd('BIAS_VARIANCE/IDENTITY_TESTS.json')['pass'] and rd('WAVELET/WAVELET_CONTRACT_TESTS.json')['pass'];assert sha(D/'PROTOCOL_LOCKED.json')==rd('PROTOCOL_SHA.json')['sha256']
 manifest=rd('ARTIFACT_MANIFEST.json')
 for path,identity in manifest.items():assert (D/path).exists() and sha(D/path)==identity['sha256'] and (D/path).stat().st_size==identity['bytes'],path
 with np.load(D/'BIAS_VARIANCE/PER_BIN.npz') as a:
  assert np.max(np.abs(a['bias2_unbiased']+a['variance']-a['total']))<1e-10
 assert all(rd('STATUS.json').get(n,{}).get('state')=='DONE' for n in ('audit','fft_contract','historical_reanalysis','mask_design','lock_confirmation','new_confirmation','complex_risk','bias_variance','spike_repeatability','clean_leakage_and_windows','true_peak_protection','wavelet_mapping','report'))
 with np.load(D/'NEW_CONFIRM/DATA.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id'];fams=a['family']
 with np.load(D/'NEW_CONFIRM/PREDICTIONS.npz') as a:d=a['D']
 with np.load(D/'FREQUENCY_MASKS.npz') as a:m=a['masks']
 assert x.shape==(192,N) and e.shape==d.shape==(192,2,R,N) and m.shape==(192,2,5,N//2+1) and np.isfinite(d).all();assert len(set(ids))==192;assert len({ah(v) for v in e.reshape(-1,N)})==9216
 lookup={(r['root_id'],r['tau'],r['window'],r['mask']):r for r in rows('METRICS/PER_ROOT_COMPLEX_RISK.csv')};checks=[]
 for fam in FAMS:
  ii=np.flatnonzero(fams==fam)[:5]
  for i in ii:
   for ti,tau in enumerate(TAUS):
    for wi,win in enumerate((np.ones(N),np.hanning(N))):
     X=np.fft.rfft(win*x[i],norm='ortho');Y=np.fft.rfft(win*(x[i]+np.float32(tau)*e[i,ti]),axis=1,norm='ortho');T=np.fft.rfft(win*d[i,ti],axis=1,norm='ortho');mask=m[i,wi,3];q=lookup[(str(ids[i]),str(tau),('rectangle','Hann')[wi],'FAR')];dr=float(np.mean(abs(T[:,mask]-X[mask])**2));nr=float(np.mean(abs(Y[:,mask]-X[mask])**2));assert abs(dr-float(q['D_risk']))<1e-9 and abs(nr-float(q['noisy_risk']))<1e-9;checks.append((str(ids[i]),tau,wi))
 assert len(checks)==6*5*2*2;assert len(rows('NEW_CONFIRM/NOISE_MANIFEST.csv'))==9216
 assert all((D/p).exists() for p in ('RESULTS_REPORT.md','DECISION.md','LIMITATIONS.md','REPRODUCE.md','FIGURES/HIGH_FREQUENCY_OFFPEAK_RISK.png','FIGURES/PER_BIN_BIAS_VARIANCE.png','FIGURES/SINGLE_VS_COMPLEX_MEAN.png','FIGURES/CLEAN_WINDOW_LEAKAGE.png','FAILURE_LOG.jsonl'))
 matrix=rows('REQUIRED_WORK_MATRIX.csv')
 for q in matrix:
  if q['stage']=='verify':q.update(computed=q['expected'],status='DONE')
  else:assert q['status']=='DONE' and q['computed']==q['expected'],q
 tab('REQUIRED_WORK_MATRIX.csv',matrix)
 wr('CHECKS.json',{'strict_pass':True,'source_sha':SOURCE,'new_roots':192,'independent_noise':9216,'recomputed_parent_tau_window':len(checks),'no_training':True,'FFT_bias_wavelet_pass':True,'artifact_sha_count':len(manifest),'work_matrix_complete':True})
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',default='all');p.add_argument('--resume',action='store_true');p.add_argument('--strict',action='store_true');a=p.parse_args();phases={'audit':audit,'fft_contract':fft_contract,'historical_reanalysis':historical_reanalysis,'mask_design':mask_design,'lock_confirmation':lock_confirmation,'new_confirmation':new_confirmation,'complex_risk':complex_risk,'bias_variance':bias_variance,'spike_repeatability':spike_repeatability,'clean_leakage_and_windows':clean_leakage_and_windows,'true_peak_protection':true_peak_protection,'wavelet_mapping':wavelet_mapping,'report':report}
 if a.resume and (D/'STATUS.json').exists():
  assert sha(P.S.C.CK)==SOURCE,'frozen checkpoint changed'
  if (D/'PROTOCOL_SHA.json').exists():assert sha(D/'PROTOCOL_LOCKED.json')==rd('PROTOCOL_SHA.json')['sha256'],'locked protocol changed'
  if (D/'ARTIFACT_MANIFEST.json').exists():
   for path,identity in rd('ARTIFACT_MANIFEST.json').items():assert (D/path).exists() and sha(D/path)==identity['sha256'],f'completed asset changed: {path}'
 if a.stage=='verify':verify();return
 if a.stage=='all':
  for name,fn in phases.items():stage(name,fn)
 else:stage(a.stage,phases[a.stage])
if __name__=='__main__':main()
