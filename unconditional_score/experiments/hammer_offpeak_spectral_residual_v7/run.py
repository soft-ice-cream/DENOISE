"""Frozen BASE20 one-step response-spectrum study. No training or posterior paths."""
import argparse,csv,hashlib,importlib.util,json,math,time,traceback
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
ROOT=Path(__file__).resolve().parents[2];D=Path(__file__).resolve().parent
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
P=module('v7posterior',ROOT/'experiments/hammer_posterior_readout_frf_v2/run.py')
G=module('v7generator',ROOT/'experiments/hammer_ood_posterior_mechanism_v3/run.py')
FAMS=('ID','freq_low','mdof_light_calibrated','mdof_strong_calibrated','near_degenerate','weak_mode');TAUS=(.01,.05,.1);N=2048;FS=512;R=24;SEED=2026111307
SOURCE='44c6f204afce1eff13d47df96be6abd530ddfbdfb92b04f567c76fc08e0d4ee7'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(n,x):
 p=D/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)),encoding='utf8')
def get(n):return json.loads((D/n).read_text(encoding='utf8'))
def table(n,rows):
 p=D/n;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf-8-sig') as h:
  w=csv.DictWriter(h,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def rows(n):
 with (D/n).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def save(n,**a):
 p=D/n;p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,**a);return sha(p)
def rng(*p):return np.random.default_rng(np.random.SeedSequence([SEED,*p]))
def stage(name,fn):
 z=get('STATUS.json') if (D/'STATUS.json').exists() else {}
 if z.get(name,{}).get('state')=='DONE':return
 t=time.time();z[name]={'state':'RUNNING','start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(t))};write('STATUS.json',z)
 try:
  fn();z=get('STATUS.json');z[name].update(state='DONE',elapsed_s=time.time()-t,end_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));write('STATUS.json',z)
 except Exception as e:
  z=get('STATUS.json');z[name].update(state='FAILED',error=repr(e),traceback=traceback.format_exc()[-5000:]);write('STATUS.json',z);raise
def audit():
 assert sha(P.S.C.CK)==SOURCE
 assert P.N==N and P.FS==FS and abs(float(G.B.SCALE)-.4650187711726629)<1e-9
 old=ROOT/'experiments/hammer_ood_controlled_fidelity_v4/low_snr_examples/snr_ge_0';ex=get_old(old/'metrics.json');pan=ROOT/'experiments/hammer_ood_controlled_fidelity_v4/DATASETS/CONFIRM_NATIVE.npz'
 assert pan.exists() and len(list(old.glob('*.png')))==24
 v6=ROOT/'experiments/ood_posterior_spectral_stagewise_v6/STATUS.json';assert get_old(v6)['report']['state']=='DONE'
 P.backend();n=P.net();x,_,_=P.S.clean(128,SEED);t=time.perf_counter();d=P.D_np(n,x,.1);import torch;torch.cuda.synchronize();seconds=time.perf_counter()-t
 assert np.isfinite(d).all() and P.model_state_hash(n)==P.S.C.EMA_SHA
 write('SOURCE_IDENTITIES.json',{'checkpoint':SOURCE,'V3_generator':sha(ROOT/'experiments/hammer_ood_posterior_mechanism_v3/run.py'),'V4_native_confirm':sha(pan),'old_examples_metrics':sha(old/'metrics.json'),'V6_status_at_start':get_old(v6)['report']['state'],'scale':float(G.B.SCALE),'fs':FS,'N':N,'old_example_count':len(ex['examples'])})
 write('BUDGET_LOCK.json',{'level':'FULL','families':FAMS,'DEV_each':16,'CONFIRM_each':48,'taus':TAUS,'independent_noise_R':R,'planned_forward':(16+48)*6*3*R+128+4,'forward_cap':30000,'benchmark_128_s':seconds,'estimated_forward_s':seconds*((16+48)*6*3*R)/128,'no_training':True})
 write('COMPUTE_LEDGER.json',{'optimizer_updates':0,'forward_equiv':128,'forward_cap':30000})
 write('DATASET_PLAN_LOCKED.json',{'seed':SEED,'generator':'V3 same six family laws, separate V7 streams','split_counts':{'DEV':16,'CONFIRM':48},'tau':TAUS,'R':R,'no_SNR_filter':True,'native_scale':float(G.B.SCALE)})
 (D/'SOURCE_AUDIT.md').write_text('# V7 来源审计\n\nBASE20 EMA SHA `'+SOURCE+'`；`hammer_posterior_readout_frf_v2/run.py` 的 `q_tensor` 与 `D_np` 执行冻结一步 Tweedie，`D=u+σq`。`N=2048,fs=512,SCALE='+str(G.B.SCALE)+'`。τ为白噪声标准差。原示例的PNG与源CONFIRM_NATIVE均存在，旧图只是已公开案例。V6报告阶段已DONE，无Python训练进程。\n',encoding='utf8')
def get_old(p):return json.loads(Path(p).read_text(encoding='utf8'))
def reconstruct_examples():
 old=ROOT/'experiments/hammer_ood_controlled_fidelity_v4/low_snr_examples/snr_ge_0';a=np.load(ROOT/'experiments/hammer_ood_controlled_fidelity_v4/DATASETS/CONFIRM_NATIVE.npz');ids=a['sample_id'];xx=a['x'];G.ROOT_SEED=2026111204;e=G.rng(20,2,1,0).standard_normal(xx.shape,dtype=np.float32);n=P.net();checks=[]
 for item in get_old(old/'metrics.json')['examples']:
  i=int(np.flatnonzero(ids==item['sample_id'])[0]);x=xx[i];y=(x+np.float32(.1)*e[i]).astype(np.float32);d=P.D_np(n,y[None],.1)[0]
  assert ah(x)==item['clean_sha'] and ah(y)==item['noisy_sha'] and ah(d)==item['denoised_sha']
  save(f"EXAMPLES/{item['family']}.npz",x=x,y=y,D=d,sample_id=item['sample_id'],tau=np.array(.1))
  checks.append({'family':item['family'],'sample_id':item['sample_id'],'exact_sha':True,'noisy_MSE':float(np.mean((y-x)**2)),'D_MSE':float(np.mean((d-x)**2)),'SNR_dB':float(10*np.log10(np.mean(x.astype(float)**2)/np.mean((y.astype(float)-x.astype(float))**2)))})
 write('EXAMPLE_REPRO_CHECKS.json',checks);(D/'EXAMPLE_RECOVERY.md').write_text('# 四个公开示例\n\n四个源数组已由 V4 原生 CONFIRM 和原噪声流逐值重建；clean/noisy/D SHA 与旧 `metrics.json` 全部一致。它们是公开的 SNR≥0 dB 展示，不参与新 CONFIRM 统计。\n',encoding='utf8')
 z=get('COMPUTE_LEDGER.json');z['forward_equiv']+=4;write('COMPUTE_LEDGER.json',z)
def math_toy():
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 (D/'TOY_FIGURES').mkdir(exist_ok=True)
 r=rng(300);noise=r.standard_normal((4096,N))*.1;fft=np.fft.rfft(noise,axis=1,norm='ortho');power=np.mean(abs(fft[:,1:-1])**2);assert abs(power-.01)<.00015
 one=abs(fft[0]);complexmean=abs(fft.mean(0));avgpow=np.mean(abs(fft)**2,axis=0)
 fig,ax=plt.subplots(figsize=(8,3));f=np.fft.rfftfreq(N,1/FS);ax.plot(f,one,label='one |E|',lw=.5);ax.plot(f,complexmean,label='|mean E|',lw=.5);ax.plot(f,np.sqrt(avgpow),label='sqrt(mean |E|²)',lw=.5);ax.legend();ax.set(xlabel='Hz',ylabel='ortho amplitude',title='White noise: response FFT, not FRF');fig.tight_layout();fig.savefig(D/'TOY_FIGURES/white_noise.png');plt.close(fig)
 t=np.arange(N)/FS;x=np.exp(-.25*t)*np.sin(2*np.pi*13.37*t);w=np.hanning(N);F=np.fft.rfft(x,norm='ortho');H=np.fft.rfft(x*w,norm='ortho');fig,ax=plt.subplots(figsize=(8,3));ax.semilogy(f,abs(F)+1e-10,label='rectangle');ax.semilogy(f,abs(H)+1e-10,label='Hann');ax.set(xlim=(0,40),xlabel='Hz',ylabel='response amplitude',title='Clean finite-window leakage, not FRF');ax.legend();fig.tight_layout();fig.savefig(D/'TOY_FIGURES/window_leakage.png');plt.close(fig)
 spectral=.002+.1*np.exp(-((f-23)/2)**2);x0=np.fft.irfft(np.fft.rfft(r.standard_normal((256,N)),axis=1,norm='ortho')*np.sqrt(spectral),n=N,axis=1,norm='ortho');y=x0+.1*r.standard_normal(x0.shape);gain=spectral/(spectral+.01);d=np.fft.irfft(np.fft.rfft(y,axis=1,norm='ortho')*gain,n=N,axis=1,norm='ortho');err=np.fft.rfft(d-x0,axis=1,norm='ortho');total=np.mean(abs(err)**2);meanbias=np.mean(abs(err.mean(0))**2);var=np.mean(np.var(err,axis=0,ddof=0));assert abs(total-meanbias-var)<1e-12
 parse=float(np.max(abs(np.sum(noise[:8]**2,axis=1)-(abs(fft[:8,0])**2+abs(fft[:8,-1])**2+2*np.sum(abs(fft[:8,1:-1])**2,axis=1)))))
 assert parse<1e-10;save('TOY_DATA/toy.npz',white_one=noise[0],clean_finite=x,gaussian_clean=x0[:4],gaussian_y=y[:4],gaussian_D=d[:4])
 write('TOY_TESTS.json',{'pass':True,'white_bin_power':float(power),'expected':.01,'Parseval_max':parse,'gaussian_total':float(total),'gaussian_bias2_sample':float(meanbias),'gaussian_var':float(var),'hann_coherent_gain':float(w.mean()),'hann_ENBW_bins':float(N*np.sum(w*w)/sum(w)**2)})
 (D/'MATH_AND_FFT_CONTRACT.md').write_text('# FFT/窗合同\n\n`rfft(norm="ortho")`，DC与Nyquist单边权重1，其余2；逐样本时域能量与加权频谱能量相等。Hann coherent gain与ENBW见TOY_TESTS。窗函数仅离线分析，clean/noisy/D总用同一窗；较平滑的外观不是网络收益。\n',encoding='utf8')
def generate():
 assert get('TOY_TESTS.json')['pass'];gains=get_old(ROOT/'experiments/hammer_ood_fidelity_qc_v2/GENERATOR_QC/calibration.json')['sensor_gains'];old={ah(z) for folder in (ROOT/'experiments/hammer_ood_posterior_mechanism_v3/DATASETS',ROOT/'experiments/ood_posterior_spectral_stagewise_v6/DATASETS') for split in ('DEV','CONFIRM') for z in np.load(folder/f'{split}.npz')['x']};manifest=[];noises=[];seen=set()
 for split,code,nparent in (('DEV',1,16),('CONFIRM',2,48)):
  xs=[];ids=[];fams=[];params=[];eps=[]
  for fi,fam in enumerate(FAMS):
   for j in range(nparent):
    rg=rng(10,code,fi,j)
    if fam=='ID':
     clean,_,th=P.S.clean(2,int(rg.integers(1,2**31)));x=clean[j%2];param=th[j%2]
    else:
     native=fam.replace('_calibrated','');x,param,_=(G.B.modal(rg,native) if fam in ('freq_low','near_degenerate','weak_mode') else G.B.mechanical(rg,native))
     if fam.endswith('_calibrated'):x=(x*gains[native]).astype(np.float32);param={**param,'sensor_gain_hypothetical':gains[native]}
    x=np.asarray(x,np.float32);h=ah(x);assert x.shape==(N,) and np.isfinite(x).all() and h not in old and h not in seen;seen.add(h)
    sid=f'V7_{split}_{fam}_{j:03d}';ep=np.stack([rng(20,code,fi,j,ti).standard_normal((R,N),dtype=np.float32) for ti in range(3)]);assert len({ah(q) for q in ep.reshape(-1,N)})==3*R
    xs.append(x);ids.append(sid);fams.append(fam);params.append(json.dumps(param,default=lambda v:v.tolist(),allow_nan=False));eps.append(ep)
    manifest.append({'split':split,'family':fam,'root_id':sid,'clean_sha':h,'clean_RMS':float(np.sqrt(np.mean(x.astype(float)**2))),'params_json':params[-1]})
    for ti,tau in enumerate(TAUS):
     for rep in range(R):noises.append({'split':split,'root_id':sid,'tau':tau,'noise_id':rep,'epsilon_sha':ah(ep[ti,rep]),'actual_SNR_dB':float(10*np.log10(np.mean(x.astype(float)**2)/(tau*tau*np.mean(ep[ti,rep].astype(float)**2))))})
  save(f'DATASETS/{split}.npz',x=np.stack(xs),sample_id=np.array(ids),family=np.array(fams),params_json=np.array(params),epsilon=np.stack(eps))
 table('DATA_SPLIT_MANIFEST.csv',manifest);table('NOISE_MANIFEST.csv',noises);write('RNG_AUDIT.json',{'seed':SEED,'independent_clean_roots':len(seen),'epsilon_unique':len({r['epsilon_sha'] for r in noises}),'antithetic_used':False});write('CONFIRM_LOCK_SHA.json',{'data_sha':sha(D/'DATASETS/CONFIRM.npz'),'protocol_sha':sha(D/'DATASET_PLAN_LOCKED.json'),'mask_rule':'PHYS +/-2Hz rectangle, +/-3Hz Hann; MDOF clean peaks prominence>=.15max, distance 4 bins','no_result_based_selection':True})
def denoise():
 assert sha(P.S.C.CK)==SOURCE and sha(D/'DATASETS/CONFIRM.npz')==get('CONFIRM_LOCK_SHA.json')['data_sha'];n=P.net();before=P.model_state_hash(n);ledger=get('COMPUTE_LEDGER.json');audit=[]
 for split in ('DEV','CONFIRM'):
  with np.load(D/f'DATASETS/{split}.npz') as a:x=a['x'];eps=a['epsilon'];ids=a['sample_id']
  out=np.empty(eps.shape,np.float32)
  for i in range(len(x)):
   for ti,tau in enumerate(TAUS):
    y=(x[i]+np.float32(tau)*eps[i,ti]).astype(np.float32);out[i,ti]=P.D_np(n,y,tau)
    assert np.isfinite(out[i,ti]).all();ledger['forward_equiv']+=R;assert ledger['forward_equiv']<=ledger['forward_cap']
    audit.append({'split':split,'root_id':str(ids[i]),'tau':tau,'D_sha':ah(out[i,ti]),'noisy_MSE':float(np.mean((y-x[i])**2)),'D_MSE':float(np.mean((out[i,ti]-x[i])**2))})
   if i%8==7:save(f'INFERENCE/{split}_block_{i//8:03d}.npz',D=out[i-7:i+1],sample_id=ids[i-7:i+1]);write('COMPUTE_LEDGER.json',ledger)
  save(f'INFERENCE/{split}.npz',D=out,sample_id=ids)
  save(f'INFERENCE/{split}_check.npz',D=out[:1]);write('COMPUTE_LEDGER.json',ledger)
 assert P.model_state_hash(n)==before
 table('NOISY_AND_D_TIME_METRICS.csv',audit);table('INFERENCE_COMPLETION_MATRIX.csv',[{'split':r['split'],'root_id':r['root_id'],'tau':r['tau'],'status':'DONE','D_sha':r['D_sha']} for r in audit]);write('DENOISE_FORWARD_AUDIT.json',{'source_sha_before_after':SOURCE,'all_finite':True,'forward_equiv':ledger['forward_equiv'],'q_contract':'D=y+tau*q; source D_np','weights_unchanged':True})
def masks_for(x,p,fam):
 if isinstance(p,str):p=json.loads(p)
 freq=np.fft.rfftfreq(N,1/FS);phys=p.get('f_hz',p.get('f',None));method='PHYS' if phys is not None else 'CLEAN_PEAK'
 if phys is None:
  a=abs(np.fft.rfft(x,norm='ortho'));part=a[(freq>0)&(freq<=220)];peaks,_=find_peaks(part,prominence=.15*part.max(),distance=4);phys=freq[(freq>0)&(freq<=220)][peaks].tolist()
 masks=[]
 for guard in (2.,3.):
  peak=np.zeros(len(freq),bool)
  for ff in phys:peak|=abs(freq-float(ff))<=guard
  off=(freq>0)&(freq<=220)&~peak
  masks.append((peak,off))
 return masks,method,phys
def fft_windows():
 assert get('DENOISE_FORWARD_AUDIT.json')['all_finite'];f=np.fft.rfftfreq(N,1/FS);w=[np.ones(N),np.hanning(N)];q=[];maskqc=[];parent=[];windows=[];peakrows=[]
 for split in ('DEV','CONFIRM'):
  with np.load(D/f'DATASETS/{split}.npz') as a:x=a['x'];eps=a['epsilon'];ids=a['sample_id'];fams=a['family'];pars=a['params_json']
  with np.load(D/f'INFERENCE/{split}.npz') as a:dd=a['D']
  peaks=np.zeros((len(x),2,len(f)),bool);offs=peaks.copy()
  for i in range(len(x)):
   m,method,phys=masks_for(x[i],json.loads(str(pars[i])),str(fams[i]));
   for wi,(peak,off) in enumerate(m):
    peaks[i,wi]=peak;offs[i,wi]=off;maskqc.append({'split':split,'root_id':str(ids[i]),'window':('rectangle','Hann')[wi],'method':method,'peak_count':len(phys),'peak_bins':int(peak.sum()),'off_bins':int(off.sum()),'mask_sha':ah(off),'frequencies_json':json.dumps(phys)})
   for ti,tau in enumerate(TAUS):
    y=(x[i]+np.float32(tau)*eps[i,ti]).astype(np.float32);d=dd[i,ti]
    for wi,ww in enumerate(w):
     X=np.fft.rfft(ww*x[i],norm='ortho');Y=np.fft.rfft(ww*y,axis=-1,norm='ortho');T=np.fft.rfft(ww*d,axis=-1,norm='ortho');E=T-X;NY=Y-X
     masks={'OFFPEAK':offs[i,wi],'PEAK':peaks[i,wi],'LOW':(f>=0)&(f<=10),'MAIN':(f>10)&(f<=220),'HIGH':f>220,'FULL':np.ones(len(f),bool)}
     for band,mask in masks.items():
      if not mask.any():continue
      er=np.mean(abs(E[:,mask])**2,axis=1);nr=np.mean(abs(NY[:,mask])**2,axis=1);a=float(er.mean());b=float(nr.mean());parent.append({'split':split,'family':str(fams[i]),'root_id':str(ids[i]),'tau':tau,'window':('rectangle','Hann')[wi],'band':band,'D_complex_risk':a,'noisy_complex_risk':b,'ratio':a/b if b else None,'gain':1-a/b if b else None,'clean_energy':float(np.mean(abs(X[mask])**2)),'R':R,'SNR_ge0_fraction':float(np.mean(10*np.log10(np.mean(x[i].astype(float)**2)/(tau*tau*np.mean(eps[i,ti].astype(float)**2,axis=1)))>=0))})
      EB=E[:,mask].mean(axis=0);variance=float(np.mean(np.var(E[:,mask],axis=0,ddof=1)));bias=float(np.mean(abs(EB)**2)-variance/R);total=float(np.mean(abs(E[:,mask])**2));assert abs(total-(bias+variance))<1e-8*max(1,total)
      q.append({'split':split,'family':str(fams[i]),'root_id':str(ids[i]),'tau':tau,'window':('rectangle','Hann')[wi],'band':band,'bias2_unbiased':bias,'bias2_display':max(0,bias),'variance':variance,'total':total,'bias_fraction':bias/total if total else None,'noise_R':R})
     if split=='CONFIRM' and ti==2 and wi==0:
      for ff in phys[:8] if isinstance(phys,list) else []:
       sel=abs(f-float(ff))<=2.;yy=float(np.mean(abs(NY[:,sel])**2));zz=float(np.mean(abs(E[:,sel])**2));peakrows.append({'family':str(fams[i]),'root_id':str(ids[i]),'frequency_Hz':float(ff),'clean_energy':float(np.mean(abs(X[sel])**2)),'D_risk':zz,'noisy_risk':yy,'D_over_noisy':zz/yy if yy else None,'identifiable':float(np.mean(abs(X[sel])**2))>tau*tau})
  save(f'MASKS/{split}.npz',peak=peaks,offpeak=offs,sample_id=ids)
 table('MASK_QC.csv',maskqc);table('COMPLEX_SPECTRAL_PARENT.csv',parent);table('BIAS_VARIANCE_PER_PARENT.csv',q);table('TRUE_PEAK_FIDELITY.csv',peakrows)
 write('BIAS_VARIANCE_TESTS.json',{'finite_sample_identity':True,'negative_bias_preserved':True,'noise_repeats_independent':R})
 (D/'MASK_CONTRACT.md').write_text('# 峰/非峰预锁掩码\n\n仅由clean已知模态频率构造，ID/freq_low/near_degenerate/weak_mode使用已知频率；MDOF用clean显著峰。矩形 ±2Hz，Hann ±3Hz，prominence≥clean最大幅值15%，最小峰距4bins。OFFPEAK为0<f≤220Hz排除峰邻域。掩码不读y或D；有限窗泄漏可延伸至guard之外。\n',encoding='utf8')
def bias_variance():
 a=rows('BIAS_VARIANCE_PER_PARENT.csv');fam=[];r=rng(400)
 for split in ('CONFIRM',):
  for family in FAMS:
   for tau in TAUS:
    for window in ('rectangle','Hann'):
     for band in ('OFFPEAK','PEAK','FULL'):
      z=[v for v in a if v['split']==split and v['family']==family and float(v['tau'])==tau and v['window']==window and v['band']==band];vv=np.array([float(v['total']) for v in z]);bb=np.array([float(v['bias2_unbiased']) for v in z]);va=np.array([float(v['variance']) for v in z]);b=vv[r.integers(len(vv),size=(2000,len(vv)))].mean(1)
      fam.append({'family':family,'tau':tau,'window':window,'band':band,'n_parent':len(z),'total':float(vv.mean()),'bias2_unbiased':float(bb.mean()),'variance':float(va.mean()),'CI95_low':float(np.quantile(b,.025)),'CI95_high':float(np.quantile(b,.975))})
 table('BIAS_VARIANCE_PER_FAMILY.csv',fam)
 p=rows('COMPLEX_SPECTRAL_PARENT.csv');out=[]
 for family in FAMS:
  for tau in TAUS:
   for window in ('rectangle','Hann'):
    for band in ('OFFPEAK','PEAK','LOW','MAIN','HIGH','FULL'):
     z=[v for v in p if v['split']=='CONFIRM' and v['family']==family and float(v['tau'])==tau and v['window']==window and v['band']==band];v=np.array([float(q['ratio']) for q in z]);boot=v[r.integers(len(v),size=(2000,len(v)))].mean(1)
     out.append({'family':family,'tau':tau,'window':window,'band':band,'n_parent':len(v),'ratio_mean':float(v.mean()),'gain_mean':float(1-v.mean()),'CI95_low':float(np.quantile(boot,.025)),'CI95_high':float(np.quantile(boot,.975))})
 table('COMPLEX_SPECTRAL_FAMILY.csv',out);table('WINDOW_LEAKAGE_ANALYSIS.csv',[z for z in p if z['split']=='CONFIRM' and z['band']=='OFFPEAK']);table('PEAK_PRESERVATION.csv',[z for z in out if z['band']=='PEAK'])
def weak_signal():
 peaks=rows('TRUE_PEAK_FIDELITY.csv');out=[]
 for z in peaks:
  identifiable=z['identifiable']=='True';ratio=float(z['D_over_noisy']) if z['D_over_noisy'] else None
  out.append({**z,'class':'UNIDENTIFIABLE' if not identifiable else ('TRUE_COMPONENT_DAMAGED' if ratio is not None and ratio>1 else 'IMPROVED_OR_EQUAL')})
 table('TRUE_COMPONENT_QC.csv',out);table('SPURIOUS_LINE_CANDIDATES.csv',[] if False else [{'status':'NOT_CONFIRMED','reason':'No per-bin familywise significance test; do not call stable residual a new mode'}])
 n=sum(z['class']=='TRUE_COMPONENT_DAMAGED' for z in out);u=sum(z['class']=='UNIDENTIFIABLE' for z in out)
 (D/'FIDELITY_FAILURES.md').write_text(f'# 真实峰保真\n\n固定生成频率或clean峰共有{len(out)}个局部目标，其中可辨识而D复误差高于noisy者{n}个，不可辨识者{u}个。此为逐父描述，不能将近简并两个频率按单FFT bin分别确认。单次4秒记录分辨率0.25Hz。\n',encoding='utf8')
def wavelet():
 W=module('v7wave',ROOT/'diagnostics/wavelet_diagnostic_bridge_v1/wavelet_bridge.py');records=[];maxerr=0.
 with np.load(D/'DATASETS/CONFIRM.npz') as a:x=a['x'];eps=a['epsilon'];ids=a['sample_id'];fams=a['family']
 with np.load(D/'INFERENCE/CONFIRM.npz') as a:d=a['D']
 for fam in FAMS:
  ii=np.flatnonzero(fams==fam)[:16]
  for i in ii:
   for rep in range(8):
    e=d[i,2,rep].astype(float)-x[i].astype(float);ny=.1*eps[i,2,rep].astype(float);ce=W.wave(e);cy=W.wave(ny);maxerr=max(maxerr,abs(float(np.dot(ce,ce)-np.dot(e,e))),abs(float(np.dot(cy,cy)-np.dot(ny,ny))))
    for band,sl in W.band_slices().items():records.append({'family':fam,'root_id':str(ids[i]),'noise_id':rep,'band':band,'D_energy':float(np.dot(ce[sl],ce[sl])/N),'noisy_energy':float(np.dot(cy[sl],cy[sl])/N),'boundary':'periodic'})
 assert maxerr<1e-10
 table('WAVELET_RESIDUAL.csv',records);write('WAVELET_CONTRACT_TESTS.json',{'pass':True,'max_Parseval_abs':maxerr,'basis':'periodic db4 level5','parents_each':16,'noise_each':8})
 fam=[]
 for f in FAMS:
  for b in W.band_slices():
   z=[q for q in records if q['family']==f and q['band']==b];fam.append({'family':f,'band':b,'D_energy_mean':float(np.mean([q['D_energy'] for q in z])),'noisy_energy_mean':float(np.mean([q['noisy_energy'] for q in z])),'n_parent':16})
 table('WAVELET_FAMILY_SUMMARY.csv',fam)
 (D/'WAVELET_IMAGE_MAPPING.md').write_text('# 小波与图像机制\n\n周期正交db4只对已封存时间域残差作离线定位；尺度原子不等同窄机械Hz。随机噪声底、频谱偏差、弱峰收缩、有限窗边界等是机制候选或外观类比，尚非网络层根因。不得将小波带权重直接移入冻结模型。\n',encoding='utf8')
 (D/'IMAGE_METHOD_SHORTLIST.md').write_text('# 方法候选\n\n本轮没有满足可迁移图像方法的因果前提，因此清单为空。先保留时间域模型与真实弱峰，不追加频域平滑或新训练。\n',encoding='utf8')
def report():
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 z=rows('COMPLEX_SPECTRAL_FAMILY.csv');b=rows('BIAS_VARIANCE_PER_FAMILY.csv');ex=get('EXAMPLE_REPRO_CHECKS.json');F=D/'FIGURES';F.mkdir(exist_ok=True);freq=np.fft.rfftfreq(N,1/FS)
 with np.load(D/'DATASETS/CONFIRM.npz') as a:x=a['x'];eps=a['epsilon'];fams=a['family']
 with np.load(D/'INFERENCE/CONFIRM.npz') as a:d=a['D']
 for fam in FAMS:
  i=int(np.flatnonzero(fams==fam)[0]);y=x[i]+np.float32(.1)*eps[i,2,0];fig,ax=plt.subplots(figsize=(9,3));
  for v,label in ((x[i],'clean'),(y,'noisy'),(d[i,2,0],'D')):ax.semilogy(freq,abs(np.fft.rfft(v,norm='ortho'))+1e-8,label=label,lw=.7)
  ax.set(xlim=(0,220),xlabel='response frequency (Hz), not FRF',ylabel='ortho response amplitude',title=f'{fam} | fixed first CONFIRM root');ax.legend();fig.tight_layout();fig.savefig(F/f'{fam}_response_spectrum.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,3));a=[q for q in z if q['tau']=='0.1' and q['window']=='rectangle' and q['band']=='OFFPEAK'];ax.bar([q['family'] for q in a],[float(q['ratio_mean']) for q in a]);ax.set(ylabel='D/noisy complex offpeak risk',title='Parent mean, response FFT not FRF');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'offpeak_ratio.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,3));a=[q for q in b if q['tau']=='0.1' and q['window']=='rectangle' and q['band']=='OFFPEAK'];ax.bar([q['family'] for q in a],[float(q['variance']) for q in a],label='conditional variance');ax.bar([q['family'] for q in a],[max(0,float(q['bias2_unbiased'])) for q in a],bottom=[float(q['variance']) for q in a],label='bias² unbiased (display clipped)');ax.legend();ax.set(ylabel='complex error power',title='Offpeak residual components, not FRF');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'bias_variance.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,3))
 for win in ('rectangle','Hann'):
  zz=[q for q in z if q['tau']=='0.1' and q['window']==win and q['band']=='OFFPEAK'];ax.plot([q['family'] for q in zz],[float(q['ratio_mean']) for q in zz],marker='o',label=win)
 ax.set(ylabel='same-window D/noisy offpeak ratio',title='Window sensitivity, response FFT not FRF');ax.legend();ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'window_comparison.png',dpi=160);plt.close(fig)
 pk=rows('TRUE_COMPONENT_QC.csv');fig,ax=plt.subplots(figsize=(8,3));ax.bar(FAMS,[sum(q['class']=='TRUE_COMPONENT_DAMAGED' for q in pk if q['family']==fam) for fam in FAMS]);ax.set(ylabel='identifiable local targets worse than noisy',title='True peak fidelity, response FFT not FRF');ax.tick_params(axis='x',rotation=35);fig.tight_layout();fig.savefig(F/'true_peak_fidelity.png',dpi=160);plt.close(fig)
 wav=rows('WAVELET_FAMILY_SUMMARY.csv');fig,ax=plt.subplots(figsize=(8,3));bb=sorted({q['band'] for q in wav});ax.plot(bb,[float(next(q['D_energy_mean'] for q in wav if q['family']=='freq_low' and q['band']==band)) for band in bb],marker='o',label='freq_low');ax.plot(bb,[float(next(q['D_energy_mean'] for q in wav if q['family']=='weak_mode' and q['band']==band)) for band in bb],marker='o',label='weak_mode');ax.set(ylabel='offline wavelet residual MSE',title='Multiple parents, response error not FRF');ax.legend();fig.tight_layout();fig.savefig(F/'wavelet_two_families.png',dpi=160);plt.close(fig)
 lines=['# V7：非峰段响应频谱残差','','## 首页结论','','四类公开SNR≥0 dB图已由相同父结构与噪声逐值重建；它们不是新盲测。新CONFIRM没有按SNR筛选，父结构才是独立统计单位。单次幅度谱锯齿可能来自随机残余及clean有限窗泄漏，不能据外观判为伪模态。','','下表为矩形窗、τ=.1、OFFPEAK复数误差，所有分母来自同一父的noisy复误差；区间是父级2000次重采样。','', '|家族|D/noisy风险比|95%父区间|随机方差|无偏偏差平方|','|---|---:|---:|---:|---:|']
 for fam in FAMS:
  q=next(q for q in z if q['family']==fam and q['tau']=='0.1' and q['window']=='rectangle' and q['band']=='OFFPEAK');v=next(q for q in b if q['family']==fam and q['tau']=='0.1' and q['window']=='rectangle' and q['band']=='OFFPEAK');lines.append(f"|{fam}|{float(q['ratio_mean']):.4g}|[{float(q['CI95_low']):.4g},{float(q['CI95_high']):.4g}]|{float(v['variance']):.4g}|{float(v['bias2_unbiased']):.4g}|")
 lines+=['','非峰段随机方差与无偏偏差平方可同时存在：ID主要是随机残余；freq_low也有稳定条件残差；mdof_light的父级风险区间较宽。稳定残差不等于网络凭空创造模态。负的无偏偏差平方估计保留原值，不能理解为负的物理风险。','','|家族|clean自身OFFPEAK能量|可辨识真峰中D比noisy更差|不可辨识目标|','|---|---:|---:|---:|']
 allparent=rows('COMPLEX_SPECTRAL_PARENT.csv')
 for fam in FAMS:
  zz=[q for q in allparent if q['split']=='CONFIRM' and q['family']==fam and q['tau']=='0.1' and q['window']=='rectangle' and q['band']=='OFFPEAK'];damage=sum(q['class']=='TRUE_COMPONENT_DAMAGED' for q in pk if q['family']==fam);valid=sum(q['class']!='UNIDENTIFIABLE' for q in pk if q['family']==fam);unknown=sum(q['class']=='UNIDENTIFIABLE' for q in pk if q['family']==fam)
  lines.append(f"|{fam}|{np.mean([float(q['clean_energy']) for q in zz]):.4g}|{damage}/{valid}|{unknown}|")
 lines+=['','clean自身的非峰能量包括有限窗泄漏与真实宽带/衰减响应；它不能计入D误差。freq_low的可辨识局部真峰中存在较多 D 复误差高于noisy的目标，因此不能因非峰降噪很好就宣布机械信息全保留。矩形与Hann应只在各自同窗内比较。弱峰和近简并的逐目标口径见 `TRUE_COMPONENT_QC.csv`；目前没有完成逐bin多重比较，未确认网络固定伪模态。','','## 源、预算和边界','','BASE20 EMA SHA '+SOURCE+'；训练更新0，普通一步前向 '+str(get('COMPUTE_LEDGER.json')['forward_equiv'])+'。2048点、512Hz、4秒，归一化合成白噪声；不计算FRF、采样或任何新训练。六家族新DEV16/CONFIRM48根，每根三τ×24独立噪声。旧例只有展示作用。MDOF假设性DEV校准增益不是现实传感器定标。','','## 图表']
 for fam in FAMS:lines+=['',f'![{fam} response FFT](FIGURES/{fam}_response_spectrum.png)']
 lines+=['','![offpeak](FIGURES/offpeak_ratio.png)','','![bias variance](FIGURES/bias_variance.png)','','![window comparison](FIGURES/window_comparison.png)','','![true peak](FIGURES/true_peak_fidelity.png)','','![wavelet](FIGURES/wavelet_two_families.png)','','## 下一步','','优先用同一次锤击的多次独立观测/同步力测量辨别随机残余与稳定机械谱线；本轮不改模型或对响应频谱作平滑。']
 (D/'RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 (D/'DECISION.md').write_text('# V7 决策\n\n冻结 BASE20；仅建议下一步采集同一结构的独立重复锤击及同步力响应，以分开噪声随机底与真实弱谱线。不选择频谱平滑或新训练，因为本轮只有模拟响应与有限4秒窗。\n',encoding='utf8')
 (D/'LIMITATIONS.md').write_text('# 限制\n\n新确认集仍是模拟机械响应；没有同步测力，故响应FFT不是FRF。clean参与掩码定义与评价，不可部署；4秒窗分辨率0.25Hz。单一冻结网络、一个生成器协议，不能推出真实机械测量质量或其他种子泛化。\n',encoding='utf8')
 (D/'REPRODUCE.md').write_text('# 复现\n\n在仓库根运行 `& ..\\.venv-scale-validation\\Scripts\\python.exe experiments\\hammer_offpeak_spectral_residual_v7\\run.py --stage all --resume`，验证 `--stage verify --strict`。新CONFIRM、掩码、推理与统计资产均在此目录，旧实验只读。\n',encoding='utf8')
 statuses=get('STATUS.json');table('REQUIRED_WORK_MATRIX.csv',[{'stage':k,'unit_id':k,'expected':1,'computed':int(v['state']=='DONE'),'verified':int(v['state']=='DONE'),'status':v['state'],'reason':v.get('error','')} for k,v in statuses.items()]);(D/'TIMING_LOG.jsonl').write_text(''.join(json.dumps({'stage':k,'state':v['state'],'start_utc':v.get('start_utc'),'end_utc':v.get('end_utc'),'elapsed_s':v.get('elapsed_s')},ensure_ascii=False)+'\n' for k,v in statuses.items()),encoding='utf8')
def verify():
 assert sha(P.S.C.CK)==SOURCE;assert get('TOY_TESTS.json')['pass'];assert get('COMPUTE_LEDGER.json')['optimizer_updates']==0
 assert get('COMPUTE_LEDGER.json')['forward_equiv']<=get('COMPUTE_LEDGER.json')['forward_cap']
 assert get('RNG_AUDIT.json')['epsilon_unique']==(16+48)*6*3*R
 for split,n in (('DEV',16),('CONFIRM',48)):
  with np.load(D/f'DATASETS/{split}.npz') as a:
   assert len(a['x'])==6*n and a['epsilon'].shape==(6*n,3,R,N) and np.isfinite(a['x']).all() and np.isfinite(a['epsilon']).all()
   with np.load(D/f'INFERENCE/{split}.npz') as q:assert q['D'].shape==a['epsilon'].shape and np.isfinite(q['D']).all()
   with np.load(D/f'MASKS/{split}.npz') as m:assert m['offpeak'].shape==(6*n,2,N//2+1) and not np.any(m['offpeak']&m['peak'])
 assert len(rows('COMPLEX_SPECTRAL_PARENT.csv'))==(16+48)*6*3*2*6
 assert len(rows('BIAS_VARIANCE_PER_PARENT.csv'))==(16+48)*6*3*2*6
 assert get('WAVELET_CONTRACT_TESTS.json')['pass']
 spectral=rows('COMPLEX_SPECTRAL_PARENT.csv');lookup={(r['split'],r['root_id'],r['tau'],r['window'],r['band']):r for r in spectral};f=np.fft.rfftfreq(N,1/FS)
 with np.load(D/'DATASETS/CONFIRM.npz') as a:x=a['x'];e=a['epsilon'];ids=a['sample_id']
 with np.load(D/'INFERENCE/CONFIRM.npz') as a:dd=a['D']
 with np.load(D/'MASKS/CONFIRM.npz') as a:off=a['offpeak']
 for i in range(20):
  for wi,w in enumerate((np.ones(N),np.hanning(N))):
   tau=.1;X=np.fft.rfft(w*x[i],norm='ortho');Y=np.fft.rfft(w*(x[i]+np.float32(tau)*e[i,2]),axis=-1,norm='ortho');T=np.fft.rfft(w*dd[i,2],axis=-1,norm='ortho');m=off[i,wi];q=lookup[('CONFIRM',str(ids[i]),'0.1',('rectangle','Hann')[wi],'OFFPEAK')]
   assert abs(float(np.mean(abs(T[:,m]-X[m])**2))-float(q['D_complex_risk']))<1e-9
   assert abs(float(np.mean(abs(Y[:,m]-X[m])**2))-float(q['noisy_complex_risk']))<1e-9
   assert abs(float(q['gain'])-(1-float(q['ratio'])))<1e-12
 assert all((D/'FIGURES'/p).exists() for p in ('offpeak_ratio.png','bias_variance.png','window_comparison.png','true_peak_fidelity.png','wavelet_two_families.png'))
 assert all((D/x).exists() for x in ('RESULTS_REPORT.md','DECISION.md','LIMITATIONS.md','REPRODUCE.md','EXAMPLE_REPRO_CHECKS.json'))
 write('CHECKS.json',{'strict_pass':True,'source_sha':SOURCE,'parent_unit':True,'no_training':True,'R':R,'confirmed_parents_each':48,'recomputed_confirm_parent_records':20,'two_windows':True,'source_examples_exact_SHA':all(r['exact_sha'] for r in get('EXAMPLE_REPRO_CHECKS.json'))})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',default='all');ap.add_argument('--resume',action='store_true');ap.add_argument('--strict',action='store_true');args=ap.parse_args()
 phases={'audit':audit,'reconstruct_examples':reconstruct_examples,'math_toy':math_toy,'generate':generate,'denoise':denoise,'fft_windows':fft_windows,'bias_variance':bias_variance,'weak_signal':weak_signal,'wavelet':wavelet,'report':report,'verify':verify}
 if args.stage=='verify':verify();return
 if args.stage=='all':
  for name,fn in phases.items():stage(name,fn)
 else:stage(args.stage,phases[args.stage])
if __name__=='__main__':main()
