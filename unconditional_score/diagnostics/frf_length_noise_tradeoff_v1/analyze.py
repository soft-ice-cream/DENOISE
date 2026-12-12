"""Finite, read-only FRF record-length design scan. No model or RNG calls."""
import csv, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'diagnostics/sensor_frf_target_v1'
FS=512.; ETA=.1; G=1022.0828063074888
J=np.array([.7,-.9,1.1,-1.3],dtype=np.float64)
TIMES=[.5,1,2,4,8,16,32,64]
MODELS=['CTRL_R1','PATH_R1','CTRL_R2','PATH_R2']
SYSTEMS=[('F0_single',[60],[.02],[1]),('F1_separated',[30,80,150],[.02,.015,.015],[1,.7,.4]),('F2_close',[60,61.5,150],[.006,.008,.015],[1,-.8,.4]),('F3_weak',[25,90,170],[.01,.015,.01],[1,.04,.4]),('F4_slow',[12,65,140],[.0015,.004,.008],[1,.6,-.4]),('F5_fast',[45,100,190],[.04,.04,.03],[1,.6,.4])]
ASSETS=['TARGET_CONTRACT_FRF_V1.md','FRF_TARGET_ALIGNMENT_REPORT.md','POSTPROCESS_RECOVERY.json','FRF_DIAGNOSTIC_PROTOCOL.json','SYSTEMS_AND_EXCITATIONS.json','FORCE_RESPONSE_SENSOR_NOISE.npz','FROZEN_D_PREDICTIONS.npz','FRF_CONTINUOUS_SAMPLED_FINITE.npz','FRF_PER_BLOCK_COMPLEX.npz','FRF_ERROR_BIAS_VARIANCE.csv','FRF_PER_BLOCK_METRICS.csv','FRF_BASELINE_NUMERICAL_CHECKS.json','CLEAN_V_PRIOR_V2_DESIGN.md','WAVEFORM_V_AND_AMPLITUDE_DIAGNOSTICS.csv','FROZEN_D_PREDICTIONS_MANIFEST.json','FORCE_RESPONSE_SENSOR_NOISE_MANIFEST.json']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def put(name,value):
    path=HERE/name;temp=HERE/(name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    os.replace(temp,path)
def csvread(name):
    with (OLD/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def grid(fs,ze,step=.01,local_points=201):
    base=np.arange(10,220+step/2,step,dtype=np.float64)
    local=[np.linspace(max(10,f-max(4*z*f,.1)),min(220,f+max(4*z*f,.1)),local_points) for f,z in zip(fs,ze)]
    return np.unique(np.concatenate([base,*local]))
def regions(fs):return np.r_[10,(np.array(fs[:-1])+np.array(fs[1:]))/2,220]
def frfs(fs,ze,coeff,freq,sample_rate,N=None):
    """Analytic continuous, sampled-infinite and finite sampled impulse FRFs."""
    fs=np.asarray(fs,float);ze=np.asarray(ze,float);coeff=np.asarray(coeff,float)
    wn=2*np.pi*fs;alpha=ze*wn;wd=wn*np.sqrt(1-ze*ze)
    omega=2*np.pi*np.asarray(freq,float);dt=1/sample_rate
    z_plus=(-alpha[:,None]+1j*(wd[:,None]-omega[None]))*dt
    z_minus=(-alpha[:,None]-1j*(wd[:,None]+omega[None]))*dt
    c=G*coeff[:,None]*dt/(2j*wd[:,None]);dp=np.expm1(z_plus);dm=np.expm1(z_minus)
    inf=np.sum(c*(-1/dp+1/dm),axis=0)
    cont=np.sum(G*coeff[:,None]/(wn[:,None]**2-omega[None]**2+2j*alpha[:,None]*omega[None]),axis=0)
    if N is None:return cont,inf,None,None
    fin=np.sum(c*(np.expm1(N*z_plus)/dp-np.expm1(N*z_minus)/dm),axis=0)
    tail=np.sum(c*(-np.exp(N*z_plus)/dp+np.exp(N*z_minus)/dm),axis=0)
    return cont,inf,fin,tail
def integral(v,freq):return float(np.trapezoid(np.asarray(v,float),freq))
def e2(a,b,freq):
    den=integral(abs(b)**2,freq)
    return integral(abs(a-b)**2,freq)/den if den>0 else None
def e2native(a,b):
    den=float(np.sum(abs(b)**2))
    return float(np.sum(abs(a-b)**2)/den) if den>0 else None
def risk(v,ref,freq,noise_abs):return (integral(abs(v-ref)**2,freq)+noise_abs*(freq[-1]-freq[0]))/integral(abs(ref)**2,freq)
def risknative(v,ref,noise_abs):return float((np.sum(abs(v-ref)**2)+noise_abs*len(freq))/np.sum(abs(ref)**2))
def fmt(x):return '—' if x is None else f'{x:.5g}'

def source_check():
    missing=[x for x in ASSETS if not (OLD/x).exists()]
    if missing:raise FileNotFoundError('Missing required cached assets: '+', '.join(missing))
    protocol=read(OLD/'FRF_DIAGNOSTIC_PROTOCOL.json');source=read(OLD/'SYSTEMS_AND_EXCITATIONS.json')
    assert protocol['research_scope']=='simulation_only' and protocol['target_clean']=='pure force response v'
    assert protocol['fs']==FS and protocol['N_short']==256 and protocol['N_long']==32768 and protocol['impacts']==J.tolist()
    assert protocol['sensor_noise_eta']==ETA and protocol['clean_white_background']==protocol['force_measurement_noise']==protocol['external_unmeasured_excitation']==0
    assert source['normalization']=='global G only; no c_train division or per-record scaling'
    assert len(source['systems'])==len(SYSTEMS)==6
    for got,(name,f,z,c) in zip(source['systems'],SYSTEMS):
        assert got['id']==name and got['frequency_Hz']==f and got['damping_ratio']==z and got['output_weights']==c and got['gain']==G
    assert source['eta']==ETA and source['impact_amplitudes']==J.tolist()
    assert sha(OLD/'FORCE_RESPONSE_SENSOR_NOISE.npz')==read(OLD/'FORCE_RESPONSE_SENSOR_NOISE_MANIFEST.json')['sha256']
    assert sha(OLD/'FROZEN_D_PREDICTIONS.npz')==read(OLD/'FROZEN_D_PREDICTIONS_MANIFEST.json')['sha256']
    assets={str(OLD/x):sha(OLD/x) for x in ASSETS}
    put('SOURCE_ASSET_IDENTITIES.json',{'verified_before_calculation':True,'assets':assets,'old_status':read(OLD/'status.json')['state'],'new_model_forward_count':0,'old_prediction_dtype':'FP32 retained; FFT comparisons in FP64'})
    return source

def scan():
    t0=time.time();old=np.load(OLD/'FRF_CONTINUOUS_SAMPLED_FINITE.npz');cache=old['long_unit_response'];assert cache.shape==(6,32768)
    previous=read(OLD/'FRF_BASELINE_NUMERICAL_CHECKS.json')['checks'];oldmetrics=csvread('FRF_PER_BLOCK_METRICS.csv')
    length=[];risks=[];mode=[];floors=[];checks=[];refinement=[];thresholds=[];allcurves={}
    for si,(name,fs,ze,coeff) in enumerate(SYSTEMS):
        fixed=grid(fs,ze);refined=grid(fs,ze,step=.005,local_points=401)
        c,s,_,_=frfs(fs,ze,coeff,fixed,FS)
        cr,sr,_,_=frfs(fs,ze,coeff,refined,FS)
        base_floor=e2(s,c,fixed)
        # Prior report used the 0.5 s native 2-Hz grid; the fixed dense grid is intentionally different.
        e2refine=e2(sr,cr,refined)
        refinement.append({'system':name,'quantity':'sampled_vs_continuous','E2_base':base_floor,'E2_refined':e2refine,'relative_difference':abs(base_floor-e2refine)/max(e2refine,1e-30),'base_points':len(fixed),'refined_points':len(refined)})
        for newfs in [512,1024,2048]:
            cf,sf,_,_=frfs(fs,ze,coeff,fixed,newfs)
            floors.append({'system':name,'fs_Hz':newfs,'grid':'fixed_physical_10_220','E2_sampled_vs_continuous':e2(sf,cf,fixed),'E1_sampled_vs_continuous':math.sqrt(e2(sf,cf,fixed)),'grid_points':len(fixed),'noise_PSD_comparison':False})
        curve=[]
        for T in TIMES:
            N=int(round(T*FS));assert N<=len(cache[si]);native=np.fft.rfftfreq(N,1/FS);native=native[(native>=10)&(native<=220)]
            _,_,h,tail=frfs(fs,ze,coeff,fixed,FS,N)
            _,_,hr,_=frfs(fs,ze,coeff,refined,FS,N)
            cn,sn,hn,_=frfs(fs,ze,coeff,native,FS,N)
            fullfft=np.fft.rfft(cache[si,:N].astype(np.float64));ffreq=np.fft.rfftfreq(N,1/FS);fft=fullfft[(ffreq>=10)&(ffreq<=220)]/FS
            err=float(np.max(abs(fft-hn)));assert err<1e-8*max(1.,float(np.max(abs(fft))))
            tailres=float(np.max(abs(s-h-tail)));assert tailres<1e-9*max(1.,float(np.max(abs(s))))
            if N==256:
                assert np.max(abs(fft-old['H_short_clean'][si][(old['freq']>=10)&(old['freq']<=220)]))<1e-10
                assert abs(e2native(hn,sn)-previous[si]['H_short_vs_H_sampled'])<1e-9
                assert abs(e2native(hn,cn)-previous[si]['H_short_vs_H_cont'])<1e-9
            checks.append({'system':name,'T_s':T,'N':N,'native_FFT_vs_analytic_max_abs':err,'sampled_minus_finite_minus_tail_max_abs':tailres,'native_points':len(native)})
            for gridname,ff,cc,ss,hh in [('fixed_physical',fixed,c,s,h),('native_DFT',native,cn,sn,hn)]:
                scorer=e2 if gridname=='fixed_physical' else lambda aa,bb,ff:e2native(aa,bb)
                sampling=scorer(ss,cc,ff);trunc=scorer(hh,ss,ff);total=scorer(hh,cc,ff)
                cross=integral(2*np.real((hh-ss)*np.conj(ss-cc)),ff)/integral(abs(cc)**2,ff) if gridname=='fixed_physical' else float(2*np.real(np.vdot(ss-cc,hh-ss))/np.sum(abs(cc)**2))
                row={'system':name,'T_s':T,'N':N,'last_sample_s':(N-1)/FS,'grid':gridname,'frequency_step_native_Hz':FS/N if gridname=='native_DFT' else None,'frequency_points':len(ff),'E2_sampling_Hsampled_vs_Hcont':sampling,'E1_sampling':math.sqrt(sampling),'E2_trunc_HN_vs_Hsampled':trunc,'E1_trunc':math.sqrt(trunc),'E2_clean_total_HN_vs_Hcont':total,'E1_clean_total':math.sqrt(total),'cross_term_normalized_to_Hcont':cross,'sampling_truncation_not_additive':True}
                length.append(row)
                for L,denj in [(4,float(np.sum(J*J))),(1,float(J[0]**2))]:
                    V=N*ETA**2/(FS**2*denj)
                    for target,reference in [('sampled_infinite',ss),('continuous',cc)]:
                        det=scorer(hh,reference,ff);noise=(V*(ff[-1]-ff[0])/integral(abs(reference)**2,ff)) if gridname=='fixed_physical' else float(V*len(ff)/np.sum(abs(reference)**2))
                        observed=float(det+noise)
                        empirical=None
                        if T==.5 and gridname=='native_DFT':
                            prior=[float(z['relative_complex_MSE']) for z in oldmetrics if z['system']==name and z['method']=='observed' and int(z['L'])==L and z['reference']==target]
                            assert len(prior)==8;empirical=float(np.mean(prior))
                        risks.append({'system':name,'T_s':T,'N':N,'L':L,'J_squared_sum':denj,'reference':target,'grid':gridname,'V_H_absolute_complex_squared':V,'E2_deterministic':det,'E2_expected_white_sensor_noise':noise,'E2_expected_raw_H1':observed,'E1_expected_raw_H1':math.sqrt(observed),'old_0p5s_8block_empirical_E2_raw_H1':empirical,'new_noise_draws':0})
                if gridname=='fixed_physical':
                    refine_trunc=e2(hr,sr,refined);refinement.append({'system':name,'T_s':T,'quantity':'finite_vs_sampled','E2_base':trunc,'E2_refined':refine_trunc,'relative_difference':abs(trunc-refine_trunc)/max(refine_trunc,1e-30),'base_points':len(fixed),'refined_points':len(refined)})
                    curve.append((T,trunc,total))
                    bounds=regions(fs)
                    for mi,(f,zeta) in enumerate(zip(fs,ze)):
                        local=(ff>=bounds[mi])&(ff<bounds[mi+1] if mi+1<len(fs) else ff<=bounds[mi+1]);native_local=(native>=bounds[mi])&(native<bounds[mi+1] if mi+1<len(fs) else native<=bounds[mi+1])
                        alpha=2*np.pi*f*zeta
                        mode.append({'system':name,'mode_index':mi,'f_Hz':f,'zeta':zeta,'alpha_per_s':alpha,'T_s':T,'envelope_remaining':math.exp(-alpha*T),'T_envelope_1pct_s':math.log(100)/alpha,'Voronoi_low_Hz':bounds[mi],'Voronoi_high_Hz':bounds[mi+1],'native_DFT_points':int(native_local.sum()),'native_sparse_lt3':bool(native_local.sum()<3),'fixed_grid_points':int(local.sum()),'E2_trunc_local':e2(h[local],s[local],ff[local]),'E1_trunc_local':math.sqrt(e2(h[local],s[local],ff[local])),'E2_clean_total_local':e2(h[local],c[local],ff[local])})
        allcurves[name]=curve
        for goal in [.01,.05,.1]:
            hits=[T for T,et,_ in curve if math.sqrt(et)<=goal]
            thresholds.append({'system':name,'E1_trunc_reference':'H_sampled','design_reference_E1':goal,'first_evaluated_T_meeting_reference_s':hits[0] if hits else None,'not_met_within_64s':not bool(hits),'no_claim_of_quality_acceptance':True})
    csvwrite('FRF_LENGTH_GRID_METRICS.csv',length);csvwrite('FRF_NOISE_EXPECTED_RISK.csv',risks);csvwrite('FRF_MODEWISE_LENGTH_METRICS.csv',mode);csvwrite('FRF_SAMPLING_FLOOR.csv',floors);csvwrite('FRF_LENGTH_THRESHOLDS.csv',thresholds)
    put('NUMERICAL_CHECKS.json',{'checks':checks,'refinement':refinement,'grid_policy':'0.01Hz base + 201 local points; one check at 0.005Hz + 401 points; trapezoid integration','max_native_FFT_difference':max(q['native_FFT_vs_analytic_max_abs'] for q in checks),'max_tail_identity_difference':max(q['sampled_minus_finite_minus_tail_max_abs'] for q in checks),'no_numerical_threshold_relaxation':True})
    return length,risks,mode,floors,thresholds,refinement,allcurves,time.time()-t0

def legacy():
    metrics=csvread('FRF_PER_BLOCK_METRICS.csv');wave=csvread('WAVEFORM_V_AND_AMPLITUDE_DIAGNOSTICS.csv');bias=csvread('FRF_ERROR_BIAS_VARIANCE.csv')
    frozen=np.load(OLD/'FROZEN_D_PREDICTIONS.npz');inputs=np.load(OLD/'FORCE_RESPONSE_SENSOR_NOISE.npz')
    assert inputs['observed'].shape==(6,8,4,256) and all(frozen[m].shape==(6,8,4,256) for m in MODELS)
    out=[];jrows=[]
    methods=['clean','observed',*MODELS]
    for si,(name,fs,ze,co) in enumerate(SYSTEMS):
        clean=inputs['clean'][si].astype(np.float64)
        for method in methods:
            wr=[float(z['MSE_v']) for z in wave if z['system']==name and z['method']==method]
            assert len(wr)==32
            for L in [1,4]:
                for target in ['short_clean','sampled_infinite','continuous']:
                    rows=[z for z in metrics if z['system']==name and z['method']==method and int(z['L'])==L and z['reference']==target]
                    assert len(rows)==8
                    vals=lambda key:[float(z[key]) for z in rows if z[key] not in ('','None')]
                    local=[json.loads(z['Voronoi']) for z in rows]
                    out.append({'system':name,'method':method,'L':L,'reference':target,'blocks':8,'mean_relative_complex_MSE':float(np.mean(vals('relative_complex_MSE'))),'mean_absolute_complex_MSE_per_frequency':float(np.mean(vals('complex_MSE'))),'mean_relative_magnitude_MSE':float(np.mean(vals('relative_magnitude_MSE'))),'mean_phase_RMS_radian':float(np.mean(vals('phase_RMS_radian'))) if vals('phase_RMS_radian') else None,'min_phase_valid_points':min(int(z['phase_valid_points']) for z in rows),'mean_equal_weight_Voronoi_E2':float(np.mean(vals('equal_weight_Voronoi_relative_complex_MSE'))),'per_mode_local_E2_mean':[float(np.mean([float(q[k]['relative_complex_MSE']) for q in local])) for k in range(len(fs))],'mean_waveform_MSE_v':float(np.mean(wr)),'FP32_prediction_reused':method in MODELS})
            arr=(np.broadcast_to(clean,(8,4,256)) if method=='clean' else inputs['observed'][si] if method=='observed' else frozen[method][si]).astype(np.float64)
            unit=inputs['clean'][si,0]/J[0]
            for ji,jamp in enumerate(J):
                ratio=arr[:,ji]/jamp;unit_fft=np.fft.rfft(ratio.astype(np.float64),axis=-1)/FS;freq=np.fft.rfftfreq(256,1/FS);mask=(freq>=10)&(freq<=220)
                href=np.fft.rfft(unit.astype(np.float64))/FS
                jrows.append({'system':name,'method':method,'J':float(jamp),'impact_index':ji,'blocks':8,'mean_unit_response_MSE':float(np.mean((ratio-unit)**2)),'mean_single_impact_H_E2_to_clean_finite':float(np.mean([e2native(x[mask],href[mask]) for x in unit_fft])),'no_gain_correction':True})
    csvwrite('LEGACY_FRF_ALL_REFERENCES.csv',out);csvwrite('LEGACY_J_RESPONSE_DIAGNOSTICS.csv',jrows)
    f4=[{'system':z['system'],'method':z['method'],'B2_finite_block_mean':float(z['B2_finite_block_mean']),'V_within_8_blocks':float(z['V_within_8_blocks']),'R_mean_block_error':float(z['R_mean_block_error']),'reference':z['reference']} for z in bias if z['system']=='F4_slow']
    assert len(f4)==6;csvwrite('LEGACY_F4_BIAS_VARIANCE.csv',f4)
    return out,f4

def plots(length,risks,floors):
    fig,axs=plt.subplots(3,2,figsize=(12,11),sharex=True)
    for ax,(name,_,_,_) in zip(axs.flat,SYSTEMS):
        l=sorted([r for r in length if r['system']==name and r['grid']=='fixed_physical'],key=lambda r:r['T_s'])
        rr=sorted([r for r in risks if r['system']==name and r['grid']=='fixed_physical' and r['L']==4 and r['reference']=='sampled_infinite'],key=lambda r:r['T_s'])
        ax.plot(TIMES,[r['E2_trunc_HN_vs_Hsampled'] for r in l],marker='o',label='finite tail E2')
        ax.plot(TIMES,[r['E2_expected_white_sensor_noise'] for r in rr],marker='s',label='sensor E2')
        ax.plot(TIMES,[r['E2_expected_raw_H1'] for r in rr],marker='^',label='raw H1 expected E2')
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_title(name);ax.set_xlabel('Record duration T (s)');ax.set_ylabel('E2 relative to H_sampled');ax.grid(alpha=.25)
    axs.flat[0].legend(fontsize=8);fig.tight_layout();fig.savefig(HERE/'FRF_LENGTH_NOISE_TRADEOFF.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,_,_,_ in SYSTEMS:
        q=sorted([r for r in floors if r['system']==name],key=lambda r:r['fs_Hz']);ax.plot([r['fs_Hz'] for r in q],[r['E2_sampled_vs_continuous'] for r in q],marker='o',label=name)
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks([512,1024,2048],['512','1024','2048']);ax.set_xlabel('Sample rate (Hz)');ax.set_ylabel('E2 sampled infinite vs continuous (10–220 Hz)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(HERE/'FRF_SAMPLING_FLOOR.png',dpi=150);plt.close(fig)

def report(length,risks,mode,floors,thresholds,refinement,oldrows,f4,cpu):
    get=lambda name,T,grid='fixed_physical':next(x for x in length if x['system']==name and x['T_s']==T and x['grid']==grid)
    riskget=lambda name,T,L=4,ref='sampled_infinite':next(x for x in risks if x['system']==name and x['T_s']==T and x['L']==L and x['reference']==ref and x['grid']=='fixed_physical')
    lines=['# FRF记录时长与输出传感器噪声权衡','', '**范围：六个固定模拟系统，fs=512Hz，T=0.5–64秒；无新抽样、训练、网络前向或SDE。旧模型结果仅从上轮缓存复评。**','', '## 结论先行','', '0.5秒的无噪短窗误差与旧D相对短窗的去噪误差是两件事。下表给出前者相对连续参照的E2，以及原四次冲击H1在当前eta=0.1下对采样无限长参照的解析期望风险。E1=sqrt(E2)，不能把E2读成幅值百分比。','', '|系统|0.5s clean→连续 E2|0.5s clean→采样 E2|0.5s 噪声期望 E2|64s 噪声期望 E2|离散候选中总期望风险最小时长*|','|---|---:|---:|---:|---:|---:|']
    for name,_,_,_ in SYSTEMS:
        a=get(name,.5);n0=riskget(name,.5);n64=riskget(name,64);best=min([riskget(name,T) for T in TIMES],key=lambda r:r['E2_expected_raw_H1'])
        lines.append(f"|{name}|{fmt(a['E2_clean_total_HN_vs_Hcont'])}|{fmt(a['E2_trunc_HN_vs_Hsampled'])}|{fmt(n0['E2_expected_white_sensor_noise'])}|{fmt(n64['E2_expected_white_sensor_noise'])}|{best['T_s']:g}s|")
    lines+=['','*该时长仅是这八个预设点上、此系统和固定冲量/白噪声合同的解析风险最小项，不是通用采集设置，也未用于选择网络。噪声绝对复方差 V_H=Nη²Δ²/ΣJ²，ΣJ²=4.2；T增加时V_H与T成正比。长窗减小截断项，却积累更多无激励尾段的传感器噪声。所有时长、L=1/4及两种参照见FRF_NOISE_EXPECTED_RISK.csv。','', '## 慢模态与记录长度','', '|系统|最低模态 f / ζ|包络降至1%时长(s)|截断E1≤10%首次T|≤5%首次T|≤1%首次T|64s截断E1|','|---|---:|---:|---:|---:|---:|---:|']
    for name,fs,z,_ in SYSTEMS:
        m=next(q for q in mode if q['system']==name and q['mode_index']==0 and q['T_s']==.5);t=[next(q for q in thresholds if q['system']==name and q['design_reference_E1']==g)['first_evaluated_T_meeting_reference_s'] for g in [.1,.05,.01]]
        lines.append(f"|{name}|{fs[0]:g}Hz / {z[0]:g}|{m['T_envelope_1pct_s']:.3f}|{fmt(t[0])}|{fmt(t[1])}|{fmt(t[2])}|{math.sqrt(get(name,64)['E2_trunc_HN_vs_Hsampled']):.5g}|")
    lines+=['','1%包络是设计参考，不是全带FRF误差界；截断档位是E1相对H_sampled的离散时长检查，不是应用验收阈值。F4最低模态的1%包络时长约40.72秒；其他模态的包络、Voronoi局部误差及原生频点数见FRF_MODEWISE_LENGTH_METRICS.csv。现有GlobalLaw静态参数范围的低端为f=10Hz、ζ=.001，解析包络1%时长约'+f'{math.log(100)/(2*math.pi*10*.001):.2f}'+'秒，已超过本轮64秒最长窗；该端点组合不是本轮抽样系统，不称已验证。','', '## 采样定义与积分精度','', '|系统|512Hz E2 sampled→continuous|1024Hz|2048Hz|','|---|---:|---:|---:|']
    for name,_,_,_ in SYSTEMS:
        q=sorted([x for x in floors if x['system']==name],key=lambda x:x['fs_Hz']);lines.append('|'+name+'|'+'|'.join(fmt(x['E2_sampled_vs_continuous']) for x in q)+'|')
    lines+=['','此表只比较无噪解析采样约定，不改变离散η后声称噪声PSD可比。每个T同时使用原生DFT网格和固定10–220Hz非均匀网格；后者用实际梯形积分，密网格没有增加观测分辨率。主基础网格0.01Hz、各模态局部201点；单次0.005Hz/401点检查的相对变化最大值为'+fmt(max(x['relative_difference'] for x in refinement))+'（细项见NUMERICAL_CHECKS.json）。解析有限和与旧长无噪前缀FFT最大差为'+fmt(read(HERE/'NUMERICAL_CHECKS.json')['max_native_FFT_difference'])+'。','', '## 旧0.5秒模型结果的边界','', '四个冻结D的原FP32预测未更改，FFT评分转FP64。旧结果对H_short_clean、H_sampled、H_cont及各模态局部频段均列于LEGACY_FRF_ALL_REFERENCES.csv；F4所有模型的B²和V列于LEGACY_F4_BIAS_VARIANCE.csv；各冲量J的归一化响应及单次FRF列于LEGACY_J_RESPONSE_DIAGNOSTICS.csv。下表把旧8块含噪H1的实际均值与同原生2Hz网格上的解析噪声期望并列，二者无需完全相等。','', '|系统|L4旧含噪H1相对短窗E2(8块均值)|L4解析期望E2(短窗)|F4说明|','|---|---:|---:|---|']
    for name,_,_,_ in SYSTEMS:
        q=[x for x in oldrows if x['system']==name and x['method']=='observed' and x['L']==4 and x['reference']=='short_clean'][0]
        r=[x for x in risks if x['system']==name and x['T_s']==.5 and x['grid']=='native_DFT' and x['L']==4 and x['reference']=='sampled_infinite'][0]
        # Recompute short-clean denominator using the saved clean reference at native frequencies.
        oldarray=np.load(OLD/'FRF_CONTINUOUS_SAMPLED_FINITE.npz');fr=oldarray['freq'];h=oldarray['H_short_clean'][[s[0] for s in SYSTEMS].index(name)];mask=(fr>=10)&(fr<=220)
        V=r['V_H_absolute_complex_squared'];expected=V*mask.sum()/np.sum(abs(h[mask])**2)
        lines.append(f"|{name}|{fmt(q['mean_relative_complex_MSE'])}|{fmt(expected)}|{'慢衰减截断明显，D也恶化' if name=='F4_slow' else '—'}|")
    f4map={x['method']:x for x in f4};lines+=['','F4的R1/R2 CTRL、PATH均需分别看有限8块B²与V，不能用低V掩盖更高B²：','', '|方法|B²|V|R=B²+V|','|---|---:|---:|---:|']
    for method in ['observed',*MODELS]:
        x=f4map[method];lines.append(f"|{method}|{fmt(x['B2_finite_block_mean'])}|{fmt(x['V_within_8_blocks'])}|{fmt(x['R_mean_block_error'])}|")
    lines+=['','若相对H_short_clean的误差低于原始H1，也不能直接断定相对H_sampled或H_cont改善：Hhat−Href=(Hhat−H_N)+(H_N−Href)，平方含交叉项。旧模型是p_(V+R)的迁移输出，不是新p_V先验；本轮没有估计模态参数、训练或新的后验。','', '## 纯机械先验的下一接口','', '目标clean=v，输出传感器噪声只在观测侧。采集整记录长度、先验网络输入长度和跨窗联合输出是三个独立设计变量；具体限制与唯一有限后续试验合同见PRIOR_V2_INPUT_REQUIREMENTS.md。当前固定256点模型不能通过延长采集记录自动成为长序列先验。','', '## 方法及范围','', '理想冲量按t=0速度跳变生成，离散力仅用f[0]=J/Δ的DFT定义；无窗、无补尾、无新增噪声抽样。固定系统与噪声推导针对本模拟合同。Sandia SDynPy的[FRF时域教程](https://sandialabs.github.io/sdynpy/modal-05a-computing-frf-from-time-data/)与[激励类型教程](https://sandialabs.github.io/sdynpy/modal-05b-types-of-excitation/)说明输入输出频谱与冲击记录设置；[Siemens冲击测试说明](https://community.sw.siemens.com/articles/en_US/Knowledge/simcenter-testlab-impact-testing)涉及实际窗函数与记录截断。本轮未模拟真实锤击力或加窗。','']
    (HERE/'FRF_LENGTH_NOISE_TRADEOFF_REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    requirements=['# P_modal_clean_v2 输入规格与缺项','', '## 三个不同长度','', '1. 采集/FRF整记录：原生fs=512Hz、频带10–220Hz。慢衰减F4的包络1%参考约40.72秒；0.5秒无噪FRF相对连续参照已严重截断。现有GlobalLaw频率10–220Hz、阻尼比.001–.05的理论低端组合f=10Hz、ζ=.001对应1%包络约73.29秒，超过本轮64秒；它没有在六系统中实际验证。具体整记录时长必须由真实低频低阻尼范围、允许尾误差与噪声风险共同确定。分析表中的八个时长仅是设计扫描，不能直接宣称单一最佳。','2. 网络输入：旧冻结模型在N=256、fs=512Hz上训练；它不接受或不保证长记录的统计语义。若下一次仅开展一个有界新先验试验，先声明N_input=2048（4秒）且从头训练纯v目标的受控候选；此长度只检验长于256点的局部建模可行性，不覆盖F4完整衰减，也不保证FRF质量。N=2048不是本轮评价选出的最优值。','3. 整记录联合输出：若用多个局部窗口，需预先定义窗口重叠、绝对时间/冲量位置、相位与增益标定、边界连续性、共享随机变量/联合后验及完整记录FRF重建规则。独立处理后拼接不等于已验证长记录先验或联合后验，本轮不实现拼接器。','', '## 现有网络静态长度约束','', 'train_score.py的WaveUNet通过torch.linspace(-1,1,N)构造按当前窗口重标定的位置通道；两次stride=2的FilteredDown把瓶颈长度约降至ceil(N/4)，解码用线性插值恢复skip长度。卷积核5和GroupNorm不强制N=256，但GroupNorm跨时间统计及全局注意力随N改变；注意力在瓶颈对时间位置平方增长。N=2048时瓶颈约512、N=32768时约8192；改变N不会保持旧参数训练分布或位置语义。当前配置base=16、multipliers=[1,2,4]、embedding=64、四头全局注意力、position_channel=true、dropout=0；未做任何长输入前向，不能声称其显存或性能已通过。','', '## 单一后续纯v试验的固定合同缺项','', '- 从真实力驱动的纯模态响应v生成clean，含强弱/近频模态；全局固定归一化由纯v训练集拟定。仅观测或DSM人工加噪使用白噪声，不把传感器白噪声加入clean。','- 预先固定N_input=2048、fs=512Hz的片段生成与完整记录映射，明确冲量相对位置、时间原点、片段采样权重、分布划分、传感器η与网络训练σ的关系。','- 保留无条件输入(u,σ)，不把真实θ或力时程偷传入Score网络。v=H(θ)a，u=v+σε，C_θ=H(θ)H(θ)ᵀ；σ>0时条件RB标签T_q=−σ solve(C_θ+σ²I,u)，但单条θ条件标签不能被误称为无条件边缘Score。低秩C_θ依靠正σ求解，不加物理白背景jitter。σ=0终端与长序列计算预算仍需另定。','- 预先固定一项有限训练预算、可恢复检查点、开发/盲测组合、时域和FRF指标，以及整记录多窗联合评价协议。未定这些内容前不启动训练；旧PATH/CTRL最多是初始化候选，非纯v模型。','', '本轮仅确定输入规格的最小约束，没有训练、长窗网络测试或质量验收。']
    (HERE/'PRIOR_V2_INPUT_REQUIREMENTS.md').write_text('\n'.join(requirements)+'\n',encoding='utf8')

def main():
    t0=time.time();source_check()
    put('PROTOCOL_FRF_LENGTH_NOISE.json',{'scope':'simulation_only','target':'clean=v, observation=v+0.1 epsilon','fs_main':FS,'T_s':TIMES,'fs_sampling_only':[1024,2048],'J':J.tolist(),'eta':ETA,'gain':G,'fixed_frequency_grid':'10–220 Hz, 0.01 Hz plus 201 local points per mode; trapezoidal integral','refinement_once':'0.005 Hz plus 401 local points per mode','old_prediction_source':'read only','new_random_draws':0,'new_model_forwards':0,'new_training_updates':0,'new_SDE_paths':0,'time_origin':'n/fs, first n=0; T=N/fs; last sample (N-1)/fs'})
    put('SYSTEMS_AND_GENERATION_CONTRACT.json',{'source':str(OLD/'SYSTEMS_AND_EXCITATIONS.json'),'systems':[{'id':x[0],'frequency_Hz':x[1],'damping_ratio':x[2],'output_weights':x[3]} for x in SYSTEMS],'mechanical_clean':'ideal impulse state jump, only v','sensor_noise':'iid N(0,0.1²) on observed output','force_noise':0,'unmeasured_excitation':0,'fixed_long_prefix_asset':str(OLD/'FRF_CONTINUOUS_SAMPLED_FINITE.npz'),'long_points':32768,'no_new_random_draws':True})
    length,risks,mode,floors,thresholds,refinement,curves,cpu=scan();oldrows,f4=legacy();plots(length,risks,floors);report(length,risks,mode,floors,thresholds,refinement,oldrows,f4,cpu)
    src=read(HERE/'SOURCE_ASSET_IDENTITIES.json');assert all(sha(p)==h for p,h in src['assets'].items())
    put('COMPUTE_ACCOUNTING.json',{'state':'completed','elapsed_wall_seconds':time.time()-t0,'scan_seconds':cpu,'fixed_systems':6,'main_durations':len(TIMES),'extra_sampling_rates':[1024,2048],'new_random_draws':0,'new_model_forwards':0,'new_training_updates':0,'new_SDE_paths':0,'new_modal_fits':0,'old_assets_unchanged':True,'native_FFT_comparisons':6*8,'fixed_grid_refinement_once':True})
    print(json.dumps({'state':'completed','report':str(HERE/'FRF_LENGTH_NOISE_TRADEOFF_REPORT.md'),'seconds':time.time()-t0}))
if __name__=='__main__':
    try:main()
    except Exception as exc:
        put('ERROR.json',{'state':'failed','error':repr(exc),'traceback':traceback.format_exc(),'time':time.time(),'no_new_model_or_noise_on_failure':True})
        raise
