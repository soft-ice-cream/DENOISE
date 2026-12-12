from collections import defaultdict
from functools import lru_cache

from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks,hilbert
from attribution_io import *
from attribution_statistics import AXES,LOCK,clusters,interval,spearman

FS=512.
N=2048
SCALE=.4650187711726629
G=1022.0828063074888
T=np.arange(N)/FS
FREQ=np.fft.rfftfreq(N,1/FS)
BAND=(FREQ>=10)&(FREQ<=220)


def rms2(x):
    return float(np.mean(np.abs(x)**2))


def rel(x,base):
    n=rms2(base)
    return rms2(x)/n if n>0 else None


def envelope(x):
    return uniform_filter1d(np.abs(hilbert(x)),size=33,axis=-1,mode='nearest')


def end_energy(x):
    e=np.cumsum(x*x)
    return float(T[np.searchsorted(e,.9*e[-1])]) if e[-1]>0 else None


def basis(f,alpha):
    t=T[:,None]
    ex=np.exp(-t*alpha)
    return ex*np.sin(2*np.pi*t*f),ex*np.cos(2*np.pi*t*f)


def truth(meta):
    f,z,b,c=[np.array(meta[k],dtype=float) for k in ('f_hz','zeta','beta','gamma')]
    alpha=2*np.pi*f*z
    fd=f*np.sqrt(1-z*z)
    x,_=basis(fd,alpha)
    impulse=meta['J']*meta['overall_gain']
    coeff=impulse*G*b*c/(2*np.pi*fd*SCALE)
    wave=x@coeff
    peak=np.abs(coeff)*np.max(np.abs(x),axis=0)
    return dict(f=f,z=z,fd=fd,alpha=alpha,sine=x,coeff=coeff,peak=peak,
                weak=peak<=LOCK['weak_peak_fraction']*peak.max(),wave=wave,impulse=impulse)


def fit_local(y,t):
    # Same oracle-order, truth-initialized bounded pole fit in all three streams.
    m=len(t['f'])
    f0,a0=t['fd'],t['alpha']
    f_bounds=np.full(m,2.)
    if m>1:
        near=.45*np.diff(f0)
        f_bounds[:-1]=np.minimum(f_bounds[:-1],near)
        f_bounds[1:]=np.minimum(f_bounds[1:],near)
    s,c=basis(f0,a0)
    coeff=np.linalg.lstsq(np.column_stack([s,c]),y,rcond=None)[0]
    init=np.r_[f0,a0,coeff]
    low=np.r_[f0-f_bounds,np.maximum(.0001,.2*a0),np.repeat(-np.inf,2*m)]
    high=np.r_[f0+f_bounds,5*a0+2,np.repeat(np.inf,2*m)]
    ys=max(np.linalg.norm(y),1e-12)

    def residual(params,jac=False):
        f,a,b,c=np.split(params,4)
        r,v=basis(f,a)
        if jac:
            return np.column_stack([(2*np.pi*T[:,None])*(v*b-r*c),-T[:,None]*(r*b+v*c),r,v])/ys
        return (r@b+v@c-y)/ys

    opt=least_squares(residual,init,jac=lambda p:residual(p,True),bounds=(low,high),
                      x_scale=np.r_[np.full(m,.5),np.maximum(1.,a0),np.full(2*m,max(np.max(abs(coeff)),1e-3))],
                      max_nfev=35,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    f,a,b,c=np.split(opt.x,4)
    wn=np.hypot(2*np.pi*f,a)
    boundary=bool(np.any(opt.active_mask[:2*m]))
    valid=bool(opt.success and not boundary and np.isfinite(opt.x).all())
    return dict(valid=valid,status=int(opt.status),boundary=boundary,evals=int(opt.nfev),rmse=float(np.linalg.norm(opt.fun)),
                f=wn/(2*np.pi),z=a/wn)


def peak_result(w,t):
    spec=np.abs(np.fft.rfft(w))
    dominant=float(FREQ[np.flatnonzero(BAND)[np.argmax(spec[BAND])]])
    if len(t['f'])<2:
        return dominant,None,None
    j=int(np.argmin(np.diff(t['fd'])))
    pair=t['fd'][j:j+2]
    if np.diff(pair)[0]>LOCK['near_gap_hz']:
        return dominant,None,None
    pk,_=find_peaks(spec)
    pk=pk[BAND[pk]]
    # Distinct local spectral maxima in disjoint windows about the known near pair.
    half=min(1.,float(np.diff(pair)[0])*.49)
    a,b=[pk[abs(FREQ[pk]-f)<=half] for f in pair]
    found=bool(len(a)>0 and len(b)>0)
    return dominant,found,float(np.diff(pair)[0])


def key_row(record):
    return {k:record[k] for k in ('case_id','structure_sha256','sample_id','noise_id')}


def mechanical(d):
    q=d['q']
    clean=q['clean']
    truths=[truth(m) for m in d['meta']]
    for i,t in enumerate(truths):
        z=np.linalg.norm(t['wave']-clean[i])/np.linalg.norm(clean[i])
        assert z<5e-8,(i,z)
        # Prove the clean and metadata encode a synthetic known force.
        assert np.isfinite(t['impulse']) and abs(t['impulse'])>0
    cleanenv=envelope(clean)
    clean_frfs=(SCALE*np.fft.rfft(clean,axis=-1)[:,BAND]) / (FS*np.array([t['impulse'] for t in truths])[:,None])
    clean_fit={}
    cached={}
    for i,t in enumerate(truths):
        ix=str(q['sample_id'][i])
        if ix not in clean_fit:
            clean_fit[ix]=fit_local(clean[i],t)
        cached[(ix,digest(clean[i]))]=clean_fit[ix]
    metrics,components,mode_rows,fail=[],[],[],[]
    settings=read(ROOT/'configs/ANALYSIS_LOCK.json')
    for scope,net,tr,rs in [('unconditional',d['n']['q'],d['t']['q'],d['rows']['FROZEN_T0_UNCONDITIONAL_SCORE']),
                             ('pivot',d['pn']['q'],d['p']['qy'],d['rows']['FROZEN_T0_PIVOT_SCORE'])]:
        for j,(pred,ref) in enumerate(zip(net,tr,strict=True)):
            sidx=j if scope=='unconditional' else j//2
            s=q['sigma'][sidx]
            query=q['u'][sidx].astype(float)
            dtheta=query+s*pred
            dref=query+s*ref
            for i,t in enumerate(truths):
                record=rs[j*64+i]
                inp=dict(**key_row(record),scope=scope,sigma=s,tau=record.get('tau'),coverage=record.get('coverage'))
                err=dtheta[i]-dref[i]
                wave_ref=dref[i]
                x=clean[i]
                f0=clean_frfs[i]
                wave_results=[]
                clean_peak,clean_near,pair_gap=peak_result(x,t)
                for kind,w in [('clean',x),('reference',wave_ref),('T0',dtheta[i])]:
                    fit_key=(record['sample_id'],digest(w))
                    if fit_key not in cached:
                        cached[fit_key]=fit_local(w,t)
                    fit=cached[fit_key]
                    coeff=np.linalg.lstsq(t['sine'],w,rcond=None)[0]
                    wferr=w-x
                    we=envelope(w)-cleanenv[i]
                    peak,near,_=peak_result(w,t)
                    valid=fit['valid']
                    if not valid:
                        fail.append(dict(inp,source=kind,solver_status=fit['status'],bound_hit=fit['boundary'],nfev=fit['evals']))
                    weak=t['weak']
                    for k in range(len(coeff)):
                        mode_rows.append(dict(inp,source=kind,mode=k,true_f_hz=t['f'][k],true_damping=t['z'][k],
                            weak=bool(weak[k]),true_sine_coeff=t['coeff'][k],fixed_truth_basis_fit_coeff=coeff[k],
                            fitted_f_hz=fit['f'][k] if valid else None,
                            fitted_damping=fit['z'][k] if valid else None,fit_success=valid))
                    dur=end_energy(x)
                    wdur=end_energy(w)
                    item=dict(inp,source=kind,q_mse=float(np.mean((pred[i]-ref[i])**2)),
                        waveform_mse=rms2(wferr),waveform_relative_mse=rel(wferr,x),
                        envelope_rms=np.sqrt(rms2(we)),envelope_relative_mse=rel(we,cleanenv[i]),energy_t90_error_s=None if wdur is None else wdur-dur,
                        dominant_spectral_peak_hz=peak,dominant_peak_abs_error_hz=abs(peak-clean_peak),
                        weak_sine_coeff_relative_mse=rel((coeff-t['coeff'])[weak],t['coeff'][weak]) if weak.any() else None,
                        known_pair_gap_hz=pair_gap,near_pair_distinct_spectral_peaks=near,
                        clean_near_pair_peaks=clean_near,fit_success=valid,fit_status=fit['status'],fit_bound_hit=fit['boundary'],
                        local_frequency_mae_hz=float(np.mean(abs(fit['f']-t['f']))) if valid else None,
                        local_damping_mae=float(np.mean(abs(fit['z']-t['z']))) if valid else None,
                        force_valid_points=int(BAND.sum()),impulse_area=t['impulse'],
                        complex_frf_relative_mse=rel(SCALE*np.fft.rfft(wferr)[BAND]/(FS*t['impulse']),f0))
                    metrics.append(item)
                    wave_results.append(item)
                for bank,b in enumerate(d['t']['basis']):
                    p=err@b
                    projected=np.column_stack([b*p, err-p@b.T])
                    np.testing.assert_allclose(projected.sum(axis=1),err,rtol=0,atol=1e-12)
                    for k,name in enumerate((*AXES,'five_direction_complement')):
                        v=projected[:,k]
                        coeff=np.linalg.lstsq(t['sine'],v,rcond=None)[0]
                        delta_env=envelope(wave_ref+v)-envelope(wave_ref)
                        components.append(dict(inp,bank=bank,direction=name,delta_D_mse=rms2(v),
                          projected_q_error_power=rms2(v)/s**2,frf_delta_relative_mse=rel(SCALE*np.fft.rfft(v)[BAND]/(FS*t['impulse']),f0),
                          weak_coeff_delta_relative_mse=rel(coeff[t['weak']],t['coeff'][t['weak']]) if t['weak'].any() else None,
                          envelope_counterpart_delta_relative_mse=rel(delta_env,cleanenv[i]),
                          observed_T0_dominant_delta=wave_results[2]['dominant_peak_abs_error_hz']-wave_results[1]['dominant_peak_abs_error_hz'],
                          observed_T0_near_pair_peaks=wave_results[2]['near_pair_distinct_spectral_peaks']))
    table('results/MECHANICAL_TASK_METRICS.csv',metrics)
    table('results/MECHANICAL_DIRECTION_TRANSFER.csv',components)
    table('results/MECHANICAL_MODE_FITS.csv',mode_rows)
    if fail:
        table('results/MECHANICAL_FIT_FAILURES.csv',fail)
    return report(metrics,components,fail)


def report(metrics,components,fail):
    bundles=defaultdict(list)
    for r in metrics:
        bundles[r['scope'],r['sigma'],r['tau'],r['source']].append(r)
    summary=[]
    for (scope,s,tau,who),a in bundles.items():
        stat=dict(scope=scope,sigma=s,tau=tau,source=who,n=len(a),parents=len({r['structure_sha256'] for r in a}),
                  fit_failures=sum(not r['fit_success'] for r in a),
                  near_eligible=sum(r['known_pair_gap_hz'] is not None for r in a),
                  near_peaks_resolved=sum(r['near_pair_distinct_spectral_peaks'] is True for r in a))
        for field in ('waveform_mse','envelope_relative_mse','complex_frf_relative_mse','weak_sine_coeff_relative_mse',
                      'dominant_peak_abs_error_hz','local_frequency_mae_hz','local_damping_mae'):
            xs=[r[field] for r in a if r[field] is not None]
            stat[field+'_valid']=len(xs)
            stat[field+'_mean']=float(np.mean(xs)) if xs else None
            stat[field+'_median']=float(np.median(xs)) if xs else None
            if field in ('waveform_mse','envelope_relative_mse','complex_frf_relative_mse','weak_sine_coeff_relative_mse'):
                other=bundles[scope,s,tau,'reference']
                ok=np.array([r[field] is not None and y[field] is not None for r,y in zip(a,other,strict=True)])
                ids=np.array([r['structure_sha256'] for r in a])[ok]
                vals=np.array([r[field]-y[field] for r,y,o in zip(a,other,ok,strict=True) if o])
                lo,hi=interval(vals,clusters(ids))
                stat[field+'_delta_ref_ci_low']=lo;stat[field+'_delta_ref_ci_high']=hi
        summary.append(stat)
    table('results/MECHANICAL_TASK_SUMMARY.csv',summary)
    p=[r for r in summary if r['scope']=='unconditional' and r['sigma'] in (.003,.05,.7,1.) and r['source'] in ('reference','T0')]
    trs=defaultdict(list)
    for r in components:
        if r['scope']=='unconditional':
            trs[r['sigma'],r['bank'],r['direction']].append(r)
    transfer=[]
    for (s,k,a),xs in trs.items():
        row=dict(sigma=s,bank=k,direction=a,n=len(xs))
        for f in ('frf_delta_relative_mse','weak_coeff_delta_relative_mse','envelope_counterpart_delta_relative_mse'):
            values=[x[f] for x in xs if x[f] is not None]
            row[f+'_median']=float(np.median(values)) if values else None
            row[f+'_mean']=float(np.mean(values)) if values else None
        transfer.append(row)
    table('results/MECHANICAL_DIRECTION_TRANSFER_SUMMARY.csv',transfer)
    put('reports/SCORE_TO_MECHANICAL_METRICS.md','# 从 Score 到机械任务读出\n\n'+
        '对保存的输入，D=u+σq；分别评价 clean、训练先验参考和 T0。波形为 2048 点平均；包络用 Hilbert 幅值后固定 33 样本平滑。能量 t90 是累计能量到 90% 的时刻。Dominant peak 使用 10–220 Hz 频带的固定矩形窗 FFT。近频检测统计两个真值阻尼频率的互不重叠容差窗内是否各存在局部谱峰，clean 不可辨也保留。局部频率和阻尼拟合使用同一有界 damped-sine 拟合，已知真实模态数和初始化，仅量化局部参数偏移。未收敛或极点触及边界单独计作失败，失败条目不参与误差均值但保留在分母和逐例表。弱模态系数使用真值频率/阻尼固定正弦字典，属于 oracle 诊断。\n\n'+
        f'合成力输入由 J_eff=J×gain 和生成器恢复，f[0]=512 J_eff，其余为零。已逐条验证元数据重建的 clean 波形。FRF=FFT(响应×SCALE)/(512 J_eff)，力与信号均为矩形窗，10–220 Hz 的频点激励全部有效。此处只比较有限采样合成 FRF。共 {len(fail)} 条极点识别记录失败（包含重复 clean 对照记录），保留逐例位置。\n\n'+
        md_table(['σ','输出','波形 MSE','复 FRF 相对 MSE 中位数','弱系数相对 MSE 中位数','近频成功/适用','拟合失败'],
           [(r['sigma'],r['source'],printnum(r['waveform_mse_mean']),printnum(r['complex_frf_relative_mse_median']),
              printnum(r['weak_sine_coeff_relative_mse_median']),f'{r["near_peaks_resolved"]}/{r["near_eligible"]}',r['fit_failures']) for r in p])+
        '\n\n方向单独投影 σe 后直接计算对复 FRF 和固定系数的传播，并叠加到参考 D 测包络变化。各方向的频带/系数能量存在交叉项。近频峰值、衰减和局部极点指标依赖全波形，结果不为单一方向建立因果。\n\n[逐例结果](../results/MECHANICAL_TASK_METRICS.csv) · [方向传播](../results/MECHANICAL_DIRECTION_TRANSFER_SUMMARY.csv) · [模态拟合](../results/MECHANICAL_MODE_FITS.csv)\n')
    return summary,transfer
