from collections import defaultdict
from next_io import *
from confirmatory_pt_analysis import PT_LOCK,holm,sign_p
from mechanical_attribution import truth,BAND,FS,SCALE,end_energy,fit_local,peak_result


MECH={'complex_frf':'complex_frf_relative_mse','weak_sine_coeff':'weak_coeff_relative_mse',
      'near_clean_consistency':'near_clean_mismatch','pole_failure':'fit_failure','t90':'t90_abs_error_s'}


def metrics(w,x,t):
    f=lambda v: SCALE*np.fft.rfft(v)[BAND]/(FS*t['impulse'])
    a,b=f(w),f(x)
    power=np.abs(b)**2
    z=power.sum()
    complex_mse=float(np.sum(np.abs(a-b)**2)/z)
    amp_mse=float(np.sum((np.abs(a)-np.abs(b))**2)/z)
    live=(np.abs(b)>1e-6*np.max(np.abs(b)))&(np.abs(a)>1e-6*np.max(np.abs(b)))
    angle=np.angle(a[live]*b[live].conj())
    phase=float(np.sqrt(np.sum(power[live]*angle**2)/power[live].sum())) if live.any() else None
    _,peaks,gap=peak_result(w,t)
    _,base,_=peak_result(x,t)
    coeff=np.linalg.lstsq(t['sine'],w,rcond=None)[0]
    weak=t['weak']
    coefferr=float(np.sum((coeff-t['coeff'])[weak]**2)/np.sum(t['coeff'][weak]**2)) if np.any(weak) else None
    return dict(complex_frf_relative_mse=complex_mse,frf_amplitude_relative_mse=amp_mse,frf_phase_weighted_rms_rad=phase,
                frf_phase_weight_coverage=float(power[live].sum()/z),weak_coeff_relative_mse=coefferr,
                t90_abs_error_s=abs(end_energy(w)-end_energy(x)),near_eligible=gap is not None,near_detects=peaks,
                clean_near_detects=base,near_clean_mismatch=None if base is None else int(base!=peaks),
                false_double_peak=None if base is None else int(not base and peaks),
                lost_clean_double_peak=None if base is None else int(base and not peaks))


def d_metrics(d):
    q=d['q']
    meta=[json.loads(v) for v in (PILOT/'DATA/train.jsonl').read_text(encoding='utf8').splitlines()]
    truth_list=[truth(meta[i]) for i in q['support_index']]
    old={(r['case_id'],r['source']):r for r in read_rows(ATTR/'results/MECHANICAL_TASK_METRICS.csv') if r['scope']=='unconditional'}
    records,summary,terminal=[],[],[]
    cases=defaultdict(list)
    fit_memory={}
    for j,s in enumerate(q['sigma']):
        for i,t in enumerate(truth_list):
            x=q['clean'][i]
            u=q['u'][j,i].astype(float)
            for arm,w in [('clean',x),('reference',u+s*d['ref']['q'][j,i]),('T0',u+s*d['net']['q'][j,i])]:
                tag=(q['sample_id'][i],digest(w))
                if tag not in fit_memory:fit_memory[tag]=fit_local(w,t)
                fit=fit_memory[tag]
                valid=fit['valid']
                a=metrics(w,x,t)
                case=d['ref']['case_id'][j,i]
                prev=old[case,arm]
                assert valid==(prev['fit_success']=='True'),(case,arm)
                assert np.isclose(a['complex_frf_relative_mse'],float(prev['complex_frf_relative_mse']),rtol=1e-10,atol=1e-18)
                rec=dict(sigma=float(s),case_id=case,structure_sha256=q['structure_sha256'][i],arm=arm,
                    **a,fit_failure=int(not valid),fit_status=fit['status'],fit_bound_hit=fit['boundary'],
                    fit_frequency_mae_hz=float(np.mean(abs(fit['f']-t['f']))) if valid else None,
                    fit_damping_mae=float(np.mean(abs(fit['z']-t['z']))) if valid else None)
                cases[s,arm].append(rec);records.append(rec)
    test_rows=[]
    seed=PT_LOCK['boot_seed']
    for s in q['sigma']:
        ref,pred,clean=(cases[s,k] for k in ('reference','T0','clean'))
        for arm,rows in [('clean',clean),('reference',ref),('T0',pred)]:
            for field in (*MECH.values(),'frf_amplitude_relative_mse','frf_phase_weighted_rms_rad','fit_frequency_mae_hz','fit_damping_mae'):
                valid=[a for a in rows if a[field] is not None]
                vals=np.asarray([a[field] for a in valid],dtype=float)
                ids=np.array([a['structure_sha256'] for a in valid])
                lo,hi=ci(vals,bins(ids),seed)
                sr=dict(sigma=float(s),arm=arm,metric=field,n_eligible=len(valid),n_total=len(rows),
                        mean=float(vals.mean()) if len(vals) else None,median=float(np.median(vals)) if len(vals) else None,
                        p90=float(np.quantile(vals,.9)) if len(vals) else None,ci_lo=lo,ci_hi=hi)
                summary.append(sr)
        wins=loss=ties=fail_both=0
        for a,b in zip(pred,ref,strict=True):
            if a['fit_failure'] and b['fit_failure']:
                ties+=1;fail_both+=1
            elif a['fit_failure']!=b['fit_failure']:
                wins+=int(a['fit_failure']<b['fit_failure']);loss+=int(a['fit_failure']>b['fit_failure'])
            elif abs(a['fit_frequency_mae_hz']-b['fit_frequency_mae_hz'])<=1e-9:
                ties+=1
            else:
                wins+=int(a['fit_frequency_mae_hz']<b['fit_frequency_mae_hz'])
                loss+=int(a['fit_frequency_mae_hz']>b['fit_frequency_mae_hz'])
        terminal.append(dict(sigma=float(s),T0_wins=wins,T0_losses=loss,ties=ties,both_fail=fail_both,
                             ref_clean_near_agree=sum(r['near_clean_mismatch']==0 for r in ref),
                             t0_clean_near_agree=sum(r['near_clean_mismatch']==0 for r in pred),
                             near_eligible=sum(r['near_eligible'] for r in pred),
                             t0_false_double_peaks=sum(r['false_double_peak']==1 for r in pred),
                             t0_lost_clean_double_peaks=sum(r['lost_clean_double_peak']==1 for r in pred)))
        for field in (*MECH.values(),'fit_frequency_mae_hz','fit_damping_mae'):
            paired=[(a,b) for a,b in zip(pred,ref,strict=True) if a[field] is not None and b[field] is not None]
            vals=np.array([a[field]-b[field] for a,b in paired])
            ids=np.array([a['structure_sha256'] for a,_ in paired])
            grp=bins(ids)
            lo,hi=ci(vals,grp,seed)
            test_rows.append(dict(sigma=float(s),metric=field,n_paired_valid=len(vals),n_total=64,
               T0_minus_reference=float(vals.mean()) if len(vals) else None,ci_lo=lo,ci_hi=hi,
               p_raw=sign_p(np.array([vals[ix].mean() for ix in grp]),PT_LOCK['sign_seed']+len(test_rows),two=True)
               if s in (.7,1.) and field in MECH.values() else None))
    prim=[r for r in test_rows if r['p_raw'] is not None]
    for r,p in zip(prim,holm([x['p_raw'] for x in prim]),strict=True):r['p_holm']=float(p)
    table('results/MECHANICAL_CONFIRMATORY_METRICS.csv',records)
    table('results/MECHANICAL_CONFIRMATORY_SUMMARY.csv',summary)
    table('results/MECHANICAL_CONFIRMATORY_PAIRED.csv',test_rows)
    table('results/MECHANICAL_CONFIRMATORY_COMPOSITE.csv',terminal)
    m=[r for r in summary if r['sigma'] in (.7,1.) and r['metric'] in MECH.values() and r['arm'] in ('T0','reference')]
    put('reports/MECHANICAL_CONFIRMATORY_REPORT.md','# 机械读出配对\n\n'+
        '同一合成输入力 f[0]=512×J×gain，矩形窗，10–220 Hz 激励有效，用相同实现对 clean、reference、T0 复核。复 FRF 同时分列幅值归一化 MSE 与按 clean 谱能量加权的包裹相位 RMS。相位仅在两者幅值超过 clean 峰值的 1e−6 时定义并报告覆盖。弱系数来自 oracle 正弦字典。近频主量为与 clean 判定不一致率。极点仍用相同 oracle 初始阶数和频率，失败独立计数；条件误差只用成功样本，额外用双方成功配对并给失败最差序位。\n\n'+
        md_table(['σ','输出','指标','均值','95% 下界','95% 上界','分母'],
            [(r['sigma'],r['arm'],r['metric'],printnum(r['mean']),printnum(r['ci_lo']),printnum(r['ci_hi']),r['n_eligible']) for r in m])+
        '\n\n'+md_table(['σ','近频适用','T0 一致','参考一致','T0 假双峰','T0 丢失 clean 双峰','失败最差 T0 胜/负/平'],
              [(r['sigma'],r['near_eligible'],r['t0_clean_near_agree'],r['ref_clean_near_agree'],r['t0_false_double_peaks'],
                r['t0_lost_clean_double_peaks'],f'{r["T0_wins"]}/{r["T0_losses"]}/{r["ties"]}') for r in terminal if r['sigma'] in (.003,.7,1.)])+
        '\n\n高尺度 10 项配对风险差 Holm 校正。区间以父为簇，在簇内保留两份噪声。结果来自同一已用面板。\n\n[逐例](../results/MECHANICAL_CONFIRMATORY_METRICS.csv) · [配对检验](../results/MECHANICAL_CONFIRMATORY_PAIRED.csv)\n')
    return summary,test_rows,terminal
