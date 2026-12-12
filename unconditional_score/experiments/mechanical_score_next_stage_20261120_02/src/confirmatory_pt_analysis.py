from scipy.stats import binomtest,spearmanr
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from next_io import *
from attribution_statistics import AXES,projections
from reference_training_prior import TrainingPrior

PT_LOCK=dict(primary_sigmas=[.003,.7,1.],primary_axis='phase_quadrature',
     direction_family='24 one-sided phase-versus-other-axis tests (3 scales x 2 banks x 4 contrasts), Holm 0.05, parent paired mean differences',
     direction_null='zero mean with sign symmetry for label/sign randomization; errors within parent kept together',
     confirmatory_limit='same archived panel as exploratory selection; retrospective paired reassessment, no independent confirmation',
     boot_seed=2026113981,sign_seed=2026113982,sign_draws=49999,
     scan=[.0015,.002,.0025,.0028,.003,.0032,.0035,.004,.005,.006,.008,.01,.015,.02,.03,.05,.075,.1,.15,.2,.3,.4,.7,1.],
     scan_ess_transition_cut=1.01,mechanical_primary=['complex_frf','weak_sine_coeff','near_clean_consistency','pole_failure','t90'],
     mechanical_multiplicity='separate 10 paired two-sided tests across 5 outcomes x 2 high scales; Holm 0.05; no cross-family inferential pooling',
     failure_policy='separate failure risk, complete pair success conditional fit errors, failure-worst order win/loss/tie',
     high_covariates='parent log clean RMS, mode count, log slowest decay; Pearson partial correlation of ranked variables, descriptive')


def holm(p):
    p=np.asarray(p)
    order=np.argsort(p)
    a=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])
    out=np.empty_like(p)
    out[order]=np.minimum(a,1)
    return out


def sign_p(parent_effect,seed,two=False):
    if len(parent_effect)<2:return 1.
    rr=np.random.default_rng(seed)
    signs=rr.integers(0,2,size=(PT_LOCK['sign_draws'],len(parent_effect)),dtype=np.int8)*2-1
    draws=signs@parent_effect
    value=parent_effect.sum()
    k=np.count_nonzero(abs(draws)>=abs(value)-1e-14) if two else np.count_nonzero(draws>=value-1e-14)
    return float((1+k)/(1+len(draws)))


def direction_a(d):
    q,e=d['q'],d['net']['error']
    pro,basis_info=projections(d['ref']['basis'],d['templates'])
    gg=bins(q['structure_sha256'])
    orig={(float(x['sigma']),int(x['bank']),x['direction']):x
          for x in read_rows(ATTR/'results/UNCONDITIONAL_DIRECTION_METRICS.csv')}
    rows,tests=[],[]
    for j,s in enumerate(q['sigma']):
        data={}
        ambient=np.mean(e[j]**2,axis=1)*e.shape[-1]
        for k,name,b,comp in pro:
            v=e[j] if b is None else e[j]-(e[j]@b)@b.T if comp else e[j]@b
            rank=e.shape[-1] if b is None else e.shape[-1]-b.shape[1] if comp else b.shape[1]
            energies=np.sum(v*v,axis=1)
            mse=energies/rank
            lo,hi=ci(mse,gg,PT_LOCK['boot_seed'])
            r=orig[s,k,name]
            metrics=dict(mse=float(mse.mean()),energy_sum=float(energies.sum()),bias_norm=float(np.linalg.norm(v.mean(axis=0))))
            for key,vx in metrics.items():
                assert np.isclose(vx,float(r[key]),atol=1e-12,rtol=1e-11),(s,k,name,key)
            row=dict(sigma=float(s),bank=k,direction=name,rank=rank,**metrics,
                    error_energy_fraction=float(energies.sum()/ambient.sum()),ci_lo=lo,ci_hi=hi)
            if k>=0:row.update(basis_condition=basis_info[k]['basis_condition'],max_orthogonality_error=basis_info[k]['orthogonality_max'],
                              template_span_condition=basis_info[k]['template_span_cond'])
            data[k,name]=(mse,energies,row)
            rows.append(row)
        for k in (0,1):
            for a,c in [('five_direction_span','five_direction_complement'),('template_span','template_span_complement')]:
                gap=float(np.max(abs(data[k,a][1]+data[k,c][1]-ambient)))
                assert gap<1e-10
                data[k,c][2]['energy_closure_max_per_query']=gap
            if s in PT_LOCK['primary_sigmas']:
                phase=data[k,'phase_quadrature'][0]
                for ax in AXES:
                    if ax=='phase_quadrature':continue
                    diff=phase-data[k,ax][0]
                    cluster=np.array([diff[g].mean() for g in gg])
                    lo,hi=ci(diff,gg,PT_LOCK['boot_seed'])
                    tests.append(dict(sigma=float(s),bank=k,contrast=ax,phase_minus_other=float(diff.mean()),ci_lo=lo,ci_hi=hi,
                           p_raw=sign_p(cluster,PT_LOCK['sign_seed']+len(tests))))
    for row,p in zip(tests,holm([r['p_raw'] for r in tests]),strict=True):
        row.update(p_holm=float(p),pass_holm=bool(p<.05 and row['phase_minus_other']>0))
    table('results/CONFIRMATORY_DIRECTION_METRICS.csv',rows)
    table('results/CONFIRMATORY_DIRECTION_TESTS.csv',tests)
    picked=[r for r in rows if r['sigma'] in PT_LOCK['primary_sigmas'] and r['direction'] in
          ('phase_quadrature','five_direction_span','five_direction_complement','template_span_complement')]
    put('reports/CONFIRMATORY_DIRECTION_REPORT.md','# 固定训练先验方向复核\n\n'+
        '与旧表逐项对账。每维 MSE 分母是结构噪声记录数乘投影秩。bias 是跨例向量均值范数。各行区间按簇重抽，两份噪声共同保留。预先锁定的 24 个父结构配对相位优势检验以 Holm 控制，原始统计量及单项区间另存。同一面板曾用于探索性选择，故校正的重新检验不能提供独立结构确认。\n\n'+
        md_table(['σ','库','子空间','秩','每维 MSE','总误差能量占比'],[(r['sigma'],r['bank'],r['direction'],r['rank'],printnum(r['mse']),printnum(r['error_energy_fraction'])) for r in picked])+
        '\n\n'+md_table(['σ','库','Holm 后相位优于轴数（/4）'],
            [(s,k,sum(r['pass_holm'] for r in tests if r['sigma']==s and r['bank']==k)) for s in PT_LOCK['primary_sigmas'] for k in (0,1)])+
        '\n\n[风险](../results/CONFIRMATORY_DIRECTION_METRICS.csv) · [检验](../results/CONFIRMATORY_DIRECTION_TESTS.csv)\n')
    return rows,tests


def low_b(d):
    q=d['q'];x=d['x'].astype(float)
    ref=TrainingPrior(x)
    b=d['ref']['basis']
    rows,cur,summary=[],[],[]
    for s in PT_LOCK['scan']:
        u=(q['clean']+s*q['epsilon']).astype('float32').astype('float64')
        sq=cdist(u,x,'sqeuclidean')
        logk=-sq/(2*s*s)
        lsh=logk-logk.max(axis=1,keepdims=True)
        pp=np.exp(lsh-logsumexp(lsh,axis=1,keepdims=True))
        ans=ref.moments(u,s,logk)
        np.testing.assert_allclose(ans.modal_mass,pp,atol=5e-11,rtol=1e-10)
        for i,p in enumerate(pp):
            ii=np.argsort(sq[i])[:2]
            pp0=p[p>0]
            ess=1/np.sum(p*p)
            en=-np.sum(pp0*np.log(pp0))
            row=dict(sigma=s,scope='inside' if s>=.003 else 'below_training',structure_sha256=q['structure_sha256'][i],
                     sample_id=q['sample_id'][i],noise_position=i,repeat=i%2,map_index=int(ii[0]),
                     map_hits=bool(ii[0]==q['support_index'][i]),max_mass=float(p[ii[0]]),entropy=float(en),ess=float(ess),
                     top_two_log_kernel_gap=float(logk[i,ii[0]]-logk[i,ii[1]]),nearest_l2=float(np.sqrt(sq[i,ii[0]])),
                     q_rms=float(np.sqrt(np.mean(ans.q[i]**2))))
            rows.append(row)
            # The absolute underflow tail contributes zero at machine precision.
            m=p>0
            xx=x[m]-ans.mean[i]
            w=p[m]
            trace=float(np.sum(w*np.sum(xx*xx,axis=1)))
            for k,v in enumerate(b):
                xp=xx@v
                covv=xx.T@(w[:,None]*xp)
                jv=-v/s+covv/(s**3)
                ray=np.sum(v*jv,axis=0)
                for l,name in enumerate(AXES):
                    cur.append(dict(sigma=s,noise_position=i,structure_sha256=q['structure_sha256'][i],
                        bank=k,direction=name,q_jacobian_rayleigh=float(ray[l]),q_jacobian_jvp_norm=float(np.linalg.norm(jv[:,l])),
                        posterior_variance_trace=trace))
                comp=(-1/s+(trace-float(np.sum(w*np.sum(xp*xp,axis=1))))/(s**3*(u.shape[-1]-v.shape[1])))
                cur.append(dict(sigma=s,noise_position=i,structure_sha256=q['structure_sha256'][i],bank=k,
                     direction='five_direction_complement',q_jacobian_rayleigh=comp,q_jacobian_jvp_norm=None,posterior_variance_trace=trace))
        subset=rows[-64:]
        summary.append(dict(sigma=s,median_ess=float(np.median([r['ess'] for r in subset])),max_ess=max(r['ess'] for r in subset),
            above_ess_cut=sum(r['ess']>PT_LOCK['scan_ess_transition_cut'] for r in subset),
            repeat0=sum(r['ess']>PT_LOCK['scan_ess_transition_cut'] and r['repeat']==0 for r in subset),
            repeat1=sum(r['ess']>PT_LOCK['scan_ess_transition_cut'] and r['repeat']==1 for r in subset),
            hits=sum(r['map_hits'] for r in subset)))
    table('results/LOW_SIGMA_POSTERIOR_GEOMETRY.csv',rows)
    table('results/LOW_SIGMA_REFERENCE_CURVATURE.csv',cur)
    table('results/LOW_SIGMA_SCAN_SUMMARY.csv',summary)
    first=next((r['sigma'] for r in summary if r['above_ess_cut']),None)
    both=next((r['sigma'] for r in summary if r['repeat0'] and r['repeat1']),None)
    put('reports/LOW_SIGMA_REGIME_MAP.md','# 仅参考后验几何\n\n'+
        f'预先锁定 {len(summary)} 档，重复使用封存 clean 和两噪声实现，模型查询 0 次。J_q=-I/σ+Cov(X|u)/σ³，保存单轴 Rayleigh 和 Jv 范数，补空间保存平均迹。ESS>1.01 首次出现于 σ={first}，两个重复组均出现的第一档为 σ={both}。这是固定有限先验上的几何描述。\n\n'+
        md_table(['σ','ESS 中位数','最大 ESS','越过 1.01（/64）','重复 0','重复 1','MAP 命中'],
                  [(r['sigma'],printnum(r['median_ess']),printnum(r['max_ess']),r['above_ess_cut'],r['repeat0'],r['repeat1'],r['hits']) for r in summary])+
        '\n\n[几何](../results/LOW_SIGMA_POSTERIOR_GEOMETRY.csv) · [曲率](../results/LOW_SIGMA_REFERENCE_CURVATURE.csv)\n')
    return dict(first_transition=first,both_repeats_transition=both,summary=summary)


def high_c(d):
    geo=read_rows(ATTR/'results/ERROR_VS_POSTERIOR_GEOMETRY.csv')
    v=[r for r in geo if float(r['sigma'])==.7]
    assert len(v)==64
    e=d['net']['error']
    g=bins(d['q']['structure_sha256'])
    x,y=e[-2],e[-1]
    dx=np.mean(y*y-x*x,axis=1)
    norms=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    cos=np.sum(x*y,axis=1)/norms
    rows=[]
    mechanics=read_rows(ATTR/'results/MECHANICAL_TASK_METRICS.csv')
    mt={(float(r['sigma']),r['case_id'].split('-')[1]):r for r in mechanics
       if r['scope']=='unconditional' and r['source']=='T0' and float(r['sigma']) in (.7,1.)}
    for ix in g:
        a=v[ix[0]]
        row=dict(structure_sha256=a['structure_sha256'],delta=float(dx[ix].mean()),
              error_rotation_cosine=float(cos[ix].mean()),norm_ratio=float(np.linalg.norm(y[ix])/np.linalg.norm(x[ix])),
              branch=a['branch'],mode_count=int(a['mode_count']),clean_rms=float(a['clean_rms']),
              decay_s=float(a['slowest_time_constant_s']),near_pair=a['near_pair']=='True',
              closest_gap_hz=float(a['closest_natural_pair_hz']) if a['closest_natural_pair_hz'] else None)
        for metric in ['complex_frf_relative_mse','weak_sine_coeff_relative_mse','energy_t90_error_s','fit_success']:
            pairs=[(mt[.7,f'Q{i:03}'][metric],mt[1.,f'Q{i:03}'][metric]) for i in ix]
            z=[(float(b)-float(a)) if metric!='fit_success' else int(b!='True')-int(a!='True') for a,b in pairs if a and b]
            row[metric+'_delta']=float(np.mean(z)) if z else None
        for bank,b in enumerate(d['ref']['basis']):
            p=x[ix]@b;q=y[ix]@b
            for k,ax in enumerate(AXES):row[f'bank{bank}_{ax}_delta']=float(np.mean(q[:,k]**2-p[:,k]**2))
            row[f'bank{bank}_comp_delta']=float((np.sum(y[ix]**2-x[ix]**2)-np.sum(q*q-p*p))/(len(ix)*(2048-5)))
        rows.append(row)
    vals=np.asarray([r['delta'] for r in rows])
    at=int(np.sum(vals>0))
    bi=binomtest(at,len(vals)).proportion_ci()
    lo,hi=ci(dx,g,PT_LOCK['boot_seed'])
    lo1,hi1=float(np.min((vals.sum()-vals)/(len(vals)-1))),float(np.max((vals.sum()-vals)/(len(vals)-1)))
    corr=[]
    keys=('mode_count','clean_rms','decay_s','closest_gap_hz','near_pair','complex_frf_relative_mse_delta',
          'weak_sine_coeff_relative_mse_delta','energy_t90_error_s_delta','fit_success_delta')
    from scipy.stats import rankdata
    for field in keys:
        sub=[r for r in rows if r[field] is not None]
        yv=np.array([r['delta'] for r in sub]);vv=np.array([r[field] for r in sub],dtype=float)
        raw=spearmanr(vv,yv).statistic if np.ptp(vv)>0 else np.nan
        ctrl=[k for k in ('mode_count','clean_rms','decay_s') if k!=field]
        adjust=np.column_stack([np.ones(len(sub)),*[rankdata([r[k] for r in sub]) for k in ctrl]])
        rank=np.column_stack([rankdata(vv),rankdata(yv)])
        resid=rank-adjust@np.linalg.lstsq(adjust,rank,rcond=None)[0]
        value=float(np.corrcoef(resid.T)[0,1]) if np.all(np.std(resid,axis=0)>1e-10) else np.nan
        corr.append(dict(factor=field,n=len(sub),spearman=None if not np.isfinite(raw) else float(raw),
                         partial_rank_corr=None if not np.isfinite(value) else value,controls='+'.join(ctrl)))
    table('results/HIGH_SIGMA_PAIRED_PARENT.csv',rows)
    table('results/HIGH_SIGMA_PARENT_ASSOCIATIONS.csv',corr)
    out=dict(delta=float(vals.mean()),parents_increase=at,binomial_ci=[float(bi.low),float(bi.high)],cluster_ci=[lo,hi],
             lopo=[lo1,hi1],median_rotation=float(np.median([r['error_rotation_cosine'] for r in rows])),
             median_norm_ratio=float(np.median([r['norm_ratio'] for r in rows])))
    save('results/HIGH_SIGMA_SUMMARY.json',out)
    put('reports/HIGH_SIGMA_MECHANISM.md','# 高尺度父结构配对\n\n'+
        f'同 clean 和噪声向量跨 σ 比较，{at}/32 个父结构误差升高，精确二项区间 [{bi.low:.5g},{bi.high:.5g}]。MSE 均值差 {out["delta"]:.6g}，父结构簇区间 [{lo:.6g},{hi:.6g}]，单父剔除范围 [{lo1:.6g},{hi1:.6g}]。误差向量余弦中位数 {out["median_rotation"]:.5g}，范数比中位数 {out["median_norm_ratio"]:.5g}。\n\n'+
        md_table(['变量','父结构数','秩相关','控制尺度内元数据后秩相关'],[(r['factor'],r['n'],printnum(r['spearman']),printnum(r['partial_rank_corr'])) for r in corr])+
        '\n\n秩相关按实际父结构身份配对，控制项是幅值、模态数和衰减元数据。没有操纵网络或先验，不能在 embedding 和噪声几何之间归因。\n\n[逐父](../results/HIGH_SIGMA_PAIRED_PARENT.csv)\n')
    return out,corr
