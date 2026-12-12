from collections import defaultdict

from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from attribution_io import *

AXES=('dominant_amplitude','phase_quadrature','weak_mode','near_pair_difference','slow_decay')
LOCK=dict(bootstrap_draws=2000,bootstrap_seed=2026113951,near_gap_hz=4.,weak_peak_fraction=.20,
          amplitude_cut_rms=.30,slow_decay_cut_s=.50,
          estimator='pointwise percentile 95%; draws by parent; exploratory direction/factor screens')


def clusters(ids):
    return [np.flatnonzero(ids==k) for k in np.unique(ids)]


def interval(a,groups,b=None):
    g=len(groups)
    if g<2:
        return (None,None)
    rng=np.random.default_rng(LOCK['bootstrap_seed'])
    draw=rng.integers(g,size=(LOCK['bootstrap_draws'],g))
    x=np.array([a[ix].sum() for ix in groups])
    y=np.array([len(ix) if b is None else b[ix].sum() for ix in groups])
    den=y[draw].sum(axis=1)
    good=den>0
    if not good.any():
        return (None,None)
    return tuple(np.quantile(x[draw].sum(axis=1)[good]/den[good],[.025,.975]).tolist())


def ratio(x,y):
    den=float(np.sum(y))
    return float(np.sum(x))/den if den>0 else None


def stats(pred,true,groups):
    e=pred-true
    e2=np.mean(e*e,axis=1)
    q2=np.mean(true*true,axis=1)
    total=float(np.sum(e*e))
    bias=e.mean(axis=0)
    variance=float(np.mean((e-bias)**2))
    bias2=float(np.mean(bias*bias))
    assert abs(bias2+variance-e2.mean())<1e-12
    lo,hi=interval(e2,groups)
    rlo,rhi=interval(e2,groups,b=q2)
    dot=np.sum(pred*true,axis=1)
    norms=np.linalg.norm(pred,axis=1)*np.linalg.norm(true,axis=1)
    good=norms>1e-15
    return dict(n=len(e),parents=len(groups),mse=float(e2.mean()),rms=float(np.sqrt(e2.mean())),
                energy_sum=total,bias_norm=float(np.linalg.norm(bias)),bias_squared_per_rank=bias2,variance_per_rank=variance,
                zero_mse=float(q2.mean()),zero_relative_mse=ratio(e2,q2),mse_ci_low=lo,mse_ci_high=hi,ratio_ci_low=rlo,ratio_ci_high=rhi,
                cosine=fnum(np.mean(dot[good]/norms[good])) if good.any() else None,n_valid_cosine=int(good.sum()),
                q_mse_p50=float(np.median(e2)),q_mse_p90=float(np.quantile(e2,.9)),q_mse_p95=float(np.quantile(e2,.95))),bias


def projections(bases,templates):
    output=[(-1,'full',None,False)]
    checks=[]
    for k,(b,h) in enumerate(zip(bases,templates,strict=True)):
        t,s,_=np.linalg.svd(h.T,full_matrices=False)
        rank=int(np.count_nonzero(s>s[0]*max(h.shape)*np.finfo(float).eps))
        assert rank>0
        orth=float(np.max(np.abs(b.T@b-np.eye(b.shape[-1]))))
        checks.append(dict(bank=k,basis_condition=float(np.linalg.cond(b)),orthogonality_max=orth,
                           template_rank=rank,template_span_cond=float(s[0]/s[rank-1])))
        assert orth<1e-12
        output.extend((k,name,b[:,ix:ix+1],False) for ix,name in enumerate(AXES))
        output.extend([(k,'five_direction_span',b,False),(k,'five_direction_complement',b,True),
                       (k,'template_span',t[:,:rank],False),(k,'template_span_complement',t[:,:rank],True)])
    return output,checks


def direction(d):
    true,pred=d['t']['q'],d['n']['q']
    basis,checks=projections(d['t']['basis'],d['banks']['templates'])
    groups=clusters(d['q']['structure_sha256'])
    rows,biases=[],[]
    for j,s in enumerate(d['q']['sigma']):
        by_bank={}
        total=float(np.sum((pred[j]-true[j])**2))
        for k,name,b,comp in basis:
            rank=true.shape[-1] if b is None else b.shape[-1] if not comp else true.shape[-1]-b.shape[-1]
            if b is None:
                x,y=pred[j],true[j]
            elif comp:
                x,y=[z-(z@b)@b.T for z in (pred[j],true[j])]
            else:
                x,y=pred[j]@b,true[j]@b
            metrics,v=stats(x,y,groups)
            # stats divides by storage coordinates; ambient-coordinate complement needs rank scaling.
            if comp:
                scale=x.shape[-1]/rank
                for field in ('mse','bias_squared_per_rank','variance_per_rank','zero_mse','mse_ci_low','mse_ci_high',
                              'q_mse_p50','q_mse_p90','q_mse_p95'):
                    metrics[field]*=scale
                metrics['rms']*=np.sqrt(scale)
            row=dict(sigma=float(s),bank=k,direction=name,rank=rank,error_energy_fraction=metrics['energy_sum']/total,
                     info_set='full signal' if k==-1 else 'fixed oracle diagnostic',**metrics)
            rows.append(row)
            by_bank[k,name]=row['energy_sum']
            biases.append(dict(sigma=s,bank=k,direction=name,rank=rank,
                   coordinates='basis' if b is not None and not comp else 'sample time grid',
                   bias_vector_json=json.dumps(v.tolist()),bias_norm=metrics['bias_norm']))
        for k in (0,1):
            for span,complement in [('five_direction_span','five_direction_complement'),('template_span','template_span_complement')]:
                assert abs(by_bank[k,span]+by_bank[k,complement]-total)<=1e-10
    table('results/UNCONDITIONAL_DIRECTION_METRICS.csv',rows)
    table('results/UNCONDITIONAL_DIRECTION_BIAS.csv',biases)
    table('results/DIRECTION_BASIS_CONDITION.csv',checks)
    top=[]
    for s in d['q']['sigma']:
        for k in (0,1):
            z=[r for r in rows if r['sigma']==s and r['bank']==k]
            peak=max((r for r in z if r['direction'] in AXES),key=lambda r:r['mse'])
            comp=next(r for r in z if r['direction']=='five_direction_complement')
            tcomp=next(r for r in z if r['direction']=='template_span_complement')
            top.append(dict(sigma=float(s),bank=k,direction=peak['direction'],largest_mechanical_axis_mse=peak['mse'],
                            diagnostic_complement_fraction=comp['error_energy_fraction'],
                            template_complement_fraction=tcomp['error_energy_fraction']))
    table('results/DIRECTION_TOP_BY_SCALE.csv',top)
    put('reports/UNCONDITIONAL_DIRECTION_DIAGNOSIS.md','# 方向分解\n\n'+
        '两套五列正交基沿用原封存数组，顺序即主导幅值、相位正交、弱模态、近频差分、慢衰减，均为固定模板来源的 oracle 诊断方向。补空间按有效秩归一化，同时保留按真实八模板张成空间求得的补空间。两种补空间均检验能量闭合。总能量占比随维数增长，按维 MSE 才可与单一方向直接比较。每个方向和尺度的区间为父结构聚类、探索性逐点区间。\n\n'+
        md_table(['σ','库','最高 MSE 五方向','每维 MSE','五方向补空间能量比','模板补空间能量比'],
           [(r['sigma'],r['bank'],r['direction'],printnum(r['largest_mechanical_axis_mse']),
             printnum(r['diagnostic_complement_fraction']),printnum(r['template_complement_fraction'])) for r in top])+
        '\n\n[方向风险](../results/UNCONDITIONAL_DIRECTION_METRICS.csv) · [bias 向量](../results/UNCONDITIONAL_DIRECTION_BIAS.csv) · [基诊断](../results/DIRECTION_BASIS_CONDITION.csv)\n')
    return rows,top


def parent_meta(m,x):
    f,z,amp=map(np.asarray,(m['f_hz'],m['zeta'],m['modal_peak_amplitude']))
    gap=float(np.min(np.diff(f))) if len(f)>1 else None
    rms=float(np.sqrt(np.mean(x*x)))
    decay=float(np.max(1/(2*np.pi*f*z)))
    return dict(branch=m['branch'],mode_count=m['m'],closest_natural_pair_hz=gap,
                near_pair=gap is not None and gap<=LOCK['near_gap_hz'],
                any_weak=bool(np.min(amp)/np.max(amp)<=LOCK['weak_peak_fraction']),
                weak_peak_fraction=float(np.min(amp)/np.max(amp)),clean_rms=rms,
                slowest_time_constant_s=decay,amplitude_group='high' if rms>=LOCK['amplitude_cut_rms'] else 'low',
                decay_group='long' if decay>=LOCK['slow_decay_cut_s'] else 'short')


def spearman(a,b):
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])


def correlation(a,b,groups):
    value=spearman(a,b)
    if value is None or len(groups)<3:
        return value,None,None
    # Rank within each resampled set; noise replicates remain together.
    rng=np.random.default_rng(LOCK['bootstrap_seed'])
    # Two rows per cluster in this panel.
    ix=np.stack(groups)[rng.integers(len(groups),size=(LOCK['bootstrap_draws'],len(groups)))].reshape(LOCK['bootstrap_draws'],-1)
    x,y=rankdata(a[ix],axis=1),rankdata(b[ix],axis=1)
    x-=x.mean(axis=1,keepdims=True);y-=y.mean(axis=1,keepdims=True)
    den=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    valid=den>0
    if not valid.any():
        return value,None,None
    v=np.sum(x*y,axis=1)[valid]/den[valid]
    return value,*np.quantile(v,[.025,.975]).tolist()


def geometry(d):
    q,t=d['q'],d['t']
    e2=np.mean(d['n']['error']**2,axis=-1)
    z2=np.mean(t['q']**2,axis=-1)
    meta=[parent_meta(m,x) for m,x in zip(d['meta'],q['clean'],strict=True)]
    groups=clusters(q['structure_sha256'])
    rows, struc, corr=[],[],[]
    for j,s in enumerate(q['sigma']):
        mass=t['modal_mass'][j]
        sq=cdist(q['u'][j],d['support'],'sqeuclidean')
        closest=np.argmin(sq,axis=1)
        np.testing.assert_array_equal(closest,t['map_index'][j])
        distances=np.sqrt(sq.min(axis=1))
        positive=mass>0
        logs=np.log(mass,out=np.zeros_like(mass),where=positive)
        entropy=-np.sum(mass*logs,axis=1)
        ess=1/np.sum(mass**2,axis=1)
        top2=np.partition(mass,-2,axis=1)[:,-2:]
        logratio=(np.partition(sq,1,axis=1)[:,1]-sq.min(axis=1))/(2*s*s)
        for i,m in enumerate(meta):
            record=d['rows']['FROZEN_T0_UNCONDITIONAL_SCORE'][j*64+i]
            row=dict(case_id=record['case_id'],sigma=float(s),structure_sha256=record['structure_sha256'],
                     support_index=record['support_index'],sample_id=record['sample_id'],noise_id=record['noise_id'],
                     nearest_support_index=int(closest[i]),map_is_generating_support=bool(closest[i]==q['support_index'][i]),
                     max_posterior_mass=float(top2[i,1]),second_cached_mass=float(top2[i,0]),
                     top_two_log_mass_ratio=float(logratio[i]),
                     top_two_mass_ratio=fnum(np.exp(logratio[i])) if logratio[i]<700 else None,
                     cached_zero_mass_terms=int(np.count_nonzero(~positive[i])),
                     posterior_entropy=float(entropy[i]),posterior_ess=float(ess[i]),
                     nearest_support_distance_l2=float(distances[i]),nearest_support_distance_scaled_rms=float(distances[i]/(np.sqrt(q['u'].shape[-1])*s)),
                     q_mse=float(e2[j,i]),error_l2=float(np.linalg.norm(d['n']['error'][j,i])),**m)
            for bank,b in enumerate(t['basis']):
                r=d['n']['error'][j,i]@b
                row.update({f'bank{bank}_{a}_error':float(v) for a,v in zip(AXES,r,strict=True)})
                row[f'bank{bank}_complement_error_rms']=float(np.linalg.norm(d['n']['error'][j,i]-r@b.T)/np.sqrt(q['u'].shape[-1]-b.shape[1]))
            rows.append(row)
        for key,values in [('max_posterior_mass',mass.max(axis=1)),('entropy',entropy),('ESS',ess),('nearest_distance',distances),
                           ('top_two_log_mass_ratio',logratio),('mode_count',[m['mode_count'] for m in meta]),
                           ('clean_rms',[m['clean_rms'] for m in meta]),('slowest_time_constant_s',[m['slowest_time_constant_s'] for m in meta])]:
            r,lo,hi=correlation(np.array(values,dtype=float),e2[j],groups)
            corr.append(dict(sigma=float(s),factor=key,spearman_rho=r,bootstrap_low=lo,bootstrap_high=hi,n=64,n_parents=len(groups)))
        strata=defaultdict(list)
        for i,m in enumerate(meta):
            for key in ('branch','mode_count','near_pair','any_weak','amplitude_group','decay_group'):
                strata[key,m[key]].append(i)
            strata['structure_sha256',str(q['structure_sha256'][i])].append(i)
        for (key,value),ii in strata.items():
            ix=np.array(ii)
            g=clusters(q['structure_sha256'][ix])
            mets,_=stats(d['n']['q'][j,ix],t['q'][j,ix],g)
            struc.append(dict(sigma=float(s),factor=key,level=value,**mets))
    table('results/ERROR_VS_POSTERIOR_GEOMETRY.csv',rows)
    table('results/ERROR_GEOMETRY_CORRELATIONS.csv',corr)
    table('results/ERROR_VS_STRUCTURE.csv',struc)
    n0=[r for r in rows if r['sigma']==.003]
    picked=[r for r in corr if r['sigma'] in (.003,.05,.7,1.) and r['factor'] in ('entropy','ESS','nearest_distance')]
    put('reports/POSTERIOR_GEOMETRY_DIAGNOSIS.md','# 后验几何与结构分层\n\n'+
        f'低尺度 σ=.003，MAP 命中生成支持点 {sum(r["map_is_generating_support"] for r in n0)}/{len(n0)}，缓存 ESS 范围 {min(r["posterior_ess"] for r in n0):.6g}–{max(r["posterior_ess"] for r in n0):.6g}。熵及 ESS 来自已归档权重，极小权重受求和尾界截断。前两项比值使用等权先验下的物理距离差，保留 log 比值，过大原比值留空。恒定变量的相关性为 NA。\n\n'+
        md_table(['σ','因素','Spearman','95% 下界','95% 上界'],
                  [(r['sigma'],r['factor'],printnum(r['spearman_rho']),printnum(r['bootstrap_low']),printnum(r['bootstrap_high'])) for r in picked])+
        '\n\n组阈值预先记录在 ANALYSIS_LOCK。两份噪声按父结构聚类。相关与分层为探索性，不能识别因果或将 σ 内部无变异解释为无影响。\n\n[后验逐例](../results/ERROR_VS_POSTERIOR_GEOMETRY.csv) · [全尺度相关](../results/ERROR_GEOMETRY_CORRELATIONS.csv) · [结构分层](../results/ERROR_VS_STRUCTURE.csv)\n')
    return rows,corr,struc


def robustness(d):
    q,t,n=d['q'],d['t'],d['n']
    parent=q['structure_sha256']
    es=np.mean(n['error']**2,axis=-1)
    zs=np.mean(t['q']**2,axis=-1)
    rows,scale,distribution=[],[],[]
    rng=np.random.default_rng(LOCK['bootstrap_seed'])
    gg=clusters(parent)
    par=np.stack([es[:,g].mean(axis=1) for g in gg],axis=1)
    for j,s in enumerate(q['sigma']):
        for i,g in enumerate(gg):
            k=parent[g[0]]
            valid=parent!=k
            difs=es[:,valid].mean(axis=1)
            rows.append(dict(sigma=float(s),dropped_parent=k,kept_parents=len(gg)-1,kept_queries=int(valid.sum()),
                     mse=float(difs[j]),zero_relative_mse=ratio(es[j,valid],zs[j,valid]),
                     sigma1_minus_sigma07=float(difs[-1]-difs[-2]),lowest_is_worst=bool(np.argmax(difs)==0)))
            distribution.append(dict(sigma=s,structure_sha256=k,queries=len(g),q_mse=float(par[j,i]),
                       q_zero_mse=float(zs[j,g].mean()),zero_relative_mse=ratio(es[j,g],zs[j,g])))
        scale.append(dict(sigma=float(s),q_mse=float(es[j].mean()),zero_relative_mse=ratio(es[j],zs[j]),
                    queries_better_than_zero=int(np.sum(es[j]<zs[j])),
                    structures_better_than_zero=int(sum(es[j,g].mean()<zs[j,g].mean() for g in gg)),
                    largest_cluster_share=float(par[j].max()/par[j].sum()),
                    max_parent_mse=float(par[j].max()),median_parent_mse=float(np.median(par[j]))))
    pair=par[-1]-par[-2]
    lo,hi=interval(pair,[np.array([i]) for i in range(len(gg))])
    delta=dict(mse_increase=float(pair.mean()),positive_parents=int(np.sum(pair>0)),paired_ci_low=lo,paired_ci_high=hi,
               lopo_min=min(r['sigma1_minus_sigma07'] for r in rows),lopo_max=max(r['sigma1_minus_sigma07'] for r in rows))
    low=dict(mse=float(es[0].mean()),every_lopo_worst=all(r['lowest_is_worst'] for r in rows),
             worst_lowest_parent_rank_count=int(np.sum(np.argmax(par,axis=0)==0)),max_cluster_share=scale[0]['largest_cluster_share'])
    table('results/LEAVE_ONE_PARENT_OUT.csv',rows)
    table('results/SCALE_ROBUSTNESS.csv',scale)
    table('results/PARENT_SCALE_DISTRIBUTION.csv',distribution)
    save('results/ROBUSTNESS_SUMMARY.json',dict(high_delta=delta,lowest=low,scale=scale))
    put('reports/SCALE_AND_PARENT_ROBUSTNESS.md','# 逐结构稳健性\n\n'+
        f'32 个父结构在每个尺度用相同权重，各 2 个已配对人工噪声。σ=1 相比 .7 的绝对 q MSE 差为 {delta["mse_increase"]:.6g}，配对结构区间 [{lo:.6g},{hi:.6g}]，{delta["positive_parents"]}/32 个父结构上升。逐一剔除单个父结构后的差范围 [{delta["lopo_min"]:.6g},{delta["lopo_max"]:.6g}]。最低 σ=.003 在所有剔除样本中的最差尺度状态为 {low["every_lopo_worst"]}，其最大单结构误差能量占比为 {low["max_cluster_share"]:.3%}。\n\n'+
        md_table(['σ','MSE','相对零风险','逐例优于零（/64）','逐父优于零（/32）'],
           [(r['sigma'],printnum(r['q_mse']),printnum(r['zero_relative_mse']),r['queries_better_than_zero'],r['structures_better_than_zero']) for r in scale])+
        '\n\n[逐次剔除](../results/LEAVE_ONE_PARENT_OUT.csv) · [逐父分布](../results/PARENT_SCALE_DISTRIBUTION.csv)\n')
    return dict(high_delta=delta,lowest=low,scale=scale)
