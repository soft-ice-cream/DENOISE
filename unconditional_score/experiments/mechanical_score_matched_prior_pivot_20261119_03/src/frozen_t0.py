import hashlib
import sys
from collections import defaultdict

import numpy as np

from matched_io import CK, CK_SHA, EMA_SHA, EX, RUN, archive, read, save, sha, table, write
from pivot_readout import readout
from score_metrics import comparison, error_metrics


def lineage_digest(state):
    """Hash format from the frozen lineage manifest, with shape and dtype."""
    h = hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode())
        h.update(str((tuple(v.shape),v.dtype)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare(built, numeric, pivot, confirmation, meta):
    flags = dict(training_prior=True, estimand_locked=True,
                 numerical_reference=all(numeric[k] for k in ('t_controls_pass','b_checks_pass','t_certificate_pass')),
                 score_information_set_matches=True, reference_pivot=pivot['passed'],
                 confirmation_locked=confirmation['rows']==len(built[0]),
                 seal_sha_match=sha(RUN/'results/QUERIES.npz')==confirmation['queries_sha256'],
                 checkpoint_file_sha_match=sha(CK)==CK_SHA)
    if not all(flags.values()):
        raise RuntimeError(f'Frozen release rejected {flags}')
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.append(str(EX/'mix26_training_repair'))
    import run_mix26 as original
    from source_bridge import load_verified_base_q
    z = torch.load(CK,map_location='cpu',weights_only=False)
    assert (z['arm'],z['seed'],z['global_step'],z['seen_global']) == ('T0',7311,21000,168000)
    assert z['config_sha256']=='bf26857ae0f170fe4d6c8a52a8f943da73c47f72d564d9432f1f61393d0ef927'
    assert z['manifest_sha256']==original.C['data_manifest_sha256']
    training_digest=original.state_digest(z['ema'])
    assert training_digest==z['ema_sha256'] and lineage_digest(z['ema'])==EMA_SHA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_verified_base_q(device=device,trainable=False)
    model.load_state_dict(z['ema'],strict=True)
    model.eval().requires_grad_(False)
    assert float(model.sigma_data)==1.0 and meta['scale']==.4650187711726629
    assert all(v.dtype==torch.float32 and bool(torch.isfinite(v).all()) for v in model.parameters())
    assert lineage_digest(model.state_dict())==EMA_SHA
    bridge_scale = float(original.model.__globals__['P'].S.C.M.SCALE)
    assert bridge_scale==meta['scale']
    save('results/MODEL_RELEASE.json',dict(state='GO', **flags, seed=7311, global_step=21000,
         checkpoint_sha256=CK_SHA, ema_tensor_sha256=EMA_SHA, ema_training_digest=training_digest,
         training_updates=0, sigma_data=float(model.sigma_data),
         channels=1, response_length=2048, normalized_scale=bridge_scale, support=[.003,1.], mode='eval FP32 MATH SDPA',
         device=device, paired_model_ranking='out of scope; finite reference interval used for single-model absolute error'))
    return model,lineage_digest,device


def infer(model,device,batch,sigma,counter):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    pred = []
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        for first in range(0,len(batch),8):
            u = torch.from_numpy(np.ascontiguousarray(batch[first:first+8],dtype=np.float32)).to(device)[:,None]
            s = torch.full((len(u),),float(sigma),dtype=u.dtype,device=device)
            counter['network_samples']+=len(u)
            value = model(u,s)[:,0].cpu().numpy()
            assert value.shape==(len(u),batch.shape[1]) and np.isfinite(value).all()
            pred.append(value)
    return np.concatenate(pred)


def summarize(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in columns)].append(row)
    return [dict(zip(columns,g), count=len(a), structures=len({r['structure_sha256'] for r in a}),
                 mse=float(np.mean([r['q_mse'] for r in a])), rms=float(np.sqrt(np.mean([r['q_mse'] for r in a]))),
                 zero_relative_mse=float(np.sum([r['q_mse'] for r in a])/np.sum([r['q_zero_mse'] for r in a])),
                 cosine=float(np.mean([r['q_cosine'] for r in a])),
                 mean_tweedie_rms=float(np.mean([r['d_rms'] for r in a])),
                 mean_reference_interval_lo=float(np.mean([r['q_mse_numerical_lo'] for r in a])),
                 mean_reference_interval_hi=float(np.mean([r['q_mse_numerical_hi'] for r in a])))
            for g,a in groups.items()]


def bootstrap(rows,c):
    key = sorted({r['structure_sha256'] for r in rows})
    rng = np.random.default_rng(c['bootstrap_seed'])
    indices = rng.integers(0,len(key),size=(c['bootstrap_draws'],len(key)))
    result = []
    for s in c['sigmas']:
        grouped = defaultdict(list)
        for r in rows:
            if r['sigma']==s:
                grouped[r['structure_sha256']].append(r['q_mse'])
        m = np.array([np.sum(grouped[k]) for k in key])
        n = np.array([len(grouped[k]) for k in key])
        ci = np.quantile(m[indices].sum(axis=1)/n[indices].sum(axis=1),[.025,.975])
        result.append(dict(sigma=s,bootstrap_low=float(ci[0]),bootstrap_high=float(ci[1]),cluster_count=len(key)))
    return result


def unconditional(c,built,model,device,counter):
    rows,U,_,T,B,bases,_,_ = built
    out, decomp, all_q, all_errors = [],[],[],[]
    for j,s in enumerate(c['sigmas']):
        pred = infer(model,device,U[j],s,counter).astype(np.float64)
        all_q.append(pred)
        all_errors.append(pred-T[j].q)
        for i,p in enumerate(pred):
            row = rows[j*len(pred)+i]
            u,ref = U[j,i].astype(np.float64),T[j].q[i]
            d = u+s*p
            tres = float(np.max(abs((d-T[j].mean[i])-s*(p-ref))))
            assert tres<=1e-12
            out.append(dict(row,tweedie_identity_max=tres,**comparison(p,ref,s,float(T[j].eta_q_l2[i]),bases)))
            for bank,basis in enumerate(bases):
                qb = B[j,i,bank]
                n = p-ref
                r = ref-qb
                total = p-qb
                check = float(np.max(abs(total-(n+r))))
                assert check<1e-11
                decomp.append(dict(row,bank=bank,closure_linf=check,cross_term=float(2*np.mean(n*r)),
                       **{f'{key}_{name}':value for key,e in [('net',n),('prior',r),('total',total)]
                          for name,value in error_metrics(e,basis).items()}))
    table('results/FROZEN_T0_UNCONDITIONAL_SCORE.csv',out)
    table('results/PRIOR_REPLACEMENT_DECOMPOSITION.csv',decomp)
    archive('results/FROZEN_T0_UNCONDITIONAL_ARRAYS.npz',q=np.array(all_q), error=np.array(all_errors))
    net = np.array(all_q)-np.stack([a.q for a in T])
    prior = np.stack([a.q for a in T])[:,:,None,:]-B
    archive('results/PRIOR_REPLACEMENT_ARRAYS.npz',e_net=net,e_prior=prior,e_total=np.array(all_q)[:,:,None,:]-B)
    return out,decomp


def conditional(c,built,panel,model,device,counter):
    rows,U,_,_,_,bases,_,_ = built
    results,prediction,errors = [],[],[]
    with np.load(RUN/'results/PIVOT_REFERENCE_CACHE.npz',allow_pickle=False) as f:
        arrays = {k:f[k] for k in f.files}
    m = 0
    for j,s in enumerate(c['sigmas']):
        u = U[j].astype(np.float64)
        for t in c['taus']:
            r = panel[m*len(u):(m+1)*len(u)]
            rho = r[0]['rho']
            mu = arrays['mu'][m]
            q = infer(model,device,arrays['mu32'][m],rho,counter).astype(np.float64)
            p = readout(u,s,mu,rho,q)
            ref = arrays['qy'][m]
            err = p-ref
            e = (rho/s)*(q-arrays['q_fused'][m])
            em = (rho/s)*(q-arrays['q_fused_mu32'][m])
            transfer = (rho/s)*(arrays['q_fused_mu32'][m]-arrays['q_fused'][m])
            discrepancy = np.max(abs(err-e),axis=-1)
            assert float(np.max(discrepancy))<=1e-6
            for i,r0 in enumerate(r):
                results.append(dict(r0,tau=t,pointwise_identity_max=float(discrepancy[i]),
                      fp32_fused_network_error_rms=float(np.sqrt(np.mean(em[i]**2))),
                      fp32_coordinate_transfer_rms=float(np.sqrt(np.mean(transfer[i]**2))),
                      fused_reference_at_fp32_sigma_coordinate='mu cast to FP32, same nominal rho',
                      **comparison(p[i],ref[i],s,float(arrays['eta_qy'][m,i]),bases)))
            prediction.append(p)
            errors.append(err)
            m+=1
    table('results/FROZEN_T0_PIVOT_SCORE.csv',results)
    archive('results/FROZEN_T0_PIVOT_ARRAYS.npz',q=np.array(prediction),error=np.array(errors))
    return results


def reports(c,un,de,co):
    us = summarize(un,('sigma',))
    cs = summarize(co,('coverage','sigma','tau','rho'))
    table('results/STRUCTURE_LEVEL_METRICS.csv',[
        dict(scope=scope,**row)
        for scope,groups in [('unconditional',summarize(un,('structure_sha256','sigma'))),
                             ('pivot',summarize(co,('structure_sha256','coverage','sigma','tau')))] for row in groups])
    for value,ci in zip(us,bootstrap(un,c),strict=True):
        value.update(ci)
    table('results/UNCONDITIONAL_BY_SCALE.csv',us)
    table('results/PIVOT_BY_SCALE.csv',cs)
    lines = ['|σ|q RMS|相对零 Score MSE|余弦|Tweedie RMS|父结构重抽样 95% q MSE 区间|',
             '|---:|---:|---:|---:|---:|---:|']
    for a in us:
        lines.append(f"|{a['sigma']:g}|{a['rms']:.6g}|{a['zero_relative_mse']:.6g}|{a['cosine']:.5f}|{a['mean_tweedie_rms']:.6g}|[{a['bootstrap_low']:.6g}, {a['bootstrap_high']:.6g}]|")
    write('reports/UNCONDITIONAL_T0_COMPARISON.md',
          '# 固定 P_T 上的冻结 T0\n\nq RMS 按坐标平均后开方，Tweedie RMS 列是逐例 RMS 的均值。重抽样区间按结构聚类，只反映所抽查询的不确定性。逐行另存参考计算误差传播区间。\n\n'+'\n'.join(lines)+'\n\n[逐例](../results/FROZEN_T0_UNCONDITIONAL_SCORE.csv) · [按结构](../results/STRUCTURE_LEVEL_METRICS.csv)\n')
    lines = ['|覆盖|σ|τ|ρ|q RMS|相对零 Score MSE|余弦|','|---|---:|---:|---:|---:|---:|---:|']
    for a in cs:
        lines.append(f"|{a['coverage']}|{a['sigma']:g}|{a['tau']:g}|{a['rho']:.7g}|{a['rms']:.6g}|{a['zero_relative_mse']:.6g}|{a['cosine']:.5f}|")
    write('reports/PIVOT_CONDITIONAL_COMPARISON.md',
          '# 同一先验下的冻结条件 Pivot\n\n各 σ/τ 在同一批 clean 上用独立人工噪声和传感噪声。域内和外推各自列示，未合并总分或用固定单个 y 估计总体恒等式。额外记录融合输入转换 FP32 对参考的偏移。\n\n'+'\n'.join(lines)+'\n\n[逐例](../results/FROZEN_T0_PIVOT_SCORE.csv)\n')
    dsummary = []
    for bank in (0,1):
        for s in c['sigmas']:
            subset=[z for z in de if z['bank']==bank and z['sigma']==s]
            dsummary.append(dict(bank=bank,sigma=s,**{k:float(np.mean([r[k] for r in subset]))
                        for k in ('net_q_mse','prior_q_mse','total_q_mse','cross_term')},
                        max_closure_linf=max(r['closure_linf'] for r in subset)))
    table('results/PRIOR_REPLACEMENT_BY_SCALE.csv',dsummary)
    return dict(unconditional=us,pivot=cs,prior_split=dsummary)
