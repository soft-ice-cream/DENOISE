"""V5a paired analysis. Read scored evidence, never import a model."""
from phasekit import *
import numpy as np
from collections import defaultdict

ARMS=('Raw','Wsingle','SC-Tune.s0','SC-Tune.s1','B01.s0','B01.s1','B11.s0','B11.s1','Init-EBP')
TARGET='B11.s0'
MET=('tpr','fpr','fpr_mac','net','roots','any_root')
PREFIX=('all','isolated','near')
SPECTRA=('all','W','Mx','X')
BASE=('Wsingle','Init-EBP')
BOOT=np.random.default_rng(298021).integers(0,16,(4000,16),dtype=np.int64)


def select(seq,**kwargs):
    return [r for r in seq if all(r[k]==v for k,v in kwargs.items())]


def only(seq,**kwargs):
    items=select(seq,**kwargs)
    need(len(items)==1,'unique selection',kwargs)
    return items[0]


def validate(z,i):
    keyset=set()
    for r in z['scores']:
        need(r['parent']==i and r['cluster']==i//8 and r['kind']==('near' if i%8>=4 else 'isolated'),
             'tag',r)
        keyset.add((r['spectrum'],r['rep'],r['gate'],r['method']))
        need(0<=r['fpr_mac']<=r['fpr']<=1 and r['tpr']<=r['paired']
             and r['net']==r['tpr']-r['fpr'] and r['any_root']==int(r['roots']>0)
             and r['fpr']==int(r['window_unassigned']>0)
             and r['fpr_mac']==int((r['max_false_mac'] or 0)>=.8)
             and r['tpr']==int((r['target_mac'] or 0)>=.8)
             and r['window_unassigned']+r['window_assigned']==r['all_window_before_pairing'],
             'pairing logic',r)
    need(len(z['scores'])==108 and keyset=={(s,n,g,m) for s in SPECTRA[1:]
         for n in 'OV' for g in (3,4) for m in ARMS},'per-parent coverage',i)
    need(len(z['pairs'])==6 and len(z['gamma'])==18,'panel',i)
    for s in SPECTRA[1:]:
        ne=select(z['pairs'],spectrum=s)
        need({p['rep'] for p in ne}==set('OV') and all(len({p[k] for p in ne})==2
             for k in ('quiet','noise','psd')),'noise keys',i,s)
        for n in 'OV':
            markers=select(z['gamma'],spectrum=s,rep=n)
            need({r['state'] for r in markers}=={'present','removed','pure_noise'} and
                 all(len(r['values'])==24 and all(0<=v<=1 for v in r['values']) for r in markers),
                 'gamma',i,s,n)


def assemble():
    record=read(A/'shards.json')
    fg=read(A/'flightcheck.json')
    check(A,fg['sha256'])
    check(CACHE,record['files'])
    need(fg['passed'] and record['passed'],'audit prerequisites')
    parents=rows(A/'parents.csv')
    scores,exposures,gamma=[],[],[]
    start=time.perf_counter()
    for i in range(128):
        shard=lookup('main',i)
        need(shard and shard['pLSCF']==162 and shard['LSFD']==324,'score shard',i)
        z=read(CACHE/next(iter(shard['files'])))
        validate(z,i)
        scores.extend(z['scores'])
        for r in z['pairs']:
            need(r['force']==parents[i]['force'],'force identity',i)
            exposures.append(dict(**r,**{k:parents[i][k] for k in
                             ('f_star','zeta','gap_hz','relative_peak_db','target')}))
        for r in z['gamma']:
            vs=r.pop('values')
            gamma.append(dict(**r,**{f'g{j:02}':v for j,v in enumerate(vs)}))
        if not i:
            print('Reduction pilot, one score shard',time.perf_counter()-start,'seconds')
    need(len(scores)==13824 and len(gamma)==2304 and len(exposures)==768,'join census')
    table(A/'target_pairs.csv',scores)
    table(A/'exposures.csv',exposures)
    table(A/'gamma_by_event.csv',gamma)
    return record,scores,exposures,gamma


def reduce(scores,gamma):
    summary,intervals,pure,telemetry=[],[],[],[]
    for kind in PREFIX:
        for s in SPECTRA:
            def mask(r):
                return (kind=='all' or r['kind']==kind) and (s=='all' or r['spectrum']==s)
            filtered=[r for r in scores if mask(r)]
            n=(128 if kind=='all' else 64)*(3 if s=='all' else 1)*2
            q=[r for r in gamma if mask(r)]
            for state in ('present','removed','pure_noise'):
                g=np.array([r[f'g{i:02}'] for r in q if r['state']==state for i in range(24)])
                need(len(g)==24*n and np.isfinite(g).all(),'gamma size')
                telemetry.append(dict(kind=kind,spectrum=s,state=state,n_inputs=len(g),
                         mean=float(g.mean()),p05=float(np.quantile(g,.05)),median=float(np.median(g)),
                         p95=float(np.quantile(g,.95)),frac_zero=float(np.mean(g==0)),
                         frac_one=float(np.mean(g==1))))
            for gate_id in (3,4):
                obs=select(filtered,gate=gate_id)
                group=defaultdict(list)
                for r in obs:
                    group[r['method']].append(r)
                estimates={}
                for m in ARMS:
                    v=sorted(group[m],key=lambda r:(r['parent'],r['spectrum'],r['rep']))
                    need(len(v)==n and [r['cluster'] for r in v]==np.repeat(np.arange(16),n//16).tolist(),
                         'cluster support',m,kind,s)
                    a=np.asarray([[r[k]*(1 if k=='roots' else 100) for k in MET] for r in v],float)
                    estimates[m]=a.reshape(16,-1,len(MET)).mean(1)
                    mean=dict(zip(MET,a.mean(0)))
                    label=dict(gate=gate_id,kind=kind,spectrum=s,method=m,n_pairs=n,n_clusters=16)
                    summary.append(dict(**label,TPR_target_pct=mean['tpr'],FPR_removed_pct=mean['fpr'],
                          FPR_MAC_pct=mean['fpr_mac'],TPR_minus_FPR_pp=mean['net'],
                          present_hits=sum(r['tpr'] for r in v),removed_any=sum(r['fpr'] for r in v),
                          removed_like_target=sum(r['fpr_mac'] for r in v),
                          assigned_to_rest=sum(r['window_assigned'] for r in v),
                          number_unassigned=sum(r['window_unassigned'] for r in v),
                          present_mac_rejected=sum(r['paired']-r['tpr'] for r in v)))
                    pure.append(dict(**label,stable_roots_mean=mean['roots'],at_least_one_pct=mean['any_root'],
                          root_total=sum(r['roots'] for r in v),root_events=sum(r['any_root'] for r in v)))
                for m in ARMS:
                    for baseline in BASE:
                        delta=estimates[m]-estimates[baseline]
                        sims=delta[BOOT].mean(1)
                        lo,hi=np.quantile(sims,[.025,.975],axis=0)
                        for j,k in enumerate(MET):
                            intervals.append(dict(gate=gate_id,kind=kind,spectrum=s,method=m,
                                    baseline=baseline,metric=k,unit='roots' if k=='roots' else 'pp',
                                    delta=delta[:,j].mean(),lo=lo[j],hi=hi[j],n_pairs=n,
                                    n_clusters=16,draws=4000,seed=298021))
    need((len(summary),len(pure),len(intervals))==(216,216,2592),'output census')
    for name,items in [('v5a_summary',summary),('v5a_pure_noise',pure),
                       ('v5a_intervals',intervals),('v5a_gamma',telemetry)]:
        table(A/(name+'.csv'),items)
    return summary,intervals,pure,telemetry


def verdict(summary,intervals,pure,scores,exposures):
    rows_out=[]
    for c in select(intervals,gate=3,metric='tpr'):
        if not c['method'].startswith(('B','SC-')):
            continue
        key={k:c[k] for k in ('gate','kind','spectrum','method','baseline')}
        def contrast(k):
            r=only(intervals,**key,metric=k)
            return [float(r[z]) for z in ('delta','lo','hi')]
        t,f=contrast('tpr'),contrast('fpr')
        rows_out.append(dict(**key,tpr=t,fpr=f,net=contrast('net'),fpr_mac=contrast('fpr_mac'),
                   higher_fpr=bool(f[1]>0),cost_if_tpr_up=bool(t[0]>0 and f[1]>0),
                   both_increases_supported=bool(t[1]>0 and f[1]>0)))
    overall=select(rows_out,kind='all',spectrum='all',method=TARGET)
    sub=select(summary,method=TARGET,gate=3,kind='all')
    worst=max([r for r in sub if r['spectrum']!='all'],key=lambda r:r['FPR_removed_pct'])
    failed=[r for r in scores if r['method']==TARGET and r['gate']==3 and r['fpr']]
    failed.sort(key=lambda r:(-r['max_false_mac'],-r['window_unassigned'],r['parent'],r['spectrum'],r['rep']))
    cases=[]
    for r in failed[:12]:
        p=only(exposures,parent=r['parent'],spectrum=r['spectrum'],rep=r['rep'])
        cases.append(dict(**r,**{k:float(p[k]) for k in ('local_snr_db','f_star','zeta','gap_hz')}))
    signals=[x for x in rows_out if x['cost_if_tpr_up']]
    return dict(**SCOPE,stage='V5a',status='completed',primary=TARGET,gate=3,diagnostic_gate=4,
        no_empty_truth_f1=True,paired_conditions=768,bootstrap_seed=298021,draws=4000,
        primary_overall=only(sub,spectrum='all'),primary_pure=only(pure,gate=3,kind='all',spectrum='all',method=TARGET),
        primary_contrasts=overall,tradeoff_primary=any(x['cost_if_tpr_up'] for x in overall),
        tradeoff_definition='point TPR increases and paired FPR 95% lower bound > 0',
        tradeoff_all_learning=signals,contrasts=rows_out,worst_spectrum=worst,highest_MAC_false_events=cases,
        limits=['Selected high damping and visible target family','One fold per parent, spectrum and noise replicate',
                'Not evidence of physical identity for any individual ETH pole','Subgroups have marginal intervals only'])


def report(d,summary,intervals,pure,telemetry,exposures):
    out=['# V5a ｜精确移除弱阶与纯噪声稳定极点',
         '主方法 B11.s0，gate=3。每个母体在 W、Mx、X 下各有两个实现。以下命中率和误报率以同母体、同谱、同实现的 768 个机会为分母。独立抽样单位为 16 个激励簇。']
    x=d['primary_overall']
    y=d['primary_pure']
    out.append('主方法在有目标时命中 **%d / 768**，移除时 **%d / 768** 出现未配真值的窗内极点，其中 %d 次与目标振型 MAC ≥ 0.8。纯噪声平均 %.3f 个稳定极点，至少一根占 %.2f%%。' % (
        x['present_hits'],x['removed_any'],x['removed_like_target'],y['stable_roots_mean'],y['at_least_one_pct']))
    out.append('主方法合并结果'+('出现' if d['tradeoff_primary'] else '未出现')+
               '预先定义的命中提升伴误报显著增加。判据要求 ΔTPR 点值为正且 ΔFPR 的配对 95% 下界大于零。'
               '未检出该代价并不证明无造峰风险。')
    def line(r,k):
        a,l,h=r[k]
        return f'{a:+.3f} [{l:+.3f}, {h:+.3f}]'
    out.append('## 1　对照增量与代价')
    out.append('| B11.s0 减对照 | ΔTPR pp | ΔFPR pp | Δ净值 pp | Δ振型相似误报 pp |\n|---|---:|---:|---:|---:|\n'+
               '\n'.join('| '+r['baseline']+' | '+' | '.join(line(r,k) for k in ('tpr','fpr','net','fpr_mac'))+' |'
                         for r in d['primary_contrasts']))
    trade=d['tradeoff_all_learning']
    out.append('所有学习分支中，共有 %d 个 gate=3 对照格符合该定义。各谱及分层使用逐项区间，存在重复比较，不能视为独立确认。所有格见 [decision.json](decision.json)。'%len(trade))
    if trade:
        head='| 方法 | 对照 | 目标 | 谱 | ΔTPR pp | ΔFPR pp |\n|---|---|---|---|---:|---:|'
        out.append(head+'\n'+'\n'.join('| {method} | {baseline} | {kind} | {spectrum} | '.format(**r)+
                     line(r,'tpr')+' | '+line(r,'fpr')+' |' for r in trade))
    out.append('## 2　九法与两类目标')
    for kind,label in [('all','合并'),('isolated','孤立弱阶'),('near','近频弱阶')]:
        out.append('### '+label)
        tab=['| 方法 | N | TPR % | FPR % | FPR 且 MAC ≥ 0.8 % | TPR−FPR pp | 纯噪声根数 | ≥1 根 % |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in select(summary,gate=3,kind=kind,spectrum='all'):
            z=only(pure,gate=3,kind=kind,spectrum='all',method=r['method'])
            tab.append('| {method} | {n_pairs} | {TPR_target_pct:.3f} | {FPR_removed_pct:.3f} | {FPR_MAC_pct:.3f} | {TPR_minus_FPR_pp:.3f} | '.format(**r)+
                       '{stable_roots_mean:.3f} | {at_least_one_pct:.2f} |'.format(**z))
        out.append('\n'.join(tab))
    out.append('## 3　主方法分谱与最差样例')
    tab=['| gate | 谱 | TPR % | FPR % | FPR 且 MAC ≥ 0.8 % | 净值 pp | 纯噪声根数 | ≥1 根 % |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in select(summary,method=TARGET,kind='all'):
        z=only(pure,gate=r['gate'],method=TARGET,kind='all',spectrum=r['spectrum'])
        tab.append('| {gate} | {spectrum} | {TPR_target_pct:.3f} | {FPR_removed_pct:.3f} | {FPR_MAC_pct:.3f} | {TPR_minus_FPR_pp:.3f} | '.format(**r)+
                   '{stable_roots_mean:.3f} | {at_least_one_pct:.2f} |'.format(**z))
    out.append('\n'.join(tab))
    out.append('按移除误报率排序，最高的谱为 {spectrum}，共 {removed_any} / {n_pairs}。'.format(**d['worst_spectrum']))
    if d['highest_MAC_false_events']:
        r=d['highest_MAC_false_events'][0]
        out.append('误报中振型最相似的记录为母体 {parent}，{spectrum}，实现 {rep}，目标 {f_star:.3f} Hz，最近间隔 {gap_hz:.3f} Hz，局部信噪比 {local_snr_db:.2f} dB，MAC {max_false_mac:.4f}。'.format(**r))
    out.append('## 4　物理门控、独立性与边界')
    q=read(A/'additivity.json')
    out.append('采用 Q 同一 12 自由度一阶保持物理传播器，四个激励位置、三路响应、每位置两次拟合锤。先按参数选定弱阶，再解析叠加其余 11 个物理分量。全响应独立生成。最大可加性残差 %.3g。128 个无噪有目标输入在 gate=3/4 均命中，128 个移除输入两门均无窗内稳定根。未根据模型结果重抽。'%q['max_error'])
    out.append('受控可辨识样本来自 Q 较高阻尼子族，6/10 个带内真阶平衡。目标相对峰值限制在 −22 到 −15 dB，近频组约 14–18 Hz，邻居振型 MAC ≤ 0.4，孤立组至少 72 Hz。结论不覆盖极窄峰、更弱或更近的目标。新母体与 256 个历史训练和 96 个 Q 确认母体的 ID、力、特征根、振型、干净波形全部零重复。B2 用独立的无量纲逐行生成器训练，未保存每条训练波形，不能做全训练流逐条字节检索。')
    out.append('新随机根 2026123150。每一对仅按有目标信号标定 5 dB。观测噪声、力及 L4 安静窗跨三状态共用，EB 的 γ 依各自观测重算。局部信噪比为目标分量与实际噪声在 ±8 Hz 内的能量比，见 [exposures.csv](exposures.csv)。先一对一分配剩余真阶，包括配频后 MAC 拒判，再统计未分配的窗内预测。纯噪声只数极点，不计算空真值 F1。')
    tab=['| 状态 | 通道行 | γ 中位数 | γ=0 | γ=1 |','|---|---:|---:|---:|---:|']
    for r in select(telemetry,spectrum='all',kind='all'):
        tab.append('| {state} | {n_inputs} | {median:.5f} | {frac_zero:.5f} | {frac_one:.5f} |'.format(**r))
    out.append('\n'.join(tab))
    out.append('EB 遥测每条输入只计一次，不重复两种子。两类各 64 个母体。每个簇 8 个母体，共用配对 Bootstrap 4,000 次，seed=298021。gate=4 为独立诊断。对单个 ETH 新增峰的物理身份不作推断。')
    out.append('正式预算为 20,736 次 pLSCF、41,472 次双门评分 LSFD。另计无噪准入 256 次 pLSCF、512 次评分 LSFD。内部 trace 的初始留数求解随 pLSCF 记账。首个正式母体计时并复用。预检曾因同名 checks 模块导入中断，保留[首次记录](preflight_import_HOLD.json)，改为按 V1 文件路径和封存哈希加载后[完整复验通过](flightcheck.json)。八个单线程工作进程，按母体断点复核。零训练，未访问封存试件。')
    out.append('[分组结果](v5a_summary.csv) · [配对区间](v5a_intervals.csv) · [纯噪声](v5a_pure_noise.csv) · [事件配对](target_pairs.csv) · [登记样本](parents.csv) · [遥测](v5a_gamma.csv) · [封存](SEAL.json)')
    return '\n\n'.join(out)+'\n'


def main():
    lock()
    rec,scores,exposures,gamma=assemble()
    summary,intervals,pure,tele=reduce(scores,gamma)
    d=verdict(summary,intervals,pure,scores,exposures)
    save(A/'decision.json',d)
    write(A/'REPORT.md',report(d,summary,intervals,pure,tele,exposures).encode())
    from audit_v5a import verify
    verify(A)
    q=read(A/'clean_gate.json')
    counts=dict(pLSCF=rec['pLSCF']+q['pLSCF'],LSFD=rec['LSFD']+q['LSFD'],
                scored_pLSCF=rec['pLSCF'],scored_LSFD=rec['LSFD'],clean_pLSCF=q['pLSCF'],clean_LSFD=q['LSFD'])
    finish('V5a',dict(pLSCF=20992,LSFD=41984,**read(A/'snapshot.json')['calls']),counts,
           dict(network=rec['network'],gamma_unique=rec['unique_gamma'],fit_manifest=sha(A/'shards.json'),
                preflight_import_fixed=True,archived_error=sha(A/'preflight_import_HOLD.json')))
    print(d['primary_overall'],d['primary_contrasts'],d['primary_pure'])


if __name__=='__main__':
    gate('V5a.reduce',main)
