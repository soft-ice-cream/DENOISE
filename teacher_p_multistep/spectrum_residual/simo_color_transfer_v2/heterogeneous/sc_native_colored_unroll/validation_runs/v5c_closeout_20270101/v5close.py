"""Terminal evidence pack and measured costs. No training or inference."""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/'v5a_7efd3f78_20270101'))
from phasekit import *


import figpack
import master_audit as audit
import paper


def costs(tab):
    head='方法|行数|P50 ms|P95 ms|最大 ms|进程峰值 MB|计时前 MB|占计算周期 %'
    return paper.md(head,[[r['method'],r['width'],*[paper.num(r[k],d) for k,d in [
        ('p50_ms',4),('p95_ms',4),('max_ms',4),('peak_RSS_MB',1),('before_MB',1),('pct_of_sum',3)]]]
          for r in tab])


def report(snapshot,decision,counts,lat,figs):
    p=snapshot['setup']
    tt=['# V5c　单锤算法成本与研究封存',
        '**四阶段执行结束。** 主方法 B11.s0 双端点通过条件为 '+decision['supported_conditions']+
        '。原生继续保留 Raw。未授权现场替代或新训练。[论文证据总报告](PAPER_EVIDENCE_SUMMARY.md)含图 1–4 配套表及失败图谱。',
        '## 1　同机实测',
        f"CPU {p['cpu']}，{p['logical_processors']} 个逻辑处理器。设备清单中的 GPU 为 {p['gpu']}，未用于推理。{p['platform']}，Python {p['python']}，PyTorch {p['torch']}，NumPy {p['numpy']}，SciPy {p['scipy']}。",
        '真实 ETH Test 01 第 1 锤，2,048 点，测 A 单通道及 A–F 六通道，每行独立。每个计时任务独占一个干净的 Python 进程，按登记的随机次序串行启动，CPU 内部线程为 1。固定输入和本通道首锤前 Welch 谱，FP32 模型，逐行前向。首 5 次预热后计 50 次。每项全部 55 个输出的哈希相同，单行和整锤的 A 行逐字节相等。另在计时之外核对六法共 36 条输出，均逐字节复现 V1 的原生整锤哈希。',
        costs(lat)]
    a=paper.one('latency',method='B11.s0',width=6)
    d=paper.one('latency',method='downstream',width=6)
    w=paper.one('latency',method='Welch',width=6)
    tt.append('Raw 只作数组复制。去噪计时从已提供的波形和 PSD 到输出波形。单锤辨识单独测算同步 exp20、FFT、H1、8–40 阶 pLSCF 和 gate=3 的 LSFD，输入为同一原生整锤。全周期占比为整锤去噪 P50 /（整锤去噪 P50 + 下游 P50）。这是两项分开计时的估算，未把分位数相加称为实测端到端分位数。')
    tt.append('六通道 B11.s0 的两项中位数之和为 '+paper.num(a['p50_compute_sum_ms'])+
            ' ms。下游 FFT 与 H1 中位数 '+paper.num(d['H1_p50_ms'])+' ms，模态辨识 '+paper.num(d['modal_p50_ms'])+
            ' ms。若每锤再加 Welch 估谱中位数 '+paper.num(w['p50_ms'])+' ms，去噪本身约占 '+paper.num(a['pct_with_Welch'],2)+'%。')
    tt.append('### B11.s0 执行分解')
    z=[]
    for r in lat:
        if r['method']!='B11.s0':
            continue
        z.append([r['width'],r['active'],*[paper.num(r[e+'_'+q+'_ms'],4) for e in ('EB','estimator','protect') for q in ('p50','p95')]])
    tt.append(paper.md('通道|EB 激活行|校准 P50|校准 P95|网络 P50|网络 P95|保护 P50|保护 P95',z))
    tt.append('分项单位为 ms，计时含逐行转换，外层包含循环和拷贝。各分量分位数不要求可加。内存取进程峰值驻留工作集，以十进制 MB 记录，包含解释器、库、初始化与相应加载器。SC-Tune 使用冻结的多模型加载器，只执行 s0 头。峰值不是模型增量显存，也不反映独立部署的最低占用。启动、首轮、分项和 700 个计时样本见[汇总](latency.csv)与[原表](timings.csv)。')
    tt.append('测量只覆盖一个固定锤次的计算路径，未计入敲击、定位、等待残振、采集、复测、文件读取或现场质控。算法延迟不能直接换算为现场节时。')
    tt.append('## 2　七个节点的可核对调用账')
    t=[]
    for k,r in [*counts['nodes'].items(),('本轮四阶段',counts['current_four_phases']),('七节点合计',counts['whole_chain'])]:
        t.append([k,*[f"{r[key]:,}" for key in ('pLSCF','regular_LSFD','secondary_LSFD','LSFD','training_steps')]])
    tt.append(paper.md('阶段|pLSCF|常规 LSFD|固定极点或解耦 LSFD|合计 LSFD|训练步数',t))
    tt.append('按既有封存计数。一次 pLSCF 表示完整阶次扫描，主门和诊断门各自的评分 LSFD 分开记。扫描内部的初始振型计算归入扫描。V0 和 V1 共用一份封存，回放及调试调用只进 V0。V5a 含 256 次无噪准入。V4 只计去重后的新增辨识。V2b 不重建参考，V2c 不额外辨识。V5c 的 55 次含预热。未把校验、读取或命中缓存记作新辨识。')
    tt.append('随附三次脚本中断的原始记录。V5a 首次导入同名模块，在推理校验前中断，指定冻结文件后复验通过。V4 的额外预览请求了只有 Q 提供的能量列，改用交集列后完成核对。V4 独立审计的表变量被重抽向量覆盖，修复索引后原 30 张 CSV 和裁决哈希全部不变，独立复算通过。未修改已归档文件、模型、阈值或原判定。')
    tt.append('## 3　复算和停机')
    tt.append('总清单绑定七个节点的判定及封存 SHA-256、各阶段调用账与工作流。'+str(len(figs))+
         ' 份正文图表的来源字段与筛选值可逐行重建。V5c 的 SEAL 覆盖本报告、论文总报告、计时、图表、裁决与脚本，MASTER_SEAL 再绑定 SEAL，避免循环哈希。Git 提交固定两份清单。')
    tt.append('在 Ubuntu 24.04 独立检出，以 NumPy 2.2.6 运行 `python -B master_audit.py`。它不访问原始波形或模型，只从封存摘要重建区间、调用账和图表，复核每个文件指纹。云端状态以该提交对应的 Actions 回执为准。')
    tt.append('[失败图谱](failure_atlas.csv) · [图表来源](figure_sources.json) · [七节点调用账](cost_ledger.csv) · [裁决](decision.json) · [阶段封存](SEAL.json) · [总封存](MASTER_SEAL.json)')
    return '\n\n'.join(tt)+'\n'


def close():
    z=lock()
    times=read(A/'timing.json')
    need(times['passed'] and times['counts']==z['count'],'timing complete')
    for item in times['shards']:
        need(item==lookup('timing',item['id']),'timing receipt',item['id'])
    latency=rows(A/'latency.csv')
    proof=pin()
    need(encoded(proof)==(A/'provenance.json').read_bytes(),'unchanged starting material')
    ledger=audit.accounting()
    table(A/'cost_ledger.csv',[dict(node=k,**v) for k,v in ledger['nodes'].items()])
    figs=figpack.package()
    cases=figpack.atlas()
    d=read(audit.X/'decision.json')
    q=read(audit.Q/'decision.json')
    a=read(audit.S/'decision.json')
    b=read(P/'decision.json')
    decision=dict(**SCOPE,stage='V5c',status='STOP_FOR_REVIEW',weight='B2-TimeOnly 25000 EMA s0',endpoint='outZ',
          primary='B11.s0',independent_repeat='B11.s1',deployment_approved=False,
          claim='bounded_method_and_evaluation',paper='ready_to_draft_bounded_claims',
          native_rule='keep Raw and remeasurement',V3b=b['decision'],
          supported_conditions=paper.passing(d,'engineering'),independent_gain=paper.passing(d,'independent_gain'),
          engineering=d['levels'],q_guard=q['passed_guard'],six=q['passed_six'],
          cross_system_diagnostic=dict(different_rows=q['discrete_cross_platform'],guard_flips=q['native_guard_flips']),
          prior_technical_proof=read(V/'decision.json')['technical_passed'],
          v5a_tradeoff=a['primary_contrasts'],v5a_pure=a['primary_pure'],timing=times['counts'],
          failure_rows=len(cases),figures=len(figs),training_authorized=False,real_time_field_claim=False,
          third_specimen_unseal_authorized=False,V5b_started=False,more_experiments=False)
    save(A/'decision.json',decision)
    write(A/'PAPER_EVIDENCE_SUMMARY.md',paper.build().encode())
    write(A/'REPORT.md',report(z,decision,ledger,latency,figs).encode())
    rev={k:read(k/'provenance.json')['previous'] for k in (audit.S,audit.Q,audit.X,A)}
    need(rev[audit.S]==V3 and rev[A]==git('rev-parse','HEAD'),'parent chain')
    commits={'V0':V1,'V1':V1,'V3b':V3,'V5a':rev[audit.Q],'V4':rev[audit.X],'V2b_V2c':rev[A]}
    for name,commit in commits.items():
        p=audit.NODES[name]
        need(git('rev-parse',commit+':'+rel(p))==git('rev-parse','HEAD:'+rel(p)),'pinned tree',name)
    special=dict(workflow_sha256=sha(audit.WORKFLOW),first_row_byte_match=True,source_commits=commits,
                 timing_rows=times['rows_per_method'],active=times['active_EB'])
    finish('V5c',z['count'],times['counts'],special)
    save(A/'MASTER_SEAL.json',dict(**SCOPE,training_steps=0,stage='V5c',status='STOP_FOR_REVIEW',
        nodes=audit.node_records(),ledger=ledger,workflow_sha256=sha(audit.WORKFLOW),
        paper_sha256=sha(A/'PAPER_EVIDENCE_SUMMARY.md'),figures_sha256=sha(A/'figure_sources.json'),
        report_sha256=sha(A/'REPORT.md'),source_commits=commits,plan_tree=proof['trees'][rel(PLAN)],
        roadmap_tree=proof['trees'][rel(ROAD)],release_identifier='V5c is anchored by the containing Git commit',
        final_check='master_audit.py; sparse Ubuntu checkout; no models or native inputs'))
    audit.execute()


if __name__=='__main__':
    gate('V5c.final',close)
