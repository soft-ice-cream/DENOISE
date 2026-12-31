"""Chinese study summary rendered from sealed tables. No signal, network or fitter imports."""
from figpack import S,Q,X,audit,A,DIR,V,P,rows,read,need

CODES=['H5','W5','H10']
METHODS=['B11.s0','B11.s1','B11.avg']


def num(x,d=3,sign=False):
    if x is None or x=='':
        return '—'
    return f'{float(x):+.{d}f}' if sign else f'{float(x):.{d}f}'


def delta(x,d=3):
    return num(x,d,True)


def ci(r,m,n=3):
    if not r.get(m+'_lo'):
        return delta(r[m+'_delta'],n)+' [支持不足]'
    return '{} [{}, {}]'.format(*(delta(r[m+'_'+s],n) for s in ['delta','lo','hi']))


def md(names,body):
    fields=names.split('|')
    body=list(body)
    need(body and all(len(r)==len(fields) for r in body),'report columns',fields,len(body))
    def line(r):
        return '| '+' | '.join(str(k).replace('|','&#124;') for k in r)+' |'
    return '\n'.join(map(line,[fields,['---']*len(fields),*body]))


def query(name,**keys):
    return [r for r in rows(A/(name+'.csv')) if all(r[k]==str(v) for k,v in keys.items())]


def one(name,**keys):
    a=query(name,**keys)
    need(len(a)==1,'paper projection',name,keys,len(a))
    return a[0]


def passing(d,key):
    return '、'.join(k for k in CODES if d['levels'][k][key]) or '无'


def finding1(t,d):
    t.append('## 图 1　同一锤池中，什么时候一锤胜过两锤')
    t.append('ETH Zürich × Polimi 四层剪切框架，32 组 Test 是同一件结构的 16 个布置及两方向。首 8 锤分为 4 锤参考、3 锤拟合候选池和 1 锤独立原生预测。单锤嵌套于 Raw 双锤，参考和预测均不与拟合重叠。每 Test 全部 280 轮换，每轮 6 条嵌套配对。先在轮换内等权，后按 Test 内四实现、同布置两方向和 16 个布置等权。每个对照 215,040 条配对，推断单位仍为 16 个布置。')
    gates=read(V/'results/gate_V1_0.json')['windows']
    a,b=gates['R4_short'],gates['R4_long']
    t.append(f"参考来自独立锤次的模态辨识，带有测量误差。短窗 N=2048、exp20 的四主阶覆盖 {a['covered']:,}/{a['opportunities']:,}，四阶齐全 {a['complete4']:,}/2,240，互补四锤 F1 为 {a['complement_f1']:.2f}%。长窗 N=8192、矩形窗分别为 {b['covered']:,}/{b['opportunities']:,}、{b['complete4']:,}/2,240 和 {b['complement_f1']:.2f}%。短参考主表保留全部折。网络只读未加窗的单通道响应与本通道 PSD。指数窗在构造 H1 前同步作用于响应和锤力。")
    cases={'H5':'5 dB 异构有色，V1 原主比较','W5':'5 dB 白噪声，新验证','H10':'10 dB 异构有色，新验证'}
    family={(r['condition'],r['metric']):r for r in query('fig1_simultaneous')}
    z=[]
    for k in CODES:
        r=one('fig1_primary',condition=k,baseline='Raw2')
        def pair(m):
            return num(r[m+'_candidate'],4)+' / '+num(r[m+'_baseline'],4)
        def bound(m,n):
            if k=='H5':
                return ci(r,m,n)
            u=family[k,m]
            return delta(u['delta'],n)+' ['+delta(u['sim_lo'],n)+', '+delta(u['sim_hi'],n)+']'
        z.append([cases[k],pair('f1'),bound('f1',2),pair('loh'),bound('loh',5),delta(r['loh_relative'],2),
                  '通过' if d['levels'][k]['engineering'] else '未通过'])
    t.append(md('工况|F1 % 单 / 双|ΔF1 pp [95%]|LOH 单 / 双|ΔLOH [95%]|相对 LOH %|双端点',z))
    t.append('候选固定为 B11.s0 单锤，对照为 Raw 双锤。F1 下界 > 0 且 LOH 算术差上界 < 0 才通过。H5 用原逐项配对区间。W5 和 H10 共用四列同时区间，采用 4,000 次布置配对重抽的最大绝对标准化偏差，种子 298021。新条件共享四组标准正态抽样键，与 H5 的四实现独立。不同条件间的点差不能视作同一噪声样本的因果效应。相对 LOH 以均值之比计算。')
    t.append('两个 5 dB 工况的 F1 与留锤预测均改善。10 dB 异构有色下，单锤 LOH 降低 9.60%，F1 点差 +1.48 pp，四列同时区间为 [−0.85, +3.80] pp。即使不同噪声实现、删一布置和锤序切面中的平均方向一致，布置间差异仍使 F1 的下界跨零。不能把方向一致当成双端点确认。')
    t.append('### 同锤基线能否解释收益')
    z=[]
    for k in CODES:
        for ref in ('W-EBP','Wsingle','SC-Tune.s0'):
            r=one('fig1_primary',condition=k,baseline=ref)
            z.append([k,ref,ci(r,'f1',2),ci(r,'loh',5),delta(r['J_delta']),delta(r['U_delta']),
                      delta(r['rejected_delta']),delta(r['phase_common_delta'],2)])
    t.append(md('工况|同锤对照|ΔF1 pp [逐项 95%]|ΔLOH [逐项 95%]|ΔJ|ΔU|Δ拒判|Δ共同相位 °',z))
    t.append('相对同锤 SC-Tune.s0，三个工况的 F1 区间都跨零。现有辨识证据支持与同保护解析基线的差异，尚不足以给两种学习方法排出稳定先后。')
    t.append('按两层裁决，达到工程双端点且相对同保护维纳 W-EBP 的 F1 逐项下界为正的工况为 **'+passing(d,'independent_gain')+'**。这是相对指定解析基线的增量。每个对照单列，不能据此概括为优于所有去噪器。')
    z=[]
    for k in CODES:
        r=one('fig1_s1',condition=k,baseline='Raw2')
        long0=one('fig1_reference',condition=k,gate=3,reference='R4_long')
        g4=one('fig1_reference',condition=k,gate=4,reference='R4_short')
        worst=[next(v for v in d['sensitivity'] if v['condition']==k and v['metric']==m) for m in ['f1','loh']]
        z.append([k,ci(r,'f1',2),ci(r,'loh',4),ci(long0,'f1',2),ci(g4,'f1',2),
                  ' / '.join(v['worst_rep']+' '+delta(v['worst_delta'],n) for v,n in zip(worst,[2,4])),
                  ' / '.join(str(len(v['non_beneficial'])) for v in worst)])
    t.append(md('工况|s1 ΔF1|s1 ΔLOH|s0 长参考 ΔF1|s0 gate=4 ΔF1|最差实现 F1 / LOH|不利或持平切面数 F1 / LOH',z))
    t.append('以上仍与 Raw 双锤配对，区间为逐项 95%。s1 不回选。换参考时自由极点 LOH 逐字节一致。切面数含最差实现及可能重叠的子集，不能当作独立检验次数。[整表](fig1_primary.csv) · [同时区间和逐项区间](fig1_simultaneous.csv) · [独立重复](fig1_s1.csv) · [长参考与门限](fig1_reference.csv) · [逐噪声、删布置、28/29 组与 13 簇、锤序](fig1_sensitivity.csv) · [逐布置](fig1_layouts.csv)')


def finding2(t):
    t.append('## 图 2　原生低阶损伤随估谱改变')
    t.append('S 用首锤前 Welch，A 仅用第 2–8 锤之前的 512 点尾窗，B 用 20–45 Hz 的中位数平铺 0.8–10 Hz。A 与 B 共同检验只在相同 224 锤上进行。A 只配短参考，B 是诊断反事实。倍率压力用 256 锤，零谱旁路与 Raw 一致。')
    rr=one('fig2_PSD',population='H1-8',variant='S',stratum='all')
    t.append('原生 256 锤的 B11.s0 相对 Raw 单锤，F1 变化 **'+delta(float(rr['f1'])-float(rr['raw_f1']))+
             ' pp**，留锤误差变化 **'+delta(float(rr['loh'])-float(rr['raw_loh']),5)+'**。直接部署的无损前提未成立。')
    body=[]
    for pop,arm in [('H1-8','S'),('H1-8','half'),('H1-8','double'),('H2-8','A'),('H2-8','B'),('H1-8','B')]:
        x=one('fig2_PSD',population=pop,variant=arm,stratum='all')
        body.append([arm,pop,x['n_events'],num(x['gamma']),*[
            ' / '.join(num(x[p+m],n) for p in ('','s_','raw_')) for m,n in [('f1',2),('loh',5)]]])
    t.append(md('谱|锤序|锤数|平均 γ|F1 % 本法 / S / Raw|LOH 本法 / S / Raw',body))
    body=[]
    for x in query('fig2_simultaneous'):
        n=2 if x['metric']=='f1' else 5
        body.append([x['variant']+' − S',x['metric'],delta(x['delta'],n),
                     *['['+delta(x[w+'lo'],n)+', '+delta(x[w+'hi'],n)+']' for w in ('','sim_')]])
    t.append(md('224 锤配对|指标|差|逐项 95%|四列同时 95%',body))
    body=[]
    for band in ['1.70','2.58']:
        for arm in ['S','A','B']:
            key=dict(population='H2-8',stratum='all',variant=arm,band=band)
            x=one('fig2_effective',**key)
            tr=query('fig2_tracks',**key)
            body.append([band,arm,num(x['effective_over_S'],5),num(x['gain0']),num(x['beta']),
                 *[tr[0][k] if tr else '未留轨迹' for k in ['debiased_rejected','retained_g3']]])
    t.append(md('频率 Hz|谱|有效谱 / 首锤前 S|入口增益|保护系数 β|去偏剔除轨迹|保留轨迹',body))
    t.append('去偏后实部非负即剔除。表中计轨迹，单锤可能有多条。V3b 只新增变化分支的轨迹，S 留空。A 引入更强低频成分，B 近乎消除该段噪声输入并更接近 Raw。同一 Test 内同时有低、高残振层的数量为 0，跨组差异还可能混有测点和方向差异。B 的改善支持局部谱形敏感性，无法据此断定残振是唯一原因，亦不能把 B 当作现场方案。')
    t.append('**现场规则仍为保留 Raw 和复测路径。** [换谱和倍率](fig2_PSD.csv) · [配对区间](fig2_simultaneous.csv) · [有效背景](fig2_effective.csv) · [轨迹](fig2_tracks.csv) · [逐阶得失](fig2_transitions.csv) · [ETH 四分支](fig2_EB_Protect.csv)')


def finding3(t):
    d=read(S/'decision.json')
    v=d['primary_overall']
    a=d['primary_pure']
    t.append('## 图 3　检出弱阶的收益和移除后误报的代价')
    t.append('128 个独立登记的新合成母体，16 个激励簇，每簇 8 个母体。孤立与近频各 64 个，W、Mx、X 各两份，5 dB、L4。相同力输入、噪声和估谱构成有目标、移除目标和纯噪声三联组。去掉指定模态的解析分量后直接叠加剩余模态。最大可加性残差 %.3g。128 个无噪母体在两门均检出目标，移除后均未落窗。'%(read(S/'additivity.json')['max_error']))
    t.append('先给剩余真阶做一对一配频，再数目标频率 ±8 Hz 窗内仍未分配的根。每个谱和实现至多贡献一次误报。目标样振型另需 MAC ≥ 0.8。纯噪声只看极点提名。下表每个方法每层有 384 次机会。')
    body=[]
    for kind,label in [('isolated','孤立'),('near','近频')]:
        for r in query('fig3_target',kind=kind,spectrum='all'):
            z=one('fig3_noise',kind=kind,spectrum='all',method=r['method'])
            body.append([label,r['method'],*[num(r[k],2) for k in ('TPR_target_pct','FPR_removed_pct','FPR_MAC_pct','TPR_minus_FPR_pp')],
                         num(z['stable_roots_mean'],2),num(z['at_least_one_pct'],2)])
    t.append(md('目标|方法|命中 %|移除误报 %|且 MAC 达标 %|净值 pp|纯噪根数|纯噪 ≥1 根 %',body))
    t.append(f"主候选总计命中 **{v['present_hits']}/{v['n_pairs']}**，移除后 **{v['removed_any']}/{v['n_pairs']}** 次出现未配频的窗内极点，{v['removed_like_target']} 次同时符合目标 MAC 条件。15 次误报全部位于近频组。纯噪声下平均 {a['stable_roots_mean']:.3f} 根，{a['root_events']}/{a['n_pairs']} 次至少一根。移除一个真实弱模态与清空全部结构响应检验的是两种风险。")
    body=[]
    for kind in ('all','near','isolated'):
        for base in ('Wsingle','Init-EBP'):
            def span(k):
                r=one('fig3_intervals',kind=kind,spectrum='all',method='B11.s0',baseline=base,metric=k)
                return '{} [{}, {}]'.format(*(delta(r[v],2) for v in ('delta','lo','hi')))
            body.append([kind,base,span('tpr'),span('fpr'),span('net'),span('roots')])
    t.append(md('分层|对照|Δ命中 pp|Δ误报 pp|Δ净值 pp|Δ纯噪根数',body))
    t.append('相对 Wsingle，总体误报区间跨零，但近频组下界为正。相对去掉学习迭代的 Init-EBP，总体命中率和误报率同时上升，纯噪声根数却更少。说明只数纯噪声根会漏掉邻近模态仍存在时的风险。这里是 16 簇配对逐项 95% 区间，分层与分谱属探索性检查，零事件的重抽分布不能证明零风险。')
    t.append('这些母体选自较高阻尼、可干净检出目标的受控范围，目标相对峰值 −22 至 −15 dB，近频间隔约 14–18 Hz。筛选依据为物理参数，无模型择例。母体与 96 个 Q 及 256 个历史物理训练母体的多项指纹无重复。B2 的在线训练流未保存全量波形，只能核对生成方式与随机源独立性。结果不能逐个认证 ETH 新增的极点。')
    t.append('[逐谱九法](fig3_target.csv) · [纯噪声](fig3_noise.csv) · [配对区间](fig3_intervals.csv) · [校准分布](../'+S.name+'/v5a_gamma.csv)')


def finding4(t,q):
    t.append('## 图 4　极点检出、复比保真、跨结构迁移各自能走多远')
    t.append('### 固定参考极点与固定候选极点回答不同问题')
    body=[]
    for r in query('fig4_fixed',input='fresh4_mean'):
        if r['reference'] not in ('R4_short','R4_long') or r['base'] not in ('Raw','Raw2'):
            continue
        body.append([r['reference'],r['base'],ci(r,'phase'),ci(r,'amp'),delta(r['mac_delta'],5),delta(r['loh_delta'],5)])
    t.append(md('固定参考根|H5 对照|Δ相位 °|Δ幅比 dB|ΔMAC|Δ留锤误差',body))
    a=one('fig1_primary',condition='H5',baseline='Raw2')
    t.append('H5 自由极点与 Raw 双锤对照，共同配频上的相位误差差为 '+ci(a,'phase_common',2)+'°，共同命中上的阻尼绝对误差差为 '+ci(a,'dz_pp_Chit',3)+' pp。固定相同参考极点后仍有相位代价，长参考方向一致。新增弱阶改变统计组成不能解释全部差异。两种计算的极点与有效比值集合不同，不能相减作贡献百分比。')
    body=[]
    for k in CODES:
        for r in query('fig4_secondary',condition=k,reference='R4_short',baseline='B11.s0'):
            body.append([k,r['candidate'],ci(r,'phase_common',2),ci(r,'amp_common',2),ci(r,'mac_Cpair',4),
                         ci(r,'f1',2),ci(r,'J',3),ci(r,'loh',4)])
    t.append(md('工况|换 H1 读出|Δ相位 °|Δ幅比 dB|ΔMAC|ΔF1 pp|ΔJ|ΔLOH',body))
    t.append('诊断读出固定每锤 B11.s0 自由极点，对同锤 Raw1 或 Wsingle 的 H1 重新估留数。每行都减去原 B11.s0。相位与幅比误差越小越好，MAC 越高越好。极点不变时，MAC 仍可能跨越命中阈值。两种读出合计新增 12,288 次 LSFD、0 次 pLSCF，不进入裁决。与 Raw2、W-EBP 的对照见[解耦副表](fig4_secondary.csv)。[固定参考极点](fig4_fixed.csv)')
    t.append('**对读出分支最有用的证据来自 Raw1。** 保持 B11.s0 的极点，改用同锤原频响估留数，H5、W5、H10 的共同相位误差依次降低 3.53°、4.23°、2.20°。三组 F1 差值区间均跨零，LOH 在 W5、H10 进一步降低，在 H5 区间跨零。换成 Wsingle 频响同样改善相位，但三组 LOH 均上升。这支持将原频响读出列为优先验证项，尚不能据此声称 F1 等效或替换已冻结主方法。')
    t.append('### Q 高信噪保护')
    arms=['B00.s0','B10.s0','B01.s0','B11.s0','B00.s1','B10.s1','B01.s1','B11.s1']
    comparison=[]
    for label in arms:
        a=query('fig4_Q_errors',method=label,kind='Added',db=5,cal='L4')
        b=query('fig4_four_branch',method=label)
        need(len(b)==40 and len(a)==3,'Q four-arm comparison')
        means=[sum(float(v[key]) for v in a)/3 for key in ('f1','direct','modal_frf','loh_err')]
        comparison.append([label,*[num(k,4) for k in means],str(sum(int(v['pass']) for v in b))+'/40'])
    t.append(md('同机分支|5 dB F1 %|直接 FRF|拟合 FRF|留锤预测|高信噪门禁',comparison))
    t.append('两位标志依次表示 EB 与 Protect，1 为启用。5 dB 为同机单行、W/Mx/X 三谱等权。高信噪评测包括 Mx、X 的 20 dB L16、30 dB L4/L16/Hot 及 Probe。两种子均以同时启用两项保护的通过数最高，仍未达到 40/40。')
    t.append('Q 有 12 个力簇，门禁来自相同批宽的冻结评分，按簇配对重抽 4,000 次。F1 和弱阶召回下界分别不低于 −1、−2 pp。归一化误差能量上界不超过 1.05，LOH 相对增幅上界不超过 5%。均值列为两种子评分等权均值。')
    body=[]
    for m in METHODS:
        g=query('fig4_guard',method=m)
        bad=[r for r in g if r['pass']=='0']
        body.append([m,str(q['passed_guard'][m])+'/40',
                     *[str(sum(int(r['pass']) for r in g if r['metric']==k))+'/10' for k in ('f1','weak','energy','forecast')],
                     '、'.join(r['spectrum']+' '+r['db']+' '+r['cal']+' '+num(r[r['bound']],3)+'%' for r in bad) or '无'])
    t.append(md('方法|总计|F1|弱阶|能量|预测|失败条件和判定界',body))
    z=[]
    for r in q['x30']:
        if r['passed']:
            continue
        g=[u for u in q['x30_partition'] if r['method']==u['method'] and r['cal']==u['cal']]
        major=max(g,key=lambda u:u['contribution_pp'])
        z.append([r['method'],r['cal'],str(r['top1'])+' / '+str(r['top2']),num(r['hi'],2),
                  num(r['without_1_hi'],2),num(r['without_2_hi'],2),delta(100*r['impact_peak_bias'],3),
                  delta(r['delta_weak_hits'],1),major['block']+' '+delta(major['contribution_pp'],2)])
    t.append(md('X 30 dB|谱|前两簇|上界 %|删一 %|删二 %|峰顶幅偏变化 pp|弱阶净命中|预测点值最大分组贡献 pp',z))
    losses=[r for r in q['x30'] if not r['passed']]
    need(len(losses)==4,'Q failure profile')
    missing=sum(r['weak_lost_count'] for r in losses)
    t.append('四个未过关的种子或均值条件都集中在 X 谱 30 dB。各条件删除贡献最大的一个簇后，上界均降至 5% 以下。保留全样本时，相对 Raw 的平均峰顶幅值偏置变化最大绝对值为 '+
             num(max(abs(r['impact_peak_bias']) for r in losses)*100,4)+' pp，弱阶丢失计数为 '+num(missing,0)+
             '。当前证据更支持少数簇的预测尾部风险。平均峰顶偏置小并不能排除个别频点失真。')
    t.append('两种子及其均值的同机重建，与历史 120 项对照有 '+str(q['native_guard_flips'])+' 项门禁翻转。全板按条件键核对时，离散计数或计数重建后的 F1 有差别的评分行共 '+str(q['discrete_cross_platform'])+' 条。派生浮点数组按平台登记。原门禁与删簇诊断仅使用原分片，幅相与逐折分组只在本机同一输入内作差。[差异和指纹](../'+Q.name+'/native_archive_cases.csv)')
    t.append('按簇的 ΔLOH 对正向恶化贡献排序，删簇后在剩余簇重新抽样，仅用于判断集中性。按弱阶命中减少、其余 J 减少、其余 U 增加、其余折的顺序分组。分组贡献可加到均值比的点值，不能拆加到分位数。±2 频点真值掩码只用于事后诊断。跨 CPU 逐折误差另记，原门禁保持原值。[全部 120 行](fig4_guard.csv) · [同机四分支](fig4_four_branch.csv) · [峰顶与背景](fig4_Q_errors.csv) · [删簇](fig4_x30.csv) · [分组贡献](fig4_x30_partition.csv)')
    t.append('### 桁架与框架的失效位置')
    body=[]
    for sp in ('W','Mx+X','W+Mx+X'):
        for m in ('Wsingle','3k-EBP.s0','B11.s0'):
            r=one('fig4_T',site='all',spectra=sp,method=m)
            body.append([sp,m,*[num(r[k],2) for k in ['f1','unmatched','high48','U_exact3','U_neither','dedup_merged']],
                         delta(r['delta_unmatched'])])
    t.append(md('T 谱|方法|F1 %|U|≥48 阶候选|恰三阶 U|无支持 U|合并轨迹|ΔU 对维纳',body))
    z=q['T_delta_U']
    t.append('T 三谱 s0 相对 Wsingle 的 ΔU 为 '+delta(z['unmatched'])+'。互斥分解为 '+ '，'.join(
        label+' '+delta(z['U_'+key]) for label,key in [('同一参考竞争','competition'),('代表根边界','representative_boundary'),
                     ('其余恰三阶','short3'),('无支持长轨迹','unsupported_long'),('有支持长轨迹','supported_long')])+
        '。跨锤轮换部分共用输入，轨迹支持不等同于物理真值。3k 只用于演变归因，不做步数回选。')
    t.append('白噪声下，s0 从 3k 到 25k 的高阶候选总数每折约 115 个，变化很小。未配频根却从 2.889 增到 4.472，其中恰好三阶的部分从 1.722 增到 2.722。应优先排查短轨迹刚好过线与代表根选择，单靠高阶候选总数增加解释不通。')
    body=[]
    for arm,ref in [('B11.s0','Wsingle'),('B11.s0','SC-Tune.s0'),('B11.avg','Wsingle'),('B11.avg','SC-Tune.avg')]:
        r=one('fig4_F_ledger',spectrum='all',method=arm,baseline=ref)
        body.append([arm,ref,*[delta(r[k],3) for k in ('J_delta','P_delta','U_delta','rejected_delta',
                               'numerator_pp','denominator_pp','delta_f1')]])
    t.append(md('F 方法|对照|ΔJ|Δ提名|ΔU|Δ拒判|命中项 pp|分母项 pp|ΔF1 pp',body))
    t.append('原档逐折对 F1 的命中分子、提名相关分母作对称分解。历史均值相对 Wsingle 平均命中略多，但提名增幅更大，收益由分母项抵消。相对 SC-Tune 的主要短板是命中更少。[分谱核算](fig4_F_ledger.csv)')
    body=[]
    for ref in ['Wsingle','SC-Tune.s0']:
        for row in query('fig4_F',method='B11.s0',baseline=ref):
            if row['axis'] not in ('all','frequency','width','spacing') or not int(row['n']):
                continue
            body.append([ref,row['axis']+' '+row['bucket'],row['n'],row['lost_unpaired'],
                         row['lost_rejected'],row['gained'],row['net'],num(row['lost_opportunity_pct'],2)])
    t.append(md('F 对照|分层|机会|失去且未配|失去且拒判|新增命中|净增|丢失 / 机会 %',body))
    f_all=one('fig4_F',method='B11.s0',baseline='SC-Tune.s0',axis='all')
    f_low=one('fig4_F',method='B11.s0',baseline='SC-Tune.s0',axis='frequency',bucket='<7.68')
    f_mid=one('fig4_F',method='B11.s0',baseline='SC-Tune.s0',axis='frequency',bucket='20-60')
    t.append(f"相对 SC-Tune.s0，B11.s0 失去 {f_all['lost']} 个原可命中的参考阶次，其中 {f_all['lost_rejected']} 个已配频但振型未达标，占 {100*int(f_all['lost_rejected'])/int(f_all['lost']):.1f}%。另找回 {f_all['gained']} 个。20–60 Hz 的净命中差为 {f_mid['net']}，低于 7.68 Hz 为 {f_low['net']}。密模态组的丢失比例较高，但非密模态丢失总量更大。单一低频盲区或高频滚降都不足以解释全表。")
    t.append('F 先按同一参考编号确定丢失和新增，带宽用 2ζf/0.25 频点，密模态指邻距 ≤ 1.5 Hz。不同分层重叠，不能相加。测点和轮换都不增加独立结构数。T、F 各来自一件实物。[T 轨迹](fig4_T.csv) · [F 分层](fig4_F.csv) · [逐点与删一](fig4_sites.csv)')
    t.append('### 原立项验收仍按六条冻结要求')
    cols=['T Mx/X F1','T W F1','Q F1','F F1','T U','Q U']
    vals=[]
    for m in METHODS:
        a=query('fig4_six',method=m)
        expected=[('T','Mx+X','f1'),('T','W','f1'),('Q','W+Mx+X','f1'),('F','W+Mx+X','f1'),
                  ('T','W+Mx+X','unmatched'),('Q','W+Mx+X','unmatched')]
        need([(r['panel'],r['spectra'],r['metric']) for r in a]==expected,'six labelled rows')
        vals.append([m,*[delta(r['signed_margin']) for r in a],str(q['passed_six'][m])+'/6'])
    t.append(md('|'.join(['方法',*cols,'通过']),vals))
    t.append('表内为有利方向的余量。F1 以百分点计，候选减 Wsingle。第一列须严格大于零，其余 F1 列不小于零。U 余量为 Wsingle 加 0.30 再减候选。主表只含 5 dB L4，gate=3，W/Mx/X 等权。gate=4 和 R 压力测试分别保留在[跨结构报告](../'+Q.name+'/REPORT.md)。[六项明细](fig4_six.csv)')


def choice(t,d,q):
    lat=one('latency',method='B11.s0',width=6)
    h=one('latency',method='downstream',width=6)
    t.append('## 可用性与失败图谱')
    t.append('单线程 CPU，真实六通道整锤 2,048 点。B11.s0 的中位耗时 '+num(lat['p50_ms'],2)+
             ' ms，P95 为 '+num(lat['p95_ms'],2)+' ms。H1、pLSCF 和 LSFD 合计中位耗时 '+
             num(h['p50_ms'],2)+' ms。去噪占两部分中位数之和的 '+num(lat['pct_of_sum'],1)+
             '%。已备好 PSD 的计算开销与现场操作、衰减等待、复测成本须分开。[计时与内存](REPORT.md)')
    atlas=query('failure_atlas')
    worst=[]
    for r in atlas:
        if r['source'] in ['ETH H5','ETH W5','ETH H10'] and not r['criterion'].startswith('worst'):
            continue
        if r['source']=='V5a removed B11.s0' and any(v[0]==r['source'] for v in worst):
            continue
        worst.append([r['source'],r['key'],r['criterion'],num(r['value'],5),r['unit']])
    t.append(md('场景|布置、母体或簇|筛选量|数值|单位',worst))
    t.append('最差情形按各自指标选择，不合并排序。Q 的簇号是对增幅正贡献最大的两个簇，数值为完整条件的预测上界。最差布局和指定的 L15、L09 都保留在[失败图谱](failure_atlas.csv)。这些事后切面只影响解释，不改变主判决。')
    t.append('## 立项判断与下一步')
    t.append(md('问题|现有证据|处理建议',[
          ['方法与评测论文','分锤、独立预测、两种子、解析强基线、目标移除、保真和失败样本齐备','可以进入论文撰写。投稿前固定图注与样本单位，核对数据引用、许可、代码环境及预注册和事后分析分界。'],
          ['少锤结论','通过预定双端点的工况为 '+passing(d,'engineering'),'结论限定为该框架和列明噪声条件下，一锤拟合对双锤拟合的配对结果。'],
          ['算法独立增量','相对同保护 W-EBP 同时满足两层要求的工况为 '+passing(d,'independent_gain'),'单列 SC-Tune，不把相对维纳的优势推广到所有学习方法。'],
          ['外场直接替代','主候选原六项通过 '+str(q['passed_six']['B11.s0'])+'/6，Q 门禁 '+str(q['passed_guard']['B11.s0'])+'/40。原生受损。','证据不足。原始波形和复测路径保留，不主张两锤替代八锤、节约现场工时或无损部署。']]))
    t.append('### 后续候选的验证顺序')
    t.append(md('优先级|只改变一项|验证设计与否决依据',[
       ['1','同通道分频带背景谱质量门控','另用独立开发背景，比较始终 Raw、始终 B11、同条件维纳与质量门控回退。报告覆盖率、误启用、两低阶召回和含回退的整体 LOH。保真损伤仍存在或只靠几乎全回退取得改善时不放行。'],
       ['2','极点与留数分开估计','优先前瞻验证 B11 极点与同锤 Raw1 频响，预先规定 F1 非劣界、复比和预测的成功门槛。若相位改善伴随命中或 LOH 受损，改做单独的高可信频带解析保护实验，不叠加两项改动。'],
       ['3','近频稳定提名的误报控制','以新物理母体比较单因素假峰控制，报告有目标命中、移除误报和纯噪声。若只减少空噪声根而增加近频误报，不能作为有效修复。'],
       ['4','多通道 SIMO 协同','在单通道边界仍存在时另立方案，重新标注信息预算。与逐通道方法按相同锤池和独立留锤比较，并检查通道缺失与相关噪声。不可倒填为本轮单通道成果。']]))
    t.append('以上均为建议。ETH、T、F 与确认集 Q 不用于调参。独立实测背景不足的 V5b、完整 12 格、追加训练、外场采集和第三件试件盲测均未启动。工程验收仍需预先批准的非劣界、绝对精度、多结构独立背景及完整操作时间。')
    t.append('## 数据与复算入口')
    t.append('g3 为连续至少三阶稳定轨迹的冻结主门，g4 独立诊断。J 为配频且 MAC ≥ 0.8 的命中数，U 为未配频提名，拒判为已配频但 MAC 不足。F1 = 200J/(参考数+提名数)，单位 %。差值用 pp。LOH 为独立留出相对误差，负差有利。ETH 使用留出锤的原生频响，Q/T/F 使用冻结响应预测定义，不混池。相位为四个有效复比 C/A、D/B、E/A、F/B 的绝对包裹角，幅比误差以 dB 表示。空支持保持空白。')
    t.append('图表由[来源清单](figure_sources.json)所列原表、筛选条件和列投影生成。[独立校验](master_audit.py)复算主要区间及调用账。[七节点哈希](MASTER_SEAL.json)与[阶段清单](SEAL.json)同时绑定本报告。Ubuntu 仅复核轻量证据，不重新推理或接触试验原始数据。')


def build():
    d=read(X/'decision.json')
    q=read(Q/'decision.json')
    v=read(V/'decision.json')
    need(v['technical_passed'] and v['screening_pass'] and v['independent_learning_criterion'] and
         d['levels']['H5']['independent_gain'],'verified H5')
    need(not q['eligible'] and read(P/'decision.json')['decision']=='B_ONLY_DIAGNOSTIC_KEEP_RAW',
         'historical claims')
    t=['# 一锤去噪能否少敲一锤？',
       '**结论限定在条件内。** 在同一 ETH 四层框架上，B11.s0 单锤相对 Raw 双锤同时提高检出和独立预测的工况为 **'+passing(d,'engineering')+'**。H5、W5、H10 分别代表 5 dB 异构有色、5 dB 白噪声和 10 dB 异构有色。能支撑一项有明确失效边界的方法与评测研究。原生记录和跨结构验证仍不足以批准替代实测。',
       '主候选 B11.s0 固定为严格单通道 B2-TimeOnly，seed 0，第 25,000 步 EMA，outZ，经验贝叶斯噪声底校准 EB 后接模型和 Protect。s1 用作独立重复。保护步骤只接收该通道的观测、有效噪声谱和估计。全流程新增训练步数和权重更新均为 0。第三件未见试件持续封存，未读取。']
    finding1(t,d)
    finding2(t)
    finding3(t)
    finding4(t,q)
    choice(t,d,q)
    return '\n\n'.join(t)+'\n'
