"""Render verified Stage B tables without inference or threshold selection."""
from eth_tables import ref, np, pd, ST, EB, P, MAIN, PANELS

LABEL={'Raw':'Raw','Wsingle':'Wsingle',ST:ST,P:'B2+P',EB:'B2+EB+P'}
SPECS=['W','Mx','HetColor']


def fmt(v,n=3):
    return '—' if pd.isna(v) else f'{v:.{n}f}'


def table(names,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [names,['---']+['---:']*(len(names)-1),*rows])


def reftext(a,inv):
    rows=[];trace=[]
    for k,m in a['score'].items():
        groups=[g[k] for g in a['groups'].values()]
        rows.append([k,fmt(a['windows'][k],6),m['coverage'],sum(g['matched'] for g in groups),
            fmt(m['df_pct'],6),fmt(m['dz_pct']),fmt(100*m['stable4_rate'],2),fmt(m['cost'],6)])
        for order in a['test26_mode1_trace'][k]:
            if not order['candidates']:
                trace.append([k,order['order'],*['—']*6,order['reason']])
            for c in order['candidates']:
                trace.append([k,order['order'],fmt(c['hz'],6),fmt(c['real'],7),fmt(c['debiased_real'],7),
                    str(c['track_id'])+(' 续' if c['continued'] else ' 新'),c['track_len'],
                    '是' if c['representative'] else '否',c['reason'] or '保留轨迹'])
    desc=[]
    for k in ['exp20','exp30']:
        order,c=next((r['order'],c) for r in a['test26_mode1_trace'][k] for c in r['candidates']
                     if c['representative'] and c['track_len']==9)
        desc.append(f"{k} 的第 {order} 阶代表极点去偏实部为 {c['debiased_real']:+.7f} s⁻¹")
    comparison=[]
    for i,g in a['groups'].items():
        comparison.append([i,len(g['long'])]+[f"{g[k]['matched']} / {g[k]['stable4']} / {g[k]['df']:.5f} / {g[k]['dz']:.3f}" for k in a['windows']])
    checks=[[k,*[s[n] for n in ('cross_sensor_leakage','sensor_permutation_err','odd_max','zero_noise_max')],
        *[f'{v:.3e}' for v in s['relative_scale'].values()]] for k,s in inv['seeds'].items()]
    return f"""## 表 1　参考模态与模型不变量

{table(['短窗','α (s⁻¹)','覆盖 /128','匹配 /308','频差 %','阻尼差 %','稳定率 %','代价'],rows)}

只有 exp10、exp15、exp20 同时满足全覆盖和代价低于矩形窗。按 df_pct + dz_pct / 100 + 1 − stable4_rate 取最小值，统一锁定 **exp20**。全板 256 锤力谱峰值 11.03516 Hz，峰后至 50 Hz 未达到 −10 或 −20 dB 滚降。评测固定为 0.8–20 Hz。短窗末到下一锤或有效记录末端至少 {a['min_margin']} 点。

Test 26 的 8,192 点参考一阶为 1.68713 Hz，阻尼比 0.15804%。矩形窗在 1.55–1.85 Hz 内最长轨迹仅 2 阶。exp20 和 exp30 均有从 24 到 40 阶的 9 阶轨迹。{'，'.join(desc)}。后者对应非正阻尼，整条轨迹被剔除。exp20 保留的一阶为 {a['groups']['26']['reference'][0]['f']:.6f} Hz。追踪可以确认筛选路径，无法单凭这些观测确定估计误差的唯一物理来源。

<details><summary>32 组完整对齐表。每格为匹配数 / 其中 ≥4 阶数 / 频差 % / 阻尼差 %</summary>

{table(['Test','长窗数',*a['windows']],comparison)}

</details>

<details><summary>Test 26 逐阶追踪。频率取虚部除以 2π，实部单位为 s⁻¹。淘汰原因按轨迹代表极点判定</summary>

{table(['窗','阶','Hz','加窗实部','去偏实部','轨迹','长度','代表','结果'],trace)}

</details>

原生 Test 1 第 1 锤 A–F 六路均有 γ > 0。B2+EB+P 的 Mode A 逐行推理通过全部硬断言。后三列为相对缩放误差。

{table(['种子','串扰','置换','奇对称','零噪声','−3.7','0.001','1000'],checks)}
"""



def native_text(n,gamma):
    rows=[]
    for gate in [3,4]:
        for panel in PANELS:
            for m in MAIN:
                v=n[(n.gate==gate)&(n.panel==panel)&(n.method==m)].iloc[0]
                rows.append([LABEL[m],panel,gate,*[fmt(v[k],4) for k in ('f1','J','U','df','df_p90','dz','std_zeta_pp','mac','mac_p10','loh')]])
    tele=[]
    for panel,s in gamma['groups'].items():
        for k,g in s.items():
            tele.append([k,panel,g['n'],*[fmt(g.get(k),4) for k in ('p05','p50','p95','frac_zero','frac_one','quiet_rms_median','tail_rms_median','quiet_over_tail_db_median')]])
    return f"""## 表 2　原生单锤，零加噪

{table(['方法','面板','gate','F1 %','J','U','频差 %','P90 %','阻尼差 %','σζ pp','MAC','P10','LOH'],rows)}

全板 gate=3，EB 将 B2 的 F1 从 80.38% 提到 80.87%，LOH 从 0.2168 降至 0.2069。与 Raw 相比，U 从 0.820 降至 0.811，但 F1 下降 3.72 pp，频率误差、阻尼误差和 LOH 均增大，MAC 也下降。**原生无损目标未达成**。建议在这类原生记录上保留 Raw 对照。

## 表 3　原生 EB 遥测

{table(['分层','面板','行数','p05','p50','p95','γ=0','γ=1','击前 RMS','尾窗 RMS','比值 dB'],tele)}

每条响应只计一次。drive 为激励同轴，cross 为正交轴。low、mid、high 按 Stage A 的观测比划为 ≤10、(10,20]、>20 dB。first 是第一锤，later 为第 2–8 锤。击前列取首锤前候选段，尾窗取各锤力峰前第 420 至第 21 点，均为去均值 RMS 的中位数（m/s²）。比值列先逐条取 20 log₁₀ 再取中位数。

击前 RMS 高于尾窗的 hot 组中 γ 中位数为 0.904，低于或等于尾窗的 cool 组为 1.000。hot 有 3.62% 直接旁路，cool 为 0。说明部分偏热估计被回压，但首锤和后续锤的 γ 中位数都为 1，无法仅凭这些分层把偏热归因于搬动。>20 dB 组中没有一条直接旁路。
"""


def ci(r,k,n):
    if pd.isna(r[k]):return '—'
    return f"{r[k]:.{n}f} [{r[k+'_lo']:.{n}f}, {r[k+'_hi']:.{n}f}]"


def pressure(c,e):
    a=c[c.method.isin(MAIN)].copy()
    a['rank']=a.method.map(dict(zip(MAIN,range(len(MAIN)))))
    a=a.sort_values(['panel','gate','db','spectrum','rank','K'])
    head=['工况','方法','K','F1 %','J','U','阻尼差 %','MAC','LOH','K8 留一']
    lines=['## 表 4　加噪赛道与成对 95% 区间','',
        '每个工况以相同的 Test 索引同时抽取各方法、各 K，抽样 4,000 次，种子 298021，取 2.5% 和 97.5% 分位数。主面板抽 32 组，子集独立抽 28 组。下表为均值及区间。CSV 的 delta_* 是相对同 K Raw 的组内差值及其成对区间，F1 差值单位为 pp。','']
    for panel in PANELS:
        for gate in (3,4):
            u=a[(a.panel==panel)&(a.gate==gate)]
            rows=[]
            for r in u.to_dict('records'):
                rows.append([f"{r['db']} {r['spectrum']}",LABEL[r['method']],r['K'],ci(r,'f1',2),
                    fmt(r['J']),fmt(r['U']),ci(r,'dz',2),ci(r,'mac',4),ci(r,'loh',3),ci(r,'loo7',3)])
            caption=f"{panel} · gate={gate} · "+('主指标' if gate==3 else '诊断')
            lines.extend([f'<details><summary>{caption}</summary>','',table(head,rows),'','</details>',''])
    lines.extend(['### 5 dB HetColor 主面板的配对差值',''])
    focus=a[(a.panel=='all32')&(a.gate==3)&(a.db==5)&(a.spectrum=='HetColor')&(a.method!='Raw')]
    lines.append(table(['方法','K','ΔF1 pp','ΔU','Δ阻尼误差 pp','ΔMAC','ΔLOH'],
        [[LABEL[r['method']],r['K'],*[ci(r,'delta_'+k,4 if k=='mac' else 3)
        for k in ['f1','U','dz','mac','loh']]] for r in focus.to_dict('records')]))
    lines.extend(['','## 表 5　等效原始锤数与振型关系','',
        '标尺按 log₂ K 分段线性插值，F1 和 MAC 越高越好，阻尼误差和 LOH 越低越好。超出整条标尺标为 >8.0 或 <1.0。† 表示 non-monotone，方括号是所有交点的最小至最大 K，此范围只反映反解歧义。单一交点时两端相等。超出标尺时不外推。','',
        '**LOH 的可识别范围**　Raw-K8 全部用于拟合，没有独立第九锤。K8 的 LOH 留空，另列八折留一结果，每折以其余 7 锤合成 H₁ 并预测第 8 锤。LOH 的 K_eff 以实际拟合数 1、2、4、7 标定，最高只报 >7.0。最后一列另按采集数 1、2、4、8 标注同一交叉验证端点，便于估算采集成本。其他三项均按完整 1、2、4、8 标尺计算。',''])
    for panel in PANELS:
        for gate in (3,4):
            u=a[(a.panel==panel)&(a.gate==gate)]
            keys=['db','spectrum','method','K','metric']
            v=e[(e.panel==panel)&(e.gate==gate)].set_index(keys)
            rows=[];shape=[]
            for r in u.to_dict('records'):
                name=[f"{r['db']} {r['spectrum']}",LABEL[r['method']],r['K']]
                shape.append([*name,*[fmt(r[k],4) for k in ['mac','mac_p10','mac1','mac2','mac3','mac4','amp_db','amp_pct','phase_deg']]])
                if r['method']=='Raw':continue
                vals=[]
                for metric in ('f1','dz','mac','loh'):
                    key=tuple(r[k] for k in keys[:-1])+(metric,)
                    flag='†' if v.at[key,'status']=='non-monotone' else ''
                    vals.append(str(v.at[key,'K_eff'])+flag)
                rows.append([*name,*vals,str(v.at[key,'K_eff_LOH_acquired8_CV'])+flag])
            lines.extend([f'<details><summary>{panel} · gate={gate} · 等效锤数与幅相</summary>','',
                table(['工况','方法','K','F1','阻尼','MAC','LOH','LOH 采集数 CV'],rows),'',
                table(['工况','方法','K','MAC','P10','1.70','2.58','4.17','6.30','幅差 dB','幅差 %','相差 °'],shape),
                '','</details>',''])
    return '\n'.join(lines)


def sensitivity(s):
    a=pd.DataFrame(s['mean_delta'])
    b=pd.DataFrame(s['by_test'])
    a=a[(a.method.isin(MAIN))&(a.K<=2)]
    rows=[]
    for r in a.to_dict('records'):
        x=b
        for k in ('db','spectrum','method','K','gate'):x=x[x[k]==r[k]]
        assert len(x)==4
        rows.append([r['spectrum'],LABEL[r['method']],r['gate'],r['K'],
            *[fmt(r[k],4) for k in ['f1','J','U','dz','mac','loh']],
            *[fmt(t,2) for t in x.sort_values('test').delta_f1]])
    return '## 表 6　九锤敏感性\n\n采用固定前 8 锤参考。结果为后 8 锤减前 8 锤。两次重叠的 7 锤沿用相同噪声与静默样本，四组等权。最后四列是单组 F1 变化（pp）。\n\n'+table(
        ['工况','方法','gate','K','ΔF1 pp','ΔJ','ΔU','Δ阻尼 pp','ΔMAC','ΔLOH','T4','T29','T30','T31'],rows)


PROTOCOL="""## 复核口径

- [原生明细汇总](results/eth_native.csv)、[γ 记录](results/eth_native_gamma.json)、[曲线与置信区间](results/eth_khit_curve.csv)、[等效锤数](results/eth_keff_summary.csv)、[九锤对照](results/eth_9hit_sensitivity.json)、[参考审计](results/ref_modal_audit.json)、[不变量](results/invariants_eth.json) 和 [哈希清单](ETH_MULTI_SENSOR_SEAL.json)。
- all32 为 32 组按时间取前 8 锤，exact28 剔除有 9 锤的 Test 4、29、30、31。原生主面板 256 锤，共 1,536 条响应。100 Hz，同步取 t₀−4 起 2,048 点，先扣除各组击前均值。无补零或重采样。力通道不做去噪、加噪或标定调整。所有模型均接收未加窗波形。随后在响应和力上同步加窗，按互谱和除以力自谱和计算 H₁，分母加频带内峰值的 10⁻³⁰ 倍。
- pLSCF 8–40 阶，步长 2。相邻阶用仓库阻尼判据与一个短窗频点配对，按轨迹长度降序去重。LSFD 在加窗极点上拟合，报告固有频率及阻尼比时给实部加回 α。各组 8 锤原生 gate=3 参考固定不变。以两个短窗频点（0.09765625 Hz）一对一配对，J 为 MAC ≥0.8 的配对数，U 仅计未配对预测，MAC 拒判单列 rejected。F1 为 200 J / (预测数 + 参考数)。gate=4 仅作诊断。
- 单锤或连续不重叠 K 锤分别辨识，F1、J、U 和 LOH 在组内等权。LOH 为 LSFD 合成 FRF 对每个未参与拟合的原生单锤 FRF 的相对二范数误差均值。频差和阻尼差取命中项相对误差中位数，频率另给 P90。σζ 是逐参考模态至少两次命中的样本标准差均值，单位 pp。MAC、P10 和幅相统计涵盖频率已配对项，含 MAC 拒判，避免筛掉低相关结果。取 C/A、D/B、E/A、F/B 复比相对参考的绝对幅比偏差及包裹相角绝对值，逐对误差见 CSV。弱分量接近零时比值可能很大。
- 所有统计先组内后组间等权，缺项不填零。SC-Tune、B2+P、B2+EB+P 为两个种子逐 Test 指标等权平均，单种子另列于 CSV。P 指冻结 single.protect。B2 只用 step 25000 EMA outZ 和 eb_core Mode A。SC-Tune 仅取冻结 C 的 _control 与两只 Tune 头，沿用 single 的正负推理、归一化和 protect。原生 PSD 为击前 Welch（Hann 256、重叠 128、去常值），内部功率密度乘 50、端点乘 100 后对数插值到 1,025 点。
- 加噪种子 20261230，按 Test 和原事件编号索引。逐响应按 2,048 点能量精确标定，另取 4 段独立噪声，以 single.scalar 做 L4（正交周期图均值、5 点平滑及冻结收缩）。W 为白噪。Mx 将 fixture.expose 的 D/L 三通道随机排列规则独立使用两次。HetColor 六通道各自等概率取白、红、蓝、单峰、双峰，允许重复。红蓝在 0–50 Hz 上功率变化 −20/+20 dB，峰中心均匀取 17–409 频点、高斯标准差 2–12 点、峰高为底谱的 99 倍。同步随机创新用于不同谱和信噪比，方法间严格配对。这些是本次未指定细节的实现选择。
- 重放时设置 ETH_DATA_DIR 指向 Stage A 数据缓存、ETH_WORK 指向仓库外的空目录，设置 RUNNER_TEMP 指向临时目录，限制 BLAS 为单线程。依序执行 eth_ref_check.py、eth_invariants.py、eth_run.py native 8、eth_tables.py native、eth_run.py stress 8、eth_curve.py、eth_report.py 和 eth_seal.py。复核已发布版本可直接运行 eth_seal.py verify。重放时保留原始 Stage A 校验项，最终清单不对自身递归哈希。
"""


def key_results(c,e,s):
    selected=c[(c.gate==3)&(c.method==EB)]
    k=e[(e.gate==3)&(e.method==EB)].set_index(['panel','db','spectrum','K','metric'])
    rows=[]
    for r in selected.sort_values(['panel','db','spectrum','K']).to_dict('records'):
        vals=[]
        for col in ('f1','dz','mac','loh'):
            ix=(r['panel'],r['db'],r['spectrum'],r['K'],col)
            vals.append(str(k.at[ix,'K_eff'])+('†' if k.at[ix,'status']=='non-monotone' else ''))
        rows.append([r['panel'],str(r['db'])+' '+r['spectrum'],r['K'],fmt(r['f1'],2),
            ci(r,'delta_f1',2),fmt(r['delta_U']),*vals])
    focus=c[(c.gate==3)&(c.db==5)&(c.spectrum=='HetColor')&(c.panel=='all32')]
    idx=focus.set_index(['method','K'])
    def v(m,j,col):return idx.at[(m,j),col]
    x=v(EB,1,'f1')
    z=pd.DataFrame(s['by_test'])
    z=z[(z.method==EB)&(z.gate==3)&(z.K==1)]
    flags=[]
    for spec in ('native','HetColor'):
        sub=z[z.spectrum==spec].sort_values('test')
        i=sub.delta_f1.abs().idxmax()
        flags.append(f"{spec} 的平均 F1 变化为 {sub.delta_f1.mean():+.2f} pp，最大单组变化为 Test {int(sub.loc[i,'test'])} 的 {sub.loc[i,'delta_f1']:+.2f} pp")
    headline=f"""# ETH Zürich × Polimi 四层剪切框架｜多测点零训练评测

**Stage B 完成。** 只评估健康态锤击数据，未训练、未改权重、未接触第三件未见实物。以下结论以 gate=3 为主，gate=4 单列诊断。参考模态来自同组原生 8 锤，与待评波形共享冲击，不能视为独立物理真值。

- **原生保真**　单锤 Raw 的 F1 为 84.58%，B2+EB+P 为 80.87%，未满足原生无损目标。
- **5 dB HetColor**　单锤 Raw 为 {v('Raw',1,'f1'):.2f}%，B2+EB+P 为 {x:.2f}%，成对变化 {ci(idx.loc[(EB,1)].to_dict(),'delta_f1',2)} pp。相同输入下，B2+P 为 {v(P,1,'f1'):.2f}%，加 EB 的增量为 {x-v(P,1,'f1'):+.2f} pp。相对 Raw 的总收益不能全部归给 EB。
- **一致性**　同工况下 Raw → B2+EB+P 的单锤 MAC 为 {v('Raw',1,'mac'):.4f} → {v(EB,1,'mac'):.4f}，相位差绝对误差为 {v('Raw',1,'phase_deg'):.2f}° → {v(EB,1,'phase_deg'):.2f}°，幅比绝对误差为 {v('Raw',1,'amp_db'):.2f} → {v(EB,1,'amp_db'):.2f} dB。U 为 {v('Raw',1,'U'):.3f} → {v(EB,1,'U'):.3f}。这几项须与 F1 同时判断。
- **选锤敏感性**　对 B2+EB+P 单锤，{'。'.join(flags)}。仅有 4 个九锤测试，不据此推断所有布置都对选锤不敏感。

## 快速查阅 · B2+EB+P 对同锤数 Raw

ΔF1 附成对 95% 区间，ΔU 为未配对极点数变化。右四列均为不同指标对应的等效原始锤数。† 为非单调标尺，详见表 5。

"""
    return headline+table(['面板','工况','K','F1 %','ΔF1 pp','ΔU','F1 锤数','阻尼锤数','MAC 锤数','LOH 锤数'],rows)


def paired_eb():
    from eth_tables import collect
    native=collect('native')[0]
    stress=collect('stress')[0]
    rng=np.random.default_rng(298021)
    picks=rng.integers(0,32,size=(4000,32))
    rows=[]
    for d in (native,stress):
        z=d[(d.offset==0)&(d.gate==3)&d.method.isin([EB,P])]
        for (db,sp,k),a in z.groupby(['db','spectrum','K']):
            cols=['f1','U','dz','mac','loh']
            def for_method(m):
                x=a[a.method==m].sort_values('test')
                assert x.test.tolist()==list(range(1,33))
                return x[cols].to_numpy()
            delta=for_method(EB)-for_method(P)
            lo,hi=np.nanquantile(np.nanmean(delta[picks],axis=1),[.025,.975],axis=0)
            rows.append([f'{db} {sp}' if db else sp,k,*[f'{m:+.4f} [{l:+.4f}, {h:+.4f}]'
                for m,l,h in zip(np.nanmean(delta,axis=0),lo,hi)]])
    return ('### EB 的独立增量\n\n32 组 gate=3，B2+EB+P 减 B2+P。使用相同的 4,000 次 Test 级成对重抽。\n\n'
            +table(['工况','K','ΔF1 pp','ΔU','Δ阻尼差 pp','ΔMAC','ΔLOH'],rows))


def main():
    n=pd.read_csv(ref.RES/'eth_native.csv')
    c=pd.read_csv(ref.RES/'eth_khit_curve.csv')
    e=pd.read_csv(ref.RES/'eth_keff_summary.csv',dtype={'K_eff':str,'K_eff_LOH_acquired8_CV':str})
    s=ref.read(ref.RES/'eth_9hit_sensitivity.json')
    parts=[key_results(c,e,s),reftext(ref.read(ref.RES/'ref_modal_audit.json'),ref.read(ref.RES/'invariants_eth.json')),
        native_text(n,ref.read(ref.RES/'eth_native_gamma.json')),pressure(c,e),paired_eb(),
        sensitivity(s),interpretation(c,s),PROTOCOL]
    (ref.OUT/'ETH_MULTI_SENSOR_REPORT.md').write_text('\n\n'.join(v.strip() for v in parts)+'\n',encoding='utf8',newline='\n')


def interpretation(c,s):
    focus=c[(c.panel=='all32')&(c.gate==3)&(c.K==1)&(c.method==EB)]
    rows=[]
    for r in focus.sort_values(['db','spectrum']).to_dict('records'):
        rows.append([str(r['db'])+' '+r['spectrum'],ci(r,'delta_mac',4),ci(r,'delta_amp_db',3),
                     ci(r,'delta_phase_deg',2),*[fmt(r['delta_mac'+str(i)],4) for i in range(1,5)]])
    a=pd.DataFrame(s['by_test'])
    a=a[(a.K==1)&(a.gate==3)&(a.method.isin([EB,'Raw']))]
    x=a.pivot(index=['test','spectrum'],columns='method',values=['first_f1','last_f1'])
    signs=[]
    for sp in ['native','HetColor']:
        h=x.xs(sp,level='spectrum')
        first=h.first_f1[EB]-h.first_f1.Raw
        last=h.last_f1[EB]-h.last_f1.Raw
        signs.append(f"{sp} 前后两次选锤的平均优势分别为 {first.mean():+.2f}、{last.mean():+.2f} pp，"
                      f"有 {int((np.sign(first)!=np.sign(last)).sum())}/4 组差值符号变化")
    return f"""## 工程判断与限制

{table(['单锤全板','ΔMAC','Δ幅差 dB','Δ相差 °','ΔMAC₁','ΔMAC₂','ΔMAC₃','ΔMAC₄'],rows)}

以上为 B2+EB+P 相对 Raw 的 gate=3 配对变化。幅差和相差正值表示误差增加。按 Test 配对不等于按相同极点配对，不同方法检出的弱模态集合可能不同。即使 MAC 提高，也不能直接断言节点间的相位关系得到了保持。参考振型的近零分量对幅相指标尤其敏感。

{ '。'.join(signs) }。这里的优势为 B2+EB+P 减 Raw 的单锤 F1。原生与加噪应分别作决策，不宜从一个谱型或单个 K_eff 推出通用省锤倍数。

试验直接检验的是逐通道去噪加多测点 SIMO 识别。F1 与 LOH 成对改善的噪声工况可考虑减少初筛锤数。涉及阻尼验收、弱分量振型或跨点相位时，应保留原生多锤复核及 SIMO 联合识别。本次没有多通道神经去噪对照，不能据此量化联合去噪的额外收益。测试间共享同一结构和固定测点，区间反映 32 个测试布置内的波动，不能外推为不同结构的总体区间。"""


if __name__=='__main__':main()
