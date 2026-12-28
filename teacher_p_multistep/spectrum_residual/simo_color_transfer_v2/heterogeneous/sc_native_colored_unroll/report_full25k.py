"""Render the fixed comparisons without selecting a winning arm or seed."""
from full25k import S0,S1,CTRL,MEAN,MODELS,PRIMARY,REFS,ARMS


def render(table,ci,guard,app,info,errors,c0,c1,run,source):
    lines=[]
    def put(*s):
        lines.extend(s)
    def header(cols):
        put("| "+" | ".join(cols)+" |","|"+"|".join(["---"]+["---:"]*(len(cols)-1))+"|")
    def row(*cells):
        put("| "+" | ".join(map(str,cells))+" |")
    def val(t,p,w,g,m):
        a,=t[(t.panel==p)&(t.spectrum==w)&(t.gate==g)&(t.method==m)].itertuples()
        return a
    def f(r):
        return f"{r.f1:.2f}"
    def triplet(t,p,m):
        return " / ".join(f(val(t,p,w,3,m)) for w in PRIMARY)
    def pass_count(d):
        return f"{int(d['pass'].sum())}/{len(d)}"
    def main_rows(t,gate,ws):
        header(["板 / 谱","方法","F1 %","匹配 J","未匹配","LOH","弱阶 %","折记录"])
        for p in "QTF":
            for w in ws:
                for m in [MEAN,S0,S1,CTRL,*REFS]:
                    r=val(t,p,w,gate,m)
                    row(p+" / "+w,m,f(r),f"{r.matched:.3f}",f"{r.unmatched:.3f}",
                        f"{r.loh_err:.5f}",f"{r.weak_pct:.2f}" if p=="Q" else "—",int(r.n))
    put("# B2 全板冻结评测 · 25,000 步","",
        "所有 B2 分数仅来自末步 EMA 的 outZ。主判定固定为 5 dB、L4、gate 3 的 W / Mx / X。第三件实物继续封存，等待人工审核。","",
        f"[评测运行](https://github.com/soft-ice-cream/DENOISE/actions/runs/{run}) · "
        f"[代码与权重](https://github.com/soft-ice-cream/DENOISE/commit/{source}) · "
        "[完整性清单](FULL25K_SEAL.json) · [冻结方案](FULL25K_PLAN.md)","",
        "## 主结果","",
        "每格依次为 W / Mx / X 的 F1 百分数。TimeOnly 均值按两个种子的评分等权合并。","")
    header(["方法","Q","桁架 T","框架 F"])
    for m in [MEAN,S0,S1,CTRL,*REFS]:
        row(m,*[triplet(table,p,m) for p in "QTF"])
    g=guard[guard.method==MEAN]
    put("",f"TimeOnly 双种子均值通过 {pass_count(g)} 项 Q 高信噪比检查。"
        f"18 项基线 F1 复现最大绝对偏差为 {max(errors.values()):.8g} pp。","",
        "## 5 dB 逐谱结果 · gate 3","",
        "每谱覆盖 Q 的 96 个母体、T 的 6 个测点和 F 的 16 个工况。各自包含 O/V 两批。"
        "Q 对照真值，每个母体每批一折。T/F 每批轮换三次留一锤。折记录列含种子重复，不能把两个种子算成两套独立样本。"
        "LOH 是留一锤相对误差，越低越好。弱阶召回按命中总数除以弱阶总数。","")
    main_rows(table,3,PRIMARY)
    put("","## 相对四个归档方法的 F1 差值","",
        "单位为 pp，方向为本行 B2 减去列名方法。其余指标的逐项差值见[主表 CSV](results/full25k_summary.csv)。","")
    header(["板 / 谱","方法",*REFS])
    for p in "QTF":
        for w in PRIMARY:
            for m in [MEAN,S0,S1,CTRL]:
                a=val(table,p,w,3,m)
                row(p+" / "+w,m,*[f"{a.f1-val(table,p,w,3,b).f1:+.3f}" for b in REFS])
    put("","## 种子稳定性与同种子架构对照","",
        "Δ种子取 TimeOnly s0 减 s1。Δ架构取共享 s0 批次的 TimeOnly 减 MMSE-TopK。"
        "该对照同时包含移除 FiLM 与增加时域白化观测通道的变化。两个种子仅用于描述波动。","")
    header(["板 / 谱","对照","ΔF1 pp","ΔJ","Δ未匹配","ΔLOH","Δ弱阶 pp"])
    for p in "QTF":
        for w in PRIMARY:
            a=val(table,p,w,3,S0)
            for name,m in [("种子",S1),("架构",CTRL)]:
                b=val(table,p,w,3,m)
                row(p+" / "+w,name,f"{a.f1-b.f1:+.3f}",f"{a.matched-b.matched:+.3f}",
                    f"{a.unmatched-b.unmatched:+.3f}",f"{a.loh_err-b.loh_err:+.5f}",
                    f"{a.weak_pct-b.weak_pct:+.3f}" if p=="Q" else "—")
    put("","## Q 配对 Bootstrap · gate 3","",
        "TimeOnly 均值相对四个基线，列出点估计和 95% 区间。按 12 簇配对重采样 4,000 次，种子 298021。"
        "所有方法、种子对照、架构对照和 gate 4 诊断见[区间表](results/full25k_intervals.csv)。"
        "F1 与弱阶用 pp，forecast 用 LOH 相对变化率。区间反映簇间变异，不包含额外训练种子的不确定性。","")
    header(["谱","参照","ΔF1 pp","Δ弱阶 pp","Δ未匹配","ΔLOH %"])
    for w in PRIMARY:
        for b in REFS:
            x=ci[(ci.gate==3)&(ci.spectrum==w)&(ci.method==MEAN)&(ci.baseline==b)].set_index("metric")
            def fmt(k):
                r=x.loc[k]
                return f"{r.delta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
            row(w,b,*map(fmt,["f1","weak","unmatched","forecast"]))
    put("","## Q 高信噪比风险 · gate 3","",
        "相对 raw，95% 区间下界须满足 F1 ≥ −1 pp、弱阶 ≥ −2 pp，上界须满足能量比 ≤ 1.05、LOH 增幅 ≤ 5%。"
        "能量比为残差能量除以配对加噪能量后逐条取均值。Probe 输入无加噪，保持原协议的 L16 谱和配对能量分母。"
        "原协议在 W 上没有高信噪比工况。下表每项覆盖 Mx 和 X 各五种条件。","")
    def risk(t):
        header(["方法","F1","弱阶","能量","LOH","合计","通过率"])
        for m in [MEAN,S0,S1,CTRL]:
            x=t[t.method==m]
            row(m,*[pass_count(x[x.metric==k]) for k in ["f1","weak","energy","forecast"]],
                pass_count(x),f"{100*x['pass'].mean():.1f}%")
    risk(guard)
    put("","### 逐条件检查","",
        "下表给出四个判定边界，各项按未舍入值判定。[逐项门禁与完整区间](results/full25k_guard.csv)","")
    header(["方法","谱","工况","F1 下界","弱阶下界","能量上界","LOH 上界 %","未通过项"])
    for (m,w,db,cal,kind),x in guard.groupby(["method","spectrum","db","cal","kind"]):
        x=x.set_index("metric")
        failed="、".join(x.index[x["pass"]==0]) or "无"
        row(m,w,f"{kind} {db} {cal}",*[f"{x.loc[k,x.loc[k,'bound']]:.3f}" for k in
                                        ["f1","weak","energy","forecast"]],failed)
    put("","## 诊断 · gate 4","",
        "沿用相同输入与 H1，筛选至少四阶稳定极点，单独执行 LSFD。此表不参与主判定。","")
    main_rows(table,4,PRIMARY)
    put("","## 训练与核验","",
        "三组均为本机 RTX 3070、FP32、32 条一批、每批 4 条纯噪声。"
        "AdamW 线性预热 500 步至 0.0003，余弦退火至 0.00001，EMA 0.999，梯度裁剪 1.0。"
        "两个 s0 模型逐步复用同一批张量。s1 独立抽样。下表损失为最后 500 步均值。","")
    header(["权重","参数","损失","最大相对缩放误差","奇对称 / 串扰 / 旁路"])
    for m in ARMS:
        a=info["arms"][m]
        row(f"[{m}](results/full25k/{a['file']})",a["parameters"],
            f"{info['windows'][-1]['arms'][m]['loss']:.5f}",
            f"{max(a['final']['relative_scale'].values()):.3g}","0 / 0 / 0")
    put("","[训练日志、权重 SHA-256 与逐项自检](results/full25k/training.json)","",
        "原链路按输入和自谱指纹逐条核对。Wsingle、SC-MC 先独立复现，差值统一相对归档评分。","")
    header(["板 / 谱","Wsingle 绝对偏差 pp","SC-MC 绝对偏差 pp"])
    for p in "QTF":
        for w in PRIMARY:
            row(p+" / "+w,*[f"{errors[p+'/'+w+'/'+m]:.9g}" for m in REFS[:2]])
    put("",f"基线与正式评测分别执行 {c0['h1']:,}、{c1['h1']:,} 次 H1 和相同次数的 pLSCF，"
        f"分别执行 {c0['lsfd']:,}、{c1['lsfd']:,} 次 LSFD。正式评测累计 {c1['b2_waveforms']:,} 条单通道推理，含独立压力测试。","",
        "## appendix_R · 独立压力测试","",
        "以下结果仅供压力诊断。R 不进入前述主表、均值、门禁通过率或决策。"
        "[附录数据](results/full25k_appendix_R.csv)单独包含 5 dB 评分、Q 配对区间与高信噪比检查。","")
    r=app[app.record_type=="5dB"]
    header(["板","方法","gate 3 F1 %","gate 3 未匹配","gate 4 F1 %","gate 4 未匹配"])
    for p in "QTF":
        for m in [MEAN,S0,S1,CTRL,*REFS]:
            a,b=[val(r,p,"R",g,m) for g in (3,4)]
            row(p,m,f(a),f"{a.unmatched:.3f}",f(b),f"{b.unmatched:.3f}")
    put("","### R 高信噪比附录","")
    risk(app[app.record_type=="guard"])
    return "\n".join(lines)+"\n"
