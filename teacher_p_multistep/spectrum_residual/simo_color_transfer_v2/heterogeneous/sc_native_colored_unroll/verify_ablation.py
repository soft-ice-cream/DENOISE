"""Independent checks for the T-only cumulative ablation. Never schedules more work."""
import os
import sys
import pandas as pd
import numpy as np

from probe3k import (HERE, H, REPO, OUT, HIST, BASELINE, REFS, METRICS, KEYS,
                     GROUP, PRIMARY, csv, sha, read, save, archived, validate_symmetry)
import diagnose_zf0 as diag

D = OUT/"ablation3k"
ARMS = ["B2-SmoothInit", "B2-MMSE-TopK", "B2-TimeOnly"]
ENDS = ["outZ","outX"]
NAMES = [a+"_"+x for a in ARMS for x in ENDS]
BASE = ["B2-Base_"+x for x in ENDS]
REPORT = HERE/"ABLATION3K_REPORT.md"
TABLE = OUT/"ablation3k_summary.csv"
SEAL = HERE/"ABLATION3K_SEAL.json"
TRAIN_FILES = ("train_ablation.py","train.py","audit.py","synth_data.py","model.py","losses.py",
               "ablation3k/model.py","ablation3k/losses.py","ablation3k/synth_data.py")


def strict_checks(checks):
    validate_symmetry(checks)
    assert all(v["relative_odd"]==0 for v in checks.values())


def training_evidence():
    diag.verify()
    cfg = read(D/"preflight.json")
    assert cfg["diag_sha256"]==sha(D/"zf0_diag.json")
    assert cfg["code"] == {name:sha(HERE/name) for name in TRAIN_FILES}
    assert cfg["generator"]["scalar_max_error"]==0
    assert cfg["generator"]["single_sha256"] == sha(H/"sc_joint_ema/single.py")
    assert cfg["generator"]["core_sha256"] == sha(H/"mc_quiet/qe_core.py")
    assert (cfg["seed"],cfg["negative_seed"],cfg["batch"],cfg["steps"],cfg["negative_rows"])==(0,0,32,3000,4)
    log = csv(D/"training.csv")
    assert len(log)==9000 and set(log.arm)==set(ARMS)
    assert log.grad_norm.gt(0).all() and np.isfinite(log.drop(columns="arm")).all().all()
    log_hash = sha(D/"training.csv")
    fingerprint = read(OUT/"probe3k/B2-Base.json")["stream_sample_sha256"]
    weights, params, streams = {}, {}, set()
    for a in ARMS:
        strict_checks(cfg["arms"][a]["initial"])
        params[a]=cfg["arms"][a]["parameters"]
        assert 150000<=params[a]<=400000
        meta=read(D/(a+".json"))
        strict_checks(meta["final"])
        assert (meta["seed"],meta["arm"],meta["batch"],meta["steps"])==(0,a,32,3000)
        assert (meta["warmup"],meta["grad_clip"],meta["ema_decay"])==(500,1.,.999)
        assert meta["file"]==a+"-ema-s0-step3000.pt"
        assert meta["sha256"]==sha(D/meta["file"]) and meta["log_sha256"]==log_hash
        weights[a]=meta["sha256"]
        assert meta["stream_sample_sha256"]==fingerprint
        if a!=ARMS[0]:
            streams.add(meta["mixed_sample_sha256"])
        negative, weight = (0,0.) if a==ARMS[0] else (4,.05)
        assert meta["negative_rows"]==negative and meta["extra_weight"]==weight
        t=log[log.arm==a]
        assert t.negative_rows.eq(negative).all()
        np.testing.assert_array_equal(t.step,np.arange(1,3001))
        lr=np.where(t.step<=500,3e-4*t.step/500,
                    1e-5+1.45e-4*(1+np.cos(np.pi*(t.step-500)/2500)))
        np.testing.assert_allclose(t.lr,lr,atol=1e-14,rtol=1e-10)
        np.testing.assert_allclose(t.loss,t.wave+.5*t.stft+weight*t.extra,rtol=1e-5)
    assert len(streams)==1 and None not in streams and len(set(weights.values()))==3
    assert params[ARMS[0]]==params[ARMS[1]]
    return dict(weights=weights,parameters=params,seed=0,updates_per_arm=3000,
                base_stream=fingerprint,mixed_stream=next(iter(streams)))


def summarize(folds):
    refs = archived()
    assert set(folds.panel)=={"T"} and np.isfinite(folds[METRICS]).all().all()
    assert folds.f1.between(0,100).all() and folds[METRICS[1:]].ge(0).all().all()
    wanted = pd.MultiIndex.from_product([range(6),PRIMARY,["O","V"],range(3),
                                         REFS[:2]+NAMES,[3,4]])
    actual = pd.MultiIndex.from_frame(folds[KEYS+["method","gate"]])
    assert actual.is_unique and len(actual)==len(wanted) and actual.isin(wanted).all()
    for col in ["raw","force","Y","S","H1","output"]:
        assert folds[col].str.fullmatch("[0-9a-f]{64}").all()
    assert folds.groupby(KEYS+["method"])[["H1","output"]].nunique().eq(1).all().all()
    assert folds.groupby(KEYS[:-1])[["Y","S","raw","force","case"]].nunique().eq(1).all().all()
    old = csv(OUT/"probe3k/folds.csv")
    zf = csv(D/"diagnostic_folds.csv")
    keys = KEYS+["gate"]
    fields = ["case","raw","force","Y","S"]
    anchor = folds[folds.method=="Wsingle"].set_index(keys)[fields].sort_index()
    for df,name in [(old,BASE[0]),(old,BASE[1]),(zf,"zf0_only")]:
        pd.testing.assert_frame_equal(anchor,df[df.method==name].set_index(keys)[fields].sort_index())
    scores = folds.groupby(GROUP)[METRICS].mean()
    errors = {}
    for ref,tag in zip(REFS[:2],["wsingle","scmc"],strict=True):
        diff = scores.loc[ref].f1-refs.loc[ref].f1
        errors[tag+"_repro_max_abs_diff"]=float(diff.xs(3,level="gate").abs().max())
    assert max(errors.values())<.05
    compared = pd.concat([folds[folds.method.isin(NAMES)],old[old.method.isin(BASE)],
                          zf[zf.method=="zf0_only"]],ignore_index=True)
    estimates=compared.groupby(GROUP)[METRICS].mean()
    estimates["n"]=compared.groupby(GROUP).size()
    assert estimates.n.eq(36).all()
    joined=pd.concat([refs,estimates])
    rows=[]
    for g in (3,4):
        for w in PRIMARY:
            for m in REFS+["zf0_only"]+BASE+NAMES:
                r=joined.loc[(m,w,g)]
                arm,end = m.rsplit("_",1) if m in BASE+NAMES else (m,"")
                row=dict(panel="T",spectrum=w,gate=g,method=m,arm=arm,endpoint=end,
                         db=5,cal="L4",n=int(r.n),**{k:r[k] for k in METRICS})
                for ref in REFS+["zf0_only",BASE[0]]:
                    v=joined.loc[(ref,w,g)]
                    for col in METRICS:
                        row[col+"_vs_"+ref+("_pp" if col=="f1" else "")]=r[col]-v[col]
                rows.append(row)
    table=pd.DataFrame(rows)
    assert len(table)==72 and np.isfinite(table.select_dtypes("number")).all().all()
    return table, errors


def gates(table):
    decisions = {}
    primary = table[table.gate==3]
    for method in NAMES:
        group=primary[primary.method==method].set_index("spectrum")
        assert set(group.index)==set(PRIMARY) and len(group)==3
        white=float(group.loc["W","f1"])
        color=float(group.loc[["Mx","X"],"f1"].mean())
        unmatched=float(group.unmatched.mean())
        checks=dict(unmatched=unmatched<=3.8, color=color>35.10, white=white>=39.)
        decisions[method]=dict(W=white,Mx_X=color,unmatched=unmatched,checks=checks,
                               meets_all=all(checks.values()))
    return decisions


def render(table, tests, evidence, replay, errors):
    diagnostic=read(D/"zf0_diag.json")
    passed = [m for m,v in tests.items() if v["meets_all"]]
    lines = ["# B2 三臂消融 · 桁架 T，3,000 步","",
             "**等待人工审核。** 仅运行 T0、T1，5 dB、L4、W/Mx/X，未启动 25,000 步及 Q、F 评测。","",
             "## 放行门槛","",
             "同时满足三项的端点为 " + ("、".join(passed) if passed else "无") + "。"
             "按 gate 3 未舍入的结果逐端点判定。outZ 为主，outX 作对照。"
             "须三谱平均 unmatched ≤ 3.8、Mx/X 平均 F1 > 35.10%、W F1 ≥ 39.0%。","",
             "|臂与端点|三谱 unmatched|Mx/X F1 %|W F1 %|未达项|",
             "|---|---:|---:|---:|---|"]
    for name,v in tests.items():
        failed = [label for k,label in (("unmatched","未配对"),("color","有色谱"),("white","白谱"))
                  if not v["checks"][k]]
        lines.append(f"|{name}|{v['unmatched']:.4f}|{v['Mx_X']:.4f}|{v['W']:.4f}|{'、'.join(failed) or '无'}|")
    lines += ["","## 逐层变化","",
              "表中 Δ 为后者减前者，仅用 gate 3。未配对、LOH 越低越好。每个端点独立比较。","",
              "|变更|端点|Δ Mx/X F1 (pp)|Δ W F1 (pp)|Δ 三谱 matched|Δ 三谱 unmatched|Δ 三谱 LOH|",
              "|---|---|---:|---:|---:|---:|---:|"]
    def block(m,g):
        return table[(table.method==m)&(table.gate==g)].set_index("spectrum")[METRICS]
    for end in ENDS:
        prev="B2-Base_"+end
        for arm,label in zip(ARMS,["Base → A","A → B","B → C"],strict=True):
            name=arm+"_"+end
            diff=block(name,3)-block(prev,3)
            lines.append(f"|{label}|{end}|{diff.loc[['Mx','X'],'f1'].mean():+.4f}|"
                         f"{diff.loc['W','f1']:+.4f}|{diff.matched.mean():+.4f}|"
                         f"{diff.unmatched.mean():+.4f}|{diff.loh_err.mean():+.6f}|")
            prev=name
    lines += ["","A 同时更换入口、FiLM 条件和 DC 下限。B 同时更换损失并引入纯噪声。"
              "C 去掉频域 FiLM，同时增加准白化观测输入。组间差值只能反映这些组合改动在种子 0 下的效果。","",
              "## 零训练诊断","",
              "采用每条记录加噪前的频谱与同一条 L4 估计，在桁架评分网格第 40–300 频点上取 "
              "参考功率小于 0.05 × L4 的弱响应区。掩码只供输出诊断，不参与去噪。"
              "三谱合并统计，每条输出只计一次，不随折数或 gate 重复。归一化幅值为正交 FFT 幅值除以 L4 平方根。","",
              "|方法|原始幅值中位数|归一化 P50|归一化 P99|P99/P50|近零占比|gate 3 平均 unmatched|gate 4 平均 unmatched|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,v in diagnostic["background"]["pooled"].items():
        ratio = "中位数近零" if v["p99_p50"] is None else f"{v['p99_p50']:.3f}"
        lines.append(f"|{name}|{v['raw_p50']:.5g}|{v['p50']:.5g}|{v['p99']:.5f}|{ratio}|"
                     f"{100*v['near_zero_fraction']:.2f}%|{block(name,3).unmatched.mean():.4f}|"
                     f"{block(name,4).unmatched.mean():.4f}|")
    z=block("zf0_only",3)
    lines += ["",f"硬谱减入口单独使用时，Mx/X F1 均值为 {z.loc[['Mx','X'],'f1'].mean():.4f}%，"
              f"W 为 {z.loc['W','f1']:.4f}%。其三谱平均 unmatched 相对 Wsingle 为 "
              f"{z.unmatched.mean()-block('Wsingle',3).unmatched.mean():+.4f}，相对旧 Base/outZ 为 "
              f"{z.unmatched.mean()-block(BASE[0],3).unmatched.mean():+.4f}。"
              "入口制造了大量近零频点，但单独使用时未复现旧 Base 的高未配对数。"
              "归一化幅值 ≤ 1e-6 计为近零，P50 落在该区间时不解释比值。分位数比是尖峰代理量，"
              "并非四阶矩峭度。未配对极点也不等同于已证实的伪模态。","",
              "### 旧探针末 100 步均值","",
              "|旧模型|L_wave|L_stft|L_ripple|裁剪前梯度范数|加权 ripple|占平均总损失|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,v in diagnostic["last_100"].items():
        lines.append(f"|{arm}|{v['L_wave']:.6f}|{v['L_stft']:.6f}|{v['L_ripple']:.6f}|"
                     f"{v['grad_norm']:.5f}|{v['weighted_ripple']:.6f}|{100*v['fraction_of_mean_loss']:.3f}%|")
    lines += ["","损失占比按加权项均值除以总损失均值计算，无法据此反推出该项的梯度占比。",
              "","## 冻结评测","",
              f"本次 Wsingle 和 SC-MC 的 gate 3 复现最大绝对偏差分别为 "
              f"{errors['wsingle_repro_max_abs_diff']:.3e} 和 {errors['scmc_repro_max_abs_diff']:.3e} pp。"
              "每谱每档 36 折，SC-A 按原表合并 SA0、SA1 共 72 条。旧 Base 取相同输入指纹的 3k 归档。"
              "matched 为通过频率与振型条件的 J 均值，unmatched 为未配对极点均值，LOH 为冻结 forecast 相对范数误差。"]
    for gate,label in [(3,"主指标"),(4,"独立诊断")]:
        lines += ["",f"### gate {gate} · {label}","",
                  "|方法|W F1 %|Mx F1 %|X F1 %|Mx/X F1 %|三谱 matched|三谱 unmatched|三谱 LOH|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in REFS+["zf0_only"]+BASE+NAMES:
            t=block(m,gate)
            lines.append(f"|{m}|{t.loc['W','f1']:.4f}|{t.loc['Mx','f1']:.4f}|{t.loc['X','f1']:.4f}|"
                         f"{t.loc[['Mx','X'],'f1'].mean():.4f}|{t.matched.mean():.4f}|"
                         f"{t.unmatched.mean():.4f}|{t.loh_err.mean():.6f}|")
        lines += ["","|谱|方法|F1 %|Δ Wsingle (pp)|matched|unmatched|LOH|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in table[table.gate==gate].to_dict("records"):
            lines.append(f"|{r['spectrum']}|{r['method']}|{r['f1']:.4f}|{r['f1_vs_Wsingle_pp']:+.4f}|"
                         f"{r['matched']:.4f}|{r['unmatched']:.4f}|{r['loh_err']:.6f}|")
    lines += ["","## 训练与复核","",
              "种子 0，批大小 32。三臂共享旧 Base 抽样指纹。B、C 同步随机替换 4 条纯噪声，保持 L4 不变。"
              "AdamW，预热 500 步至 0.0003，余弦降至 0.00001，EMA 0.999，裁剪 1.0。"
              "仅保留第 3,000 步 EMA，无实物早停。下列复检取两个端点最差值。","",
              "|模型|参数量|尺度误差|奇对称误差|串扰|无噪误差|EMA SHA-256|",
              "|---|---:|---:|---:|---:|---:|---|"]
    for a in ARMS:
        meta=read(D/(a+".json"))
        tests=meta["final"].values()
        scale=max(max(v["relative_scale"].values()) for v in tests)
        odd=max(v["relative_odd"] for v in tests)
        cross=max(max(v["neighbor_change"],v["off_row_gradient"]) for v in tests)
        zero=max(max(v["mixed_zero_max"],v["zero_noise_max"]) for v in tests)
        lines.append(f"|[{a}](results/ablation3k/{meta['file']})|{evidence['parameters'][a]}|{scale:.2e}|"
                     f"{odd:.1g}|{cross:.1g}|{zero:.1g}|`{meta['sha256']}`|")
    lines += ["", "[零训练诊断](results/ablation3k/zf0_diag.json) · [逐步训练日志](results/ablation3k/training.csv) · "
              "[逐折结果](results/ablation3k/folds.csv) · [全量对比表](results/ablation3k_summary.csv) · "
              "[封存清单](ABLATION3K_SEAL.json)","",
              f"[诊断作业](https://github.com/soft-ice-cream/DENOISE/actions/runs/{diagnostic['run']}) · "
              f"[三臂回放](https://github.com/soft-ice-cream/DENOISE/actions/runs/{replay['run']})"]
    return "\n".join(lines)+"\n"


def main(stage):
    if not __debug__ or stage not in ("training","check","release","verify"):
        raise ValueError(stage)
    evidence=training_evidence()
    print("Training verified",evidence,flush=True)
    if stage=="training":
        return
    replay=read(D/"replay.json")
    assert replay["weights"]==evidence["weights"]
    assert replay["diagnostic_sha256"]==sha(D/"zf0_diag.json")
    assert replay["folds_sha256"]==sha(D/"folds.csv")
    assert replay["counts"]==dict(forward=2592,b2_waveforms=7776,h1=864,plscf=864,lsfd=1728)
    if stage!="verify":
        assert replay["run"]==os.environ["GITHUB_RUN_ID"] and replay["source"]==os.environ["GITHUB_SHA"]
    table,errors=summarize(csv(D/"folds.csv"))
    assert all(abs(v-replay["errors"][k])<1e-10 for k,v in errors.items())
    tests=gates(table)
    text=render(table,tests,evidence,replay,errors)
    print(tests,flush=True)
    if stage=="check":
        return
    if stage=="release":
        table.to_csv(TABLE,index=False,lineterminator="\n")
        REPORT.write_text(text,encoding="utf-8",newline="\n")
    check=pd.read_csv(TABLE,float_precision="round_trip",keep_default_na=False)
    pd.testing.assert_frame_equal(check,table,check_exact=True)
    assert REPORT.read_text(encoding="utf-8")==text
    paths = [REPORT,TABLE,BASELINE,*HIST,
             *[HERE/name for name in (*TRAIN_FILES,"ABLATION3K_PLAN.md","diagnose_zf0.py",
                 "eval_ema.py","probe3k.py","eval_ablation.py","verify_ablation.py")],
             *[REPO/".github/workflows"/name for name in ("b2-zf0.yml","b2-ablation3k.yml")],
             *[H/"sc_sigma_decouple_probe"/name for name in ("runtime.py","run_probe.py","audit.py")],
             H/"sc_joint_ema/bench.py",H/"sc_joint_ema/single.py",H/"mc_quiet/qe_core.py",
             OUT/"probe3k/folds.csv",OUT/"probe3k/B2-Base.json",OUT/"probe3k/B2-Base-ema-s0-step3000.pt",
             OUT/"probe3k/B2-Base-B2-Full-losses.csv",
             *[D/name for name in ("diagnostic_folds.csv","zf0_diag.json","preflight.json","training.csv",
                                    "folds.csv","replay.json")],
             *[D/(a+".json") for a in ARMS],*[D/read(D/(a+".json"))["file"] for a in ARMS]]
    seal=dict(scope="T only",status="awaiting_user_review",source=replay["source"],run=replay["run"],
              gate=3,diagnostic_gate=4,thresholds=dict(max_unmatched=3.8,color_strictly_above=35.10,
              min_white=39.),results=tests,training=evidence,counts=replay["counts"],errors_pp=errors,
              sha256={p.relative_to(REPO).as_posix():sha(p) for p in paths})
    if stage=="release":
        save(SEAL,seal)
    assert read(SEAL)==seal
    print(stage,"verified",len(paths),"hashes")


if __name__=="__main__":
    main(sys.argv[1])
