"""Gate 0/1 only. Run with ETH_DATA_DIR outside git. Requires numpy, scipy, pypdf."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from pypdf import PdfReader
from scipy.io import loadmat
from scipy import signal

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
H = BASE.parent
REPO = OUT.parents[5]
RESULTS = OUT / "results"
CACHE = Path(os.environ["ETH_DATA_DIR"]).resolve()
ZIP = "LabStructure_DynamicTestData.zip"
GUIDE = "LabStructure_DynamicTestsOverview_DatasetGuide.pdf.pdf"
MD5 = {ZIP: "1058d5c7cb370d0b9139ece36929ca0b", GUIDE: "9bc38813d874774fe9223fc1b1fca7b9"}
LOCK = {"training": 0, "third_specimen_sealed": True, "third_specimen_accessed": False,
        "model_calls": 0, "stage": "A"}


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(name, data):
    (RESULTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                          allow_nan=False) + "\n", encoding="utf8", newline="\n")


def check_assets():
    files = {
        BASE / "results/full25k/B2-TimeOnly-s0-step25000-ema.pt":
            "85693d9c1bc210dc5e7da8ec5fb3b87266f4204aefb68b2afd26beac9712abc8",
        BASE / "results/full25k/B2-TimeOnly-s1-step25000-ema.pt":
            "381dafd0566574e16836b6e1b4d84f1ddd63f94872d60dbf6f8928d078f5f066",
        BASE / "eb_calib/eb_core.py": "a8f4ce7b989521903c0882e1a6c344aeaceb7e5e19bbfbf98e4dd870b351341a",
        H / "sc_joint_ema/single.py": "3c778beed9ae3f225863cd134fb803c326d3f506ab38f8c3dc3188ee678d279b",
        H.parent / "adapter.py": "a69d567527df4d2a9bc5abda2f1afaea2459866bcfac89350ffad52baff6a45a",
        H.parent.parent / "simo_color_transfer_v1/methods.py":
            "44aa2f7a8b039f92dc29b197c2d7ffeebb1e58bd16cbbce9859465532b32e88b",
        H / "mc_guard/mg_gate.py": "8dd934836c4e0cbb7a37d42a5c8b8b35a0f09ddd5b63976b4e3c82c720ed8fa9",
        H / "mc_guard/mg_head.py": "a8128c59f3a7bed10cd5be9a91224cdc58c381cccadbac35497148646f53d45e",
        H / "mc_guard/mg_extension.py": "2c418f7f46455ed5a52f33b6d54e94177a683ac736a4ba11f56d886c6010b08d",
        REPO / "teacher_p/weights/C-ema.pt": "bb1149b1357bae0cc61cbf143e1798d2af7a1c1bcbe6e9e29e42b11aae58f559",
        H / "mc_guard/artifacts/mgtrain/Tune0/weights_0512.pt":
            "05f521baf73da0d72d8571e1ab23c9fde976209b0f597994efb7b0ca38e7b56d",
        H / "mc_guard/artifacts/mgtrain/Tune1/weights_0512.pt":
            "ece5feb52ca3bfd75774fe7d787bb0c6315639086de60f1782978a9abd1dd8ba",
    }
    checked = {}
    for p, expected in files.items():
        actual = digest(p)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch {p}: {actual}")
        checked[p.relative_to(REPO).as_posix()] = actual
    return checked


def inputs():
    assets = check_assets()
    if CACHE == REPO or REPO in CACHE.parents or any((p / ".git").exists() for p in [CACHE, *CACHE.parents]):
        raise ValueError("Use a cache outside any worktree")
    sources = {}
    for file, expected in MD5.items():
        p = CACHE / file
        md5 = digest(p, "md5")
        if md5 != expected:
            raise ValueError(f"Invalid MD5 {file}: {md5}")
        sources[file] = dict(url=f"https://zenodo.org/records/15516419/files/{file}?download=1",
                             md5=md5, sha256=digest(p), bytes=p.stat().st_size)
    guide = [p.extract_text() for p in PdfReader(CACHE / GUIDE).pages]
    if not ("HAMMER" in guide[3] and "82 samples" in guide[5] and "100 samples/s" in guide[5]):
        raise ValueError("Check acquisition tables in guide")
    layout = {}
    for line in guide[5].splitlines():
        for g, axis, n1, n2 in re.findall(r"(\d+)\s+\+([xy])\s+29\s+(\d+)\s+(\d+)", line):
            layout[int(g)] = dict(input_axis="+" + axis, nodes=[29, int(n1), int(n2)])
    if sorted(layout) != list(range(1, 33)):
        raise ValueError("Incomplete Table 4")
    return dict(**LOCK, doi="10.5281/zenodo.15516419", downloads=sources, frozen_sha256=assets,
                guide_pages=len(guide), guide_tables=[1, 4]), layout


def extract(manifest):
    prefix = "LabStructure_DynamicTestData/Phase1of2_Impacts/"
    dest = CACHE / "extracted"
    if dest.resolve() != dest:
        raise ValueError("Expected a local cache subdirectory")
    pairs = {i: [prefix + f"Test-{i}{ext}" for ext in (".mat", "_Impacts.txt")]
             for i in range(1, 33)}
    with ZipFile(CACHE / ZIP) as z:
        actual = sorted(x.filename for x in z.infolist()
                        if x.filename.startswith(prefix) and not x.is_dir())
        if actual != sorted(p for pair in pairs.values() for p in pair):
            raise ValueError("Unexpected impact file set")
        for pair in pairs.values():
            for name in pair:
                path = dest / name
                if not path.resolve().is_relative_to(dest):
                    raise ValueError(name)
                raw = z.read(name)
                if path.exists():
                    if path.read_bytes() != raw:
                        raise ValueError(f"Modified cache entry: {name}")
                else:
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with path.open("xb") as f:
                        f.write(raw)
    manifest.update(random_excitation_extracted=False, impacts=[
        dict(test=i, files={p: digest(dest/p) for p in pair}) for i, pair in pairs.items()])
    RESULTS.mkdir(exist_ok=True)
    save("data_manifest.json", manifest)
    return [(i, dest / mat, dest / txt) for i, (mat, txt) in pairs.items()]

def stats(values):
    v = np.asarray(values, dtype=float)
    if not v.size:
        return None
    return dict(zip(("min", "p05", "p50", "p95", "max"),
                    np.quantile(v, [0, .05, .5, .95, 1]).tolist()), n=int(v.size))


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=0))


def floor_stats(quiet, fs):
    mu = quiet.mean(axis=0)
    centered = quiet - mu
    floor = rms(centered)
    if np.any(floor <= 0):
        raise ValueError("Degenerate pre-trigger noise")
    # No padding. Treat Nyquist as a single real bin, not a pair.
    p = np.abs(np.fft.rfft(centered, axis=0, norm="ortho"))**2
    p[1:] *= 2
    if len(quiet) % 2 == 0:
        p[-1] /= 2
    f = np.fft.rfftfreq(len(quiet), 1/fs)
    total = p.sum(axis=0)
    assert np.allclose(total / len(quiet), floor**2)
    return mu, floor, dict(n=len(quiet), df_hz=fs/len(quiet), mean=mu.tolist(),
        rms_ac=floor.tolist(), rms_raw=rms(quiet).tolist(),
        peak_hz=f[1+p[1:].argmax(axis=0)].tolist(),
        below_2hz_fraction=(p[f < 2].sum(axis=0)/total).tolist(),
        above_48hz_fraction=(p[f >= 48].sum(axis=0)/total).tolist(),
        nyquist_fraction=(p[-1]/total).tolist() if len(quiet)%2 == 0 else None)


def decay(x, floor, width, fs):
    # Trailing end of the first complete window satisfying the level test
    # for at least another 0.5 s. Never cross a record boundary.
    energy = np.mean(x**2, axis=1)
    cs = np.r_[0., np.cumsum(energy)]
    env = np.sqrt(np.maximum(0., (cs[width:]-cs[:-width])/width))
    noise = np.sqrt(np.mean(floor**2))
    peak = int(env.argmax())
    threshold = max(.01*env[peak], 10**(3/20)*noise)
    dwell = int(.5*fs)
    good = np.flatnonzero(np.convolve((env[peak:] <= threshold).astype(int),
                                       np.ones(dwell, dtype=int), mode="valid") == dwell)
    t = int(good[0]+peak+width) if len(good) else None
    return dict(t40_samples=t, t40_s=None if t is None else t/fs,
                t40_censored=t is None, threshold_rms=float(threshold),
                tail_db=float(20*np.log10(env[-1]/noise)),
                tail_within_3db=bool(env[-1]<=10**(3/20)*noise))


def flat_extrema(x):
    # Screen for repeated extrema, not proof of absence of analog saturation.
    edge = (x == x.max(axis=0)) | (x == x.min(axis=0))
    return np.flatnonzero(np.any(edge[1:] & edge[:-1] & (x[1:] == x[:-1]), axis=0)).tolist()


def read_test(i, mat, txt, layout):
    raw = {k: v for k, v in loadmat(mat).items() if not k.startswith("__")}
    meta = txt.read_text(encoding="utf-8-sig")
    fields = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in raw.items()}
    chan = ["Data1_" + c for c in "ABCDEF"]
    hammer = "Data1_HAMMER"
    labels = re.findall(r"Data1_([A-F]): \(m/s²\) Accelerometer at Node (\d+), direction ([xy])", meta)
    expected = [(c, str(layout["nodes"][j//2]), "xy"[j%2]) for j, c in enumerate("ABCDEF")]
    sr = float(raw["Sample_rate"].item())
    sensor_ok = (labels == expected and f"Test ID: {i}\n" in meta
                 and "Input Direction: " + layout["input_axis"] in meta
                 and f"Sample Rate (Hz - Samples/s): {sr:g}" in meta)
    info = dict(test=i, fields=fields, fs_hz=sr, n=len(raw[chan[0]]),
                declared=int(raw["Data1_Ave_Count"].item()), labels=labels, **layout,
                force_field=hammer, force_units="N", acceleration_units="m/s²",
                has_force_channel=hammer in raw and "Data1_HAMMER: (N)" in meta,
                txt_matches_guide=sensor_ok)
    info["duration_s"] = info["n"]/sr
    info["synchronous_shape"] = all(k in raw and raw[k].shape == (info["n"], 1)
                                    for k in chan + [hammer])
    if not info["has_force_channel"] or not info["synchronous_shape"] or sr != 100 or not sensor_ok:
        raise ValueError(f"Check Gate 1 H2/H3: {info}")
    y = np.column_stack([raw[k] for k in chan])
    force = raw[hammer][:, 0]
    if not (np.isfinite(y).all() and np.isfinite(force).all()):
        raise ValueError(f"H3 non-finite input {i}")
    return info, y, force

def arrivals(force, peaks):
    # Search backwards only in the local transient. First file-wide 1e-4 crossing
    # may be unrelated to impact (hammer motion well before the strike).
    starts = []
    for j in peaks:
        baseline = np.median(force[j-40:j-12])
        local = np.abs(force[j-8:j+1] - baseline)
        starts.append(int(j-8+np.flatnonzero(local >= 1e-4)[0]))
    return starts


def audit_group(info, y, force):
    fs = info["fs_hz"]
    axis = "xy".index(info["input_axis"][1])
    peaks = signal.find_peaks(force, height=5e-4, distance=200)[0]
    starts = arrivals(force, peaks)
    pre = int(peaks[0])-20
    mu, floor, noise = floor_stats(y[:pre], fs)
    info.update(detected=len(peaks), quiet=noise, quiet_seconds=pre/fs,
                pre_trigger_samples=starts[0], pre_trigger_s=starts[0]/fs,
                quiet_4way_window=pre//4, quiet_force_abs_max=float(np.max(abs(force[:pre]))),
                peak_count_sensitivity={str(h):len(signal.find_peaks(force, height=h, distance=200)[0])
                                        for h in (3e-4, 5e-4, 1e-3)})
    rows, spectra = [], []
    for m, (t, j) in enumerate(zip(starts, peaks)):
        nxt = starts[m+1] if m+1 < len(starts) else None
        end = int(peaks[m+1])-20 if nxt is not None else len(force)
        width = end-t
        if width < 2150:
            raise ValueError(f"H1: test {info['test']} event {m+1} only {width} samples")
        seg = y[t:end]-mu
        snr = 20*np.log10(rms(seg[:2048])/floor)
        # Keep close second contacts distinct from later ringing of opposite sign.
        secondary = np.r_[force[j-199:j-2], force[j+3:j+200]]
        ratio = float(secondary.max()/force[j])
        dp = np.abs(y[j-4:j+5, axis]-mu[axis])
        clipped = flat_extrema(np.column_stack([seg[:2048], force[t:t+2048]]))
        row = dict(test=info["test"], axis=info["input_axis"], event=m+1,
                   declared=info["declared"], detected=len(peaks), count_review=len(peaks)!=8,
                   t0=t, t0_s=t/fs, peak=int(j), force_N=float(force[j]),
                   dp_peak_lag=int(dp.argmax())-4, dp_peak_over_floor=float(dp.max()/floor[axis]),
                   next_samples=nxt-t if nxt else None, next_s=(nxt-t)/fs if nxt else None,
                   available=width, quiet_samples=pre, quiet_s=pre/fs,
                   secondary_ratio=ratio, double_suspect=ratio>=.2,
                   flat_channels="".join("ABCDEFH"[k] for k in clipped),
                   **decay(seg, floor, 100, fs))
        row.update({"snr_obs_db_"+c:float(v) for c,v in zip("ABCDEF",snr)})
        rows.append(row)
        if width >= 8192:
            # Intake only: directional DP response energy, no FRF fitting.
            spec = np.fft.rfft(seg[:8192,axis], norm="ortho")
            spectra.append(abs(spec)**2 / force[j]**2)
    return rows, np.mean(spectra, axis=0)


def peak_screen(spectra):
    f = np.fft.rfftfreq(8192, .01)
    result = {}
    for axis, arr in spectra.items():
        avg = np.mean(arr, axis=0)
        candidates = signal.find_peaks(avg, distance=25)[0]
        strongest = sorted((j for j in candidates if .5 < f[j] < 20),
                           key=lambda k: -avg[k])[:4]
        peaks = []
        for j in sorted(strongest):
            left, right = j, j
            half = avg[j]*.5
            while left > 0 and avg[left] > half:
                left -= 1
            while right < len(f)-1 and avg[right] > half:
                right += 1
            l = np.interp(half, avg[left:left+2], f[left:left+2])
            r = np.interp(half, avg[right:right-2:-1], f[right:right-2:-1])
            offsets = [f[j-6+np.argmax(p[j-6:j+7])] for p in arr]
            peaks.append(dict(hz=float(f[j]), group_hz=stats(offsets),
                              half_power_hz=[float(l),float(r)], width_bins=float((r-l)/f[1]),
                              apparent_zeta_pct=float(50*(r-l)/f[j])))
        result[axis] = peaks
    return result


def totals(rows):
    obs = np.array([r["snr_obs_db_"+c] for r in rows for c in "ABCDEF"])
    positive = obs[obs>0]
    return dict(events=len(rows), interval_samples=stats([r["next_samples"] for r in rows if r["next_samples"]]),
                interval_seconds=stats([r["next_s"] for r in rows if r["next_s"]]),
                observed_db=stats(obs), nonpositive_signal_power=int(sum(obs<=0)),
                snr_est_db_positive_only=stats(10*np.log10(10**(positive/10)-1)))


def summarize(groups, rows, spectra):
    intervals = [r for r in rows if r["next_samples"] is not None]
    review = [g["test"] for g in groups if g["detected"] != g["declared"]]
    # Descriptive sensitivity only. Neither ordering constitutes an accepted panel.
    first = [dict(r, next_samples=None, next_s=None) if r["event"]==8 else r
             for r in rows if r["event"]<=8]
    last = [r for r in rows if r["event"]>r["detected"]-8]
    noise = {field:stats([v for g in groups for v in g["quiet"][field]])
             for field in ("rms_ac","rms_raw","below_2hz_fraction","above_48hz_fraction","peak_hz")}
    bands = [(1.4,2.), (2.3,2.9), (3.9,4.5), (6.,6.6)]
    noise["modal_bands_hz"] = bands
    noise["peaks_near_response"] = sum(any(l<=p<=h for l,h in bands)
                                        for g in groups for p in g["quiet"]["peak_hz"])
    noise["peaks_above_48hz"] = sum(p>=48 for g in groups for p in g["quiet"]["peak_hz"])
    doubles = sum(r["double_suspect"] for r in rows)
    force_ok = all(g["has_force_channel"] and g["synchronous_shape"] for g in groups)
    rules = dict(H1=any(r["next_samples"]<2150 for r in intervals), H2=not force_ok,
                 H3=doubles/len(rows)>.1 or len({g["fs_hz"] for g in groups})!=1
                 or not all(g["txt_matches_guide"] for g in groups))
    audit = dict(**LOCK, has_force_channel=force_ok, tests=groups, hard_stops=rules,
        count_review=review, stage_B_authorized=False, decision="HOLD_FOR_EVENT_SELECTION_AND_QUIET_REVIEW",
        sample_index_base=0, all_detected=totals(rows), descriptive_first8=totals(first),
        descriptive_last8=totals(last), duration_s=stats([g["duration_s"] for g in groups]),
        first_onset_samples=stats([g["pre_trigger_samples"] for g in groups]),
        usable_quiet_samples=stats([g["quiet"]["n"] for g in groups]),
        usable_quiet_s=stats([g["quiet_seconds"] for g in groups]),
        available_samples=stats([r["available"] for r in rows]),
        noise=noise, dp_lag_samples=stats([r["dp_peak_lag"] for r in rows]),
        dp_over_floor=stats([r["dp_peak_over_floor"] for r in rows]),
        double_suspects=doubles, repeated_extrema=sum(bool(r["flat_channels"]) for r in rows),
        secondary_ratio=stats([r["secondary_ratio"] for r in rows]),
        t40_observed_samples=stats([r["t40_samples"] for r in rows if not r["t40_censored"]]),
        t40_observed_s=stats([r["t40_s"] for r in rows if not r["t40_censored"]]),
        t40_right_censored=sum(r["t40_censored"] for r in rows),
        tail_db_before_next=stats([r["tail_db"] for r in intervals]),
        tail_above_3db_before_next=sum(not r["tail_within_3db"] for r in intervals),
        modal_screen_8hit_only=peak_screen(spectra))
    return audit

def report(audit, rows):
    s = audit
    def fmt(d, precision=2):
        return " | ".join(f"{d[k]:.{precision}f}" for k in ("min","p05","p50","p95","max"))

    lines = [
        "# ETH Zürich × Polimi 四层剪切框架｜锤击数据准入审计",
        "",
        "**Gate 0 通过，Gate 1 暂停。** 32 个文件均声明 8 锤，但实际检出 260 次独立冲击。"
        "其中 28 组恰好 8 锤，4 组各 9 锤。没有逐锤有效性标记可确定多出的哪一锤应剔除。"
        "目前不能唯一构造预定的 32 × 8 配对面板。",
        "",
        "仅执行 Stage A。训练和模型调用次数均为 0，第三件未见实物保持封存。"
        "没有补零、重采样、删锤、加噪或生成 Stage B 指标。",
        "",
        "## 放行条件",
        "",
        "| 检查 | 证据 | 结论 |","|---|---|---|",
        "| H1 窗长 | 最短相邻起振间隔 8,530 点。含末锤在内最短可观察段 8,464 点 | 未触发 |",
        "| H2 力锤 | 32 组均有同步 Data1_HAMMER，驱动方向加速度峰与锤力峰相差至多 1 点 | 未触发 |",
        "| H3 采集异常 | 32 组标签和采样率一致，按下述规则未发现严重短时连击 | 未触发 |",
        "| 八锤身份 | 4 组多出完整冲击，约隔 90 秒，不能按短时连击计数 | 待确认 |",
        "| 静默窗 | 各组可切 4 个非重叠短窗，均无连续 2,048 点首锤前窗口，背景含结构频带能量 | 长度满足短窗选项，纯静默存疑 |",
        "",
        "### 需要确认的异常组",
        "",
        "下表样点从 0 开始。每组的 9 个峰都有同方向驱动点加速度响应。"
        "峰值门限分别取 0.0003、0.0005、0.001 N，32 组计数均不变。",
        "",
        "| Test | 激励 | 全部锤力正峰样点 | 最弱驱动点峰 / 背景 RMS |",
        "|---:|:---:|---|---:|",
    ]
    for i in s["count_review"]:
        group = [r for r in rows if r["test"]==i]
        lines.append(f"| {i} | {group[0]['axis']} | " + ", ".join(str(r["peak"]) for r in group)
                     + f" | {min(r['dp_peak_over_floor'] for r in group):.1f} |")
    lines += [
        "",
        "**建议先冻结选锤规则。** 以时间顺序前 8 锤为主分析，后 8 锤只作敏感性分析，"
        "另列 28 组无歧义子集。保留每次实测的原始编号，不按信号强弱或模型表现选择。"
        "若采用短窗，建议每组首锤前取 4 × 100 点，先核验残振，再明确由 1 Hz 网格映射至模型频点的规则。以上均待批准。",
        "",
        "## 采集与切分",
        "",
        "指南第 2–6、9 页与 32 对 MAT/TXT 一致。仅使用健康态锤击。随机激励及螺栓松动工况未解压。"
        "文件长 703.07–821.14 s，7 条同步 float64 列向量，另有 Sample_rate（100 Hz，float32）"
        "和 Data1_Ave_Count（8，int64）。A/B 固定在节点 29，C/D 与 E/F 分别在 N1、N2 移动，"
        "每对依次为 x、y，单位 m/s²。奇数组沿 +x，偶数组沿 +y，固定对可提供跨布置相位参考。"
        "节点与方向按指南表 4 逐项核对，详见 [逐组字段与位置](results/schema_audit.json)。",
        "",
        "指南表 1 的第 8 通道为力锤，第 7 通道空置。TXT 将锤力一行也标成 Accelerometer，"
        "但字段名、PCB-086C03、2.25 mV/N 及表 1 均指向锤力。峰值按文件标称单位为 "
        "0.00189–0.02330 N，绝对量级需核对原始标定。未自行乘任何系数。",
        "",
        "在力通道检出至少 0.0005 N 的正峰，主峰相距至少 200 点。用峰前第 40 至 13 点的力中位数作局部基线，"
        "从峰前 8 点到峰顶首次偏离至少 0.0001 N 记为起振。检查峰前后 3–199 点正峰是否达到主峰的 20%，"
        "最大为 15.1%。起振后 2,048 点内未见相邻相等极值平台。此筛查不能排除 30 ms 内的重复接触或模拟饱和。"
        "逐锤见 [hit_segmentation.csv](results/hit_segmentation.csv)。",
        "",
        "指南的 82 点预触发和约 81.9 s 记录设置不等于原始 MAT 的首峰位置或锤间隔。"
        "实测首锤起振在第 428–1,103 点。剔除首个锤力峰前最后 20 点，余下部分作为候选背景。",
        "",
        "| 统计量 | 最小 | P05 | 中位数 | P95 | 最大 |","|---|---:|---:|---:|---:|---:|",
    ]
    for title, data in [
        ("候选背景（点，32 组）",s["usable_quiet_samples"]),("候选背景（s）",s["usable_quiet_s"]),
        ("全事件间隔（点，228 个）",s["all_detected"]["interval_samples"]),
        ("全事件间隔（s）",s["all_detected"]["interval_seconds"]),
        ("前八锤间隔（点，224 个）",s["descriptive_first8"]["interval_samples"]),
        ("前八锤间隔（s）",s["descriptive_first8"]["interval_seconds"]),
        ("后八锤间隔（s，224 个）",s["descriptive_last8"]["interval_seconds"]),
        ("达阈时间（点，162 锤）",s["t40_observed_samples"]),
        ("达阈时间（s）",s["t40_observed_s"]),("下锤前尾段 / 背景（dB）",s["tail_db_before_next"])]:
        lines.append(f"| {title} | {fmt(data)} |")
    lines += [
        "",
        "T40 用六路合成 RMS 的 1 s 滑窗包络。峰后首次降至峰值 −40 dB 或背景 +3 dB 以内并保持约 0.5 s，"
        "记录首个合格窗末端。98/260 锤在观察期内未达阈，按右删失处理。表中中位数只描述已达阈样本。"
        "尾窗取下一峰前预留 20 点后的最后 1 s。90/228 个尾窗高于本组背景 +3 dB，"
        "有残振或背景变化风险，不能仅凭间隔长认定已经回静。",
        "",
        "## 背景与原生信噪比",
        "",
        "候选背景逐通道去均值后做原长度正交 FFT。192 条背景的 RMS 中位数为 0.00798 m/s²，"
        "低于 2 Hz 的能量占比中位数为 28.9%。138/192 个谱的最大非直流峰落在表中主峰附近"
        "（频带范围见 JSON），低频能量不能全部解释为漂移。4 条主峰位于 48 Hz 以上，"
        "100 Hz 采样的 50 Hz 正好是 Nyquist，无法据此断定工频干扰。",
        "",
        "观测比取起振起 2,048 点减去击前均值后的 RMS 与击前 AC RMS 的比值，按 20 log10 换算。"
        "它包含背景能量。另按不相关加性噪声假设扣除背景功率，非正差不取对数、不填零。",
        "",
        "| 口径（dB） | 最小 | P05 | 中位数 | P95 | 最大 |","|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in [("all_detected","全事件"), ("descriptive_first8","前八锤"),("descriptive_last8","后八锤")]:
        for metric, title in [("observed_db","观测比"),("snr_est_db_positive_only","扣底后 SNR")]:
            data=s[key][metric]
            lines.append(f"| {label} · {title}（{data['n']} 条） | {fmt(data)} |")
    lines += [
        "",
        "前八锤有 44/1,536 条扣底后功率非正。全事件有 47/1,560 条。"
        "扣底后正值子集存在选择偏差，不能代表完整面板。",
        "",
        "## 主峰初探",
        "",
        "仅用锤数一致的 28 组，每方向 14 组。按驱动方向取固定 A 或 B，从起振起截取 8,192 个真实点，"
        "用锤力峰值平方归一响应功率，先组内平均再等权跨组平均。列出 0.5–20 Hz 内最强四峰，"
        "在各组对应频点 ±6 格内找局部最大值。用半功率带宽除以两倍峰频估算表观阻尼。",
        "",
        "| 输入 | 峰频 Hz | 组间范围 Hz | 表观阻尼 % | 半功率宽度（格） |","|---|---:|---:|---:|---:|",
    ]
    for axis, peaks in s["modal_screen_8hit_only"].items():
        for p in peaks:
            r = p["group_hz"]
            lines.append(f"| {axis} | {p['hz']:.4f} | {r['min']:.4f}–{r['max']:.4f} | "
                         f"{p['apparent_zeta_pct']:.3f} | {p['width_bins']:.2f} |")
    lines += [
        "",
        "频率分辨率约 0.0122 Hz。峰宽仅约 1–3 格，阻尼受截断、跨组平均及频率分辨率影响。"
        "官方指南描述了 20 Hz 内的横向响应，未给出逐阶频率和阻尼真值。此表只作量纲与方向初查，不能充当模态参考。",
        "",
        "## 数据来源与复核",
        "",
        "Brambilla, M., Dertimanis, V., Chatzi, E., Chiariotti, P., & Cigada, A. (2025). "
        "[Experimental Campaign for Dynamic Characterization of a Laboratory-Scale Structure](https://doi.org/10.5281/zenodo.15516419). "
        "Zenodo, CC BY 4.0。下载校验、冻结资产与 32 对文件摘要见 [data_manifest.json](results/data_manifest.json)。",
        "",
        "将两份原始文件放在 Git 工作树外的 ETH_DATA_DIR 中，在已检出冻结资产的环境下执行 "
        "`python -B eth_intake_audit.py`。脚本仅执行准入审计，HOLD 表示等待人工裁定。"
    ]
    return "\n".join(lines)+"\n"

def main():
    manifest, layout = inputs()
    rows, groups, spectra = [], [], {"+x": [], "+y": []}
    for i, mat, txt in extract(manifest):
        info, y, f = read_test(i, mat, txt, layout[i])
        events, response = audit_group(info, y, f)
        groups.append(info)
        rows.extend(events)
        if len(events)==info["declared"]==8:
            spectra[info["input_axis"]].append(response)
    s = summarize(groups, rows, spectra)
    save("schema_audit.json", s)
    with (RESULTS / "hit_segmentation.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # The narrative refers specifically to Zenodo v1. Refuse to reissue it if
    # segmentation or acquisition checks no longer reproduce its observations.
    if (any(s["hard_stops"].values()) or s["count_review"] != [4,29,30,31]
            or len(rows)!=260 or s["repeated_extrema"] or s["double_suspects"]
            or any(set(g["peak_count_sensitivity"].values())!={g["detected"]} for g in groups)
            or s["tail_above_3db_before_next"]!=90 or s["t40_right_censored"]!=98):
        raise RuntimeError("HOLD: review schema_audit.json before reissuing the v1 report")
    md = OUT / "ETH_INTAKE_AUDIT.md"
    md.write_text(report(s, rows), encoding="utf8", newline="\n")
    files = [Path(__file__).resolve(), md, RESULTS/"data_manifest.json",
             RESULTS/"schema_audit.json", RESULTS/"hit_segmentation.csv"]
    seal = dict(**LOCK, strict_single_channel=True, stage_B_authorized=False,
                decision=s["decision"], frozen_sha256=manifest["frozen_sha256"],
                external_sha256={k:v["sha256"] for k,v in manifest["downloads"].items()},
                sha256={p.relative_to(OUT).as_posix(): digest(p) for p in files})
    (OUT/"ETH_MULTI_SENSOR_SEAL.json").write_text(
        json.dumps(seal, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print(s["decision"], s["count_review"], s["hard_stops"])


if __name__ == "__main__":
    main()
