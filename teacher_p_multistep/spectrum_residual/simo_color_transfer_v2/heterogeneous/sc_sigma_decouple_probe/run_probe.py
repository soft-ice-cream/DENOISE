from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
N = 2048
CH = N // 2 + 1
VARIANTS = ["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"]
SPECTRA = ["W", "Mx", "X"]
SIGMA_ANCHOR = 0.05
SIGMA_MIN = 0.003
SIGMA_MAX = 1.0


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relative_epsilon(sigma):
    return 1e-12 * max(float(sigma) ** 2, 1e-30)


def sigma_schedule(sigma_eff):
    return np.asarray([float(sigma_eff) * (0.25 ** (k / 3.0)) for k in range(4)], dtype=float)


def static_calibration(snn):
    snn = np.asarray(snn, dtype=float)
    if snn.shape != (CH,) or not np.isfinite(snn).all() or (snn < 0).any():
        raise ValueError("S_nn must be finite, nonnegative and have shape (1025,)")
    sigma_eff = float(np.sqrt(np.median(snn)))
    if not np.isfinite(sigma_eff) or sigma_eff <= 0:
        raise ValueError("S_nn must have positive median power")
    return sigma_eff, sigma_eff / SIGMA_ANCHOR


def dc_update(y, snn, x, sigma):
    y = np.asarray(y, dtype=float)
    snn = np.asarray(snn, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.shape != (N,) or x.shape != (N,) or snn.shape != (CH,):
        raise ValueError("strict single-channel shapes require y/x=(2048,), S_nn=(1025,)")
    Y = np.fft.rfft(y, n=N, norm="ortho")
    X = np.fft.rfft(x, n=N, norm="ortho")
    eps = relative_epsilon(sigma)
    Z = (sigma * sigma * Y + snn * X) / (sigma * sigma + snn + eps)
    return np.fft.irfft(Z, n=N, norm="ortho")


def odd_control(net, value, sigma_norm):
    """Full-band Teacher P C control with the required odd symmetrization."""
    import torch
    value = np.asarray(value, dtype=np.float32)
    if value.ndim == 1:
        value = value[None, :]
    if value.shape[-1] != N:
        raise ValueError("Teacher P control requires 2048 samples")
    device = net.templates.device
    output = []
    with torch.no_grad():
        for start in range(0, len(value), 16):
            batch = torch.from_numpy(np.ascontiguousarray(value[start:start + 16])).to(device)
            sigma = torch.full((len(batch),), float(sigma_norm), dtype=batch.dtype, device=device)
            output.append(0.5 * (net._control(batch, sigma) - net._control(-batch, sigma)).cpu().numpy())
    return np.concatenate(output, axis=0)


def decouple(y, snn, prior, init_mode="Y", wsingle=None):
    sigma_eff, c = static_calibration(snn)
    z = np.asarray(y if init_mode == "Y" else wsingle, dtype=float).copy()
    Y = np.fft.rfft(y, n=N, norm="ortho")
    last_x = z.copy()
    clip_count = 0
    for sigma in sigma_schedule(sigma_eff):
        raw_sigma = sigma / c
        sigma_norm = float(np.clip(raw_sigma, SIGMA_MIN, SIGMA_MAX))
        clip_count += int(raw_sigma != sigma_norm)
        last_x = c * np.asarray(prior(z / c, sigma_norm), dtype=float).reshape(N)
        X = np.fft.rfft(last_x, n=N, norm="ortho")
        z = np.fft.irfft((sigma * sigma * Y + snn * X) / (sigma * sigma + snn + relative_epsilon(sigma)), n=N, norm="ortho")
    return z, last_x, clip_count / 4.0


def runtime_inventory():
    parent = ROOT.parent
    files = {name: (parent / name).exists() for name in ("sc_joint_ema/single.py", "sc_joint_ema/bench.py", "mc_quiet/qe_core.py", "sc_joint_ema/book.py", "sc_joint_ema/panel.py")}
    return {"files": files, "missing": [name for name, ok in files.items() if not ok], "bench_backend_ready": all(files.values())}


def baseline_inventory():
    path = ROOT.parent / "sc_5db_mainline" / "results" / "method_ledger.csv"
    return {"path": str(path), "exists": path.exists(), "sha256": sha(path) if path.exists() else None}


def phase0_smoke():
    rng = np.random.default_rng(299032)
    y = rng.normal(size=N)
    x = rng.normal(size=N)
    snn = np.full(CH, 0.25)
    smoke = dc_update(y, snn, x, 0.5)
    sigma_eff, c = static_calibration(snn)
    schedule = sigma_schedule(sigma_eff)
    clip_ratio = float(np.mean([np.clip(s / c, SIGMA_MIN, SIGMA_MAX) != s / c for s in schedule]))
    result = dict(passed=bool(np.isfinite(smoke).all()), input_channels=1, output_channels=1,
                  fft="rfft_norm_ortho", relative_epsilon=True, sigma_anchor=SIGMA_ANCHOR,
                  schedule=schedule.tolist(), clip_ratio=clip_ratio)
    (RESULTS / "operator_smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit("operator smoke failed")
    return result


def write_blocked(status, reason, interface, runtime, baseline, smoke):
    manifest = {"source": "sc_joint_ema/bench.py", "available": False, "records": [],
                "required_parts": ["T0", "T1", "F0", "F1", "F2", "F3"] + [f"Q{i:02d}" for i in range(12)],
                "teacher_weights_dir": os.environ.get("TEACHER_WEIGHTS_DIR", ""),
                "runtime": runtime, "baseline": baseline, "reason": reason}
    (RESULTS / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    result = dict(status=status, variants=[{"variant": v, "status": status, "reason": reason} for v in VARIANTS],
                  primary_spectra=SPECTRA, appendix_spectra=["R"], gates=[3, 4], training=0,
                  teacher_updates=0, strict_single_channel=True,
                  data_channel=os.environ.get("SIGMA_DATA_CHANNEL", "none"), clip_ratio=smoke["clip_ratio"],
                  scmc_repro_max_abs_diff=None, wsingle_repro_max_abs_diff=None,
                  forward=0, h1=0, plscf=0, lsfd=0,
                  input_manifest_sha256=sha(RESULTS / "input_manifest.json"), reason=reason,
                  source="sc_joint_ema/bench.py + mc_quiet/qe_core.py")
    (RESULTS / "probe_status.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    interface = json.loads((RESULTS / "teacher_interface.json").read_text(encoding="utf-8"))
    smoke = phase0_smoke()
    runtime = runtime_inventory()
    baseline = baseline_inventory()
    (RESULTS / "input_manifest.json").write_text(json.dumps({"source": "sc_joint_ema/bench.py", "available": False,
        "required_parts": ["T0", "T1", "F0", "F1", "F2", "F3"] + [f"Q{i:02d}" for i in range(12)],
        "teacher_weights_dir": os.environ.get("TEACHER_WEIGHTS_DIR", ""), "runtime": runtime, "baseline": baseline}, indent=2) + "\n", encoding="utf-8")
    if os.environ.get("SIGMA_DATA_CHANNEL") != "self_hosted":
        result = write_blocked("blocked_missing_inputs", "No self-hosted data channel supplied the original panel.preparation/shots inputs", interface, runtime, baseline, smoke)
    elif not interface.get("probe_runnable"):
        result = write_blocked("blocked_teacher_interface", interface.get("blocked_reason", "Teacher P interface is not verified"), interface, runtime, baseline, smoke)
    elif not runtime["bench_backend_ready"]:
        result = write_blocked("blocked_runtime_dependencies", "sc_joint_ema bench backend requires book.py and panel.py in the checkout", interface, runtime, baseline, smoke)
    elif not baseline["exists"]:
        result = write_blocked("blocked_baseline_missing", "sc_5db_mainline/results/method_ledger.csv is absent", interface, runtime, baseline, smoke)
    else:
        raise SystemExit("The registered bench backend is present, but no approved Stage 1 execution adapter is available")
    print("::notice::operator_smoke=passed", flush=True)
    print("::notice::variants=" + result["status"], flush=True)


if __name__ == "__main__":
    main()
