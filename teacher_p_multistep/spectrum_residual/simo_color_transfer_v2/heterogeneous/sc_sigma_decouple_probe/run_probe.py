from pathlib import Path
import hashlib
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N = 2048
CH = N // 2 + 1
VARIANTS = ["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"]
SIGMA_ANCHOR = 0.05
SIGMA_MIN = 0.003
SIGMA_MAX = 1.0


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
    if not np.isfinite(y).all() or not np.isfinite(x).all() or not np.isfinite(snn).all() or (snn < 0).any():
        raise ValueError("non-finite or negative single-channel input")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    Y = np.fft.rfft(y, n=N, norm="ortho")
    X = np.fft.rfft(x, n=N, norm="ortho")
    eps = relative_epsilon(sigma)
    Z = (sigma * sigma * Y + snn * X) / (sigma * sigma + snn + eps)
    return np.fft.irfft(Z, n=N, norm="ortho")


def decouple(y, snn, teacher_prior, init_mode="Y", wsingle=None):
    y = np.asarray(y, dtype=float)
    snn = np.asarray(snn, dtype=float)
    sigma_eff, c = static_calibration(snn)
    z = y.copy() if init_mode == "Y" else np.asarray(wsingle, dtype=float).copy()
    if z.shape != (N,):
        raise ValueError("initialization must be one 2048-sample channel")
    Y = np.fft.rfft(y, n=N, norm="ortho")
    last_x = None
    clip_count = 0
    total_count = 0
    for sigma in sigma_schedule(sigma_eff):
        sigma_norm = float(np.clip(sigma / c, SIGMA_MIN, SIGMA_MAX))
        clip_count += int(sigma_norm != sigma / c)
        total_count += 1
        x_norm = np.asarray(teacher_prior(z / c, sigma_norm), dtype=float)
        if x_norm.shape != (N,):
            raise ValueError("Teacher P must return one 2048-sample channel")
        last_x = c * x_norm
        X = np.fft.rfft(last_x, n=N, norm="ortho")
        eps = relative_epsilon(sigma)
        Z = (sigma * sigma * Y + snn * X) / (sigma * sigma + snn + eps)
        z = np.fft.irfft(Z, n=N, norm="ortho")
    return z, last_x, (clip_count / total_count if total_count else 0.0)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inventory():
    root = Path(os.environ.get("SIGMA_INPUT_ROOT") or (ROOT / "input"))
    manifest = root / "input_manifest.json"
    if not manifest.exists():
        return dict(available=False, root=str(root), manifest=None, entries=[],
                    reason="No Actions input channel or input_manifest.json is available")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        return dict(available=False, root=str(root), manifest=str(manifest), entries=[],
                    reason=f"Cannot parse input manifest: {exc}")
    entries = data.get("records", data.get("entries", []))
    checked = []
    for entry in entries:
        row = dict(entry)
        for key in ("y_path", "snn_path", "h1_path"):
            if row.get(key):
                p = root / row[key]
                row[f"{key}_exists"] = p.exists()
                if p.exists():
                    row[f"{key}_actual_sha256"] = sha(p)
                    expected = row.get(key.replace("_path", "_sha256"))
                    row[f"{key}_sha256_ok"] = expected is None or expected == row[f"{key}_actual_sha256"]
        checked.append(row)
    teacher_path = root / data["teacher_ckpt_path"] if data.get("teacher_ckpt_path") else None
    teacher_exists = bool(teacher_path and teacher_path.exists())
    teacher_sha_ok = teacher_exists and (not data.get("teacher_ckpt_sha256") or sha(teacher_path) == data["teacher_ckpt_sha256"])
    files_ok = bool(checked) and all(
        row.get("y_path_exists") and row.get("snn_path_exists") and row.get("h1_path_exists")
        and row.get("y_path_sha256_ok", False) and row.get("snn_path_sha256_ok", False)
        and row.get("h1_path_sha256_ok", False) for row in checked)
    available = files_ok and teacher_exists and teacher_sha_ok
    reason = None if available else "Manifest exists but required y, S_nn, H1 and Teacher P files are incomplete or hash-mismatched"
    return dict(available=available, root=str(root), manifest=str(manifest), entries=checked,
                teacher_ckpt_path=str(teacher_path) if teacher_path else None,
                teacher_ckpt_exists=teacher_exists, teacher_ckpt_sha256_ok=teacher_sha_ok, reason=reason)


def main():
    interface = json.loads((RESULTS / "teacher_interface.json").read_text(encoding="utf-8"))
    if not json.loads((RESULTS / "unit_test_parseval.json").read_text(encoding="utf-8"))["passed"]:
        raise SystemExit("Parseval must pass before probe execution")

    rng = np.random.default_rng(299032)
    y = rng.normal(size=N)
    x = rng.normal(size=N)
    snn = np.full(CH, 0.25)
    smoke = dc_update(y, snn, x, 0.5)
    sigma_eff, c = static_calibration(snn)
    schedule = sigma_schedule(sigma_eff)
    clip_ratio = float(np.mean([np.clip(s / c, SIGMA_MIN, SIGMA_MAX) != s / c for s in schedule]))
    operator_smoke = dict(passed=bool(np.isfinite(smoke).all() and smoke.shape == (N,)),
                          max_abs=float(np.max(np.abs(smoke))), input_channels=1,
                          output_channels=1, fft="rfft_norm_ortho",
                          relative_epsilon=True, sigma_anchor=SIGMA_ANCHOR,
                          schedule=schedule.tolist(), clip_ratio=clip_ratio)
    (RESULTS / "operator_smoke.json").write_text(json.dumps(operator_smoke, indent=2) + "\n", encoding="utf-8")
    if not operator_smoke["passed"]:
        raise SystemExit("operator smoke failed")

    inv = inventory()
    (RESULTS / "input_manifest.json").write_text(json.dumps(inv, indent=2) + "\n", encoding="utf-8")
    teacher_ready = os.environ.get("SIGMA_TEACHER_READY") == "1"
    runnable = bool(interface.get("probe_runnable") and inv["available"] and teacher_ready)
    if runnable:
        status = "ready"
        reason = None
    elif not inv["available"]:
        status = "blocked_missing_waveforms"
        reason = inv["reason"]
    elif not teacher_ready:
        status = "blocked_interface"
        reason = "Teacher P inference adapter and frozen pLSCF/LSFD execution hook are not enabled"
    else:
        status = "blocked_interface"
        reason = interface.get("blocked_reason")
    result = dict(status=status, variants=[dict(variant=v, status=status, reason=reason) for v in VARIANTS],
                  primary_spectra=["W", "Mx", "X"], appendix_spectra=["R"], gates=[3, 4],
                  training=0, strict_single_channel=True, data_channel=os.environ.get("SIGMA_DATA_CHANNEL", "none"),
                  clip_ratio=clip_ratio, scmc_repro_max_abs_diff=None, wsingle_repro_max_abs_diff=None,
                  input_manifest_sha256=sha(RESULTS / "input_manifest.json"),
                  note="Scores remain absent until the Actions input channel supplies y, S_nn and H1 files.")
    (RESULTS / "probe_status.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("::notice::operator_smoke=passed", flush=True)
    print("::notice::variants=" + result["status"], flush=True)


if __name__ == "__main__":
    main()
