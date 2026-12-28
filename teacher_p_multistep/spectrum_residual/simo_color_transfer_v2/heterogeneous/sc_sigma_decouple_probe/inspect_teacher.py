from pathlib import Path
import hashlib
import json
import os
import re
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SINGLE = ROOT.parent / "sc_joint_ema" / "single.py"
QE_CORE = ROOT.parent / "mc_quiet" / "qe_core.py"
SAMPLER = ROOT.parent.parent.parent.parent / "sampler.py"
TEACHER_MODEL = ROOT.parent.parent.parent.parent.parent / "teacher_p" / "model.py"
N = 2048
CH = N // 2 + 1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parseval_test():
    rng = np.random.default_rng(299031)
    sigma2 = 0.37
    quiet = rng.normal(0.0, np.sqrt(sigma2), size=(256, N))
    y = np.fft.rfft(quiet, axis=-1, norm="ortho")
    raw = np.mean(np.abs(y) ** 2, axis=0)
    # S_nn is E|N(f)|^2 under the orthonormal one-sided rfft convention.
    # The factor two belongs only to the real-series energy identity below.
    ratio = float(np.mean(raw) / sigma2)
    energy_lhs = np.sum(quiet * quiet, axis=-1)
    energy_rhs = np.abs(y[:, 0]) ** 2 + np.abs(y[:, -1]) ** 2 + 2.0 * np.sum(np.abs(y[:, 1:-1]) ** 2, axis=-1)
    energy_error = float(np.max(np.abs(energy_lhs - energy_rhs) / np.maximum(energy_lhs, 1e-15)))
    passed = bool(abs(ratio - 1.0) < 0.15 and energy_error < 1e-12)
    result = dict(
        passed=passed,
        seed=299031,
        n=N,
        windows=len(quiet),
        sigma2=sigma2,
        fft="rfft_norm_ortho",
        boundary_correction="double interior one-sided bins",
        mean_snn_over_sigma2=ratio,
        max_parseval_relative_error=energy_error,
        threshold=0.15,
    )
    (RESULTS / "unit_test_parseval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise SystemExit("Parseval unit test failed")
    return result


def main():
    single_text = SINGLE.read_text(encoding="utf-8") if SINGLE.exists() else ""
    qe_text = QE_CORE.read_text(encoding="utf-8") if QE_CORE.exists() else ""
    sampler_text = SAMPLER.read_text(encoding="utf-8") if SAMPLER.exists() else ""
    model_text = TEACHER_MODEL.read_text(encoding="utf-8") if TEACHER_MODEL.exists() else ""
    has_single_signature = bool(re.search(r"def\s+single\s*\(\s*net\s*,\s*heads\s*,\s*y\s*,\s*S\s*\)", single_text))
    has_single_channel_shapes = "y.shape[-1]==2048" in single_text and "S.shape==(*y.shape[:-1],1025)" in single_text
    native_predict = bool(re.search(r"def\s+predict\s*\([^\n]*sigma", sampler_text))
    native_predict_stages = "def predict_stages" in model_text
    has_sigma_argument = native_predict or native_predict_stages
    has_native_schedule = "STEPS = 4" in sampler_text and "schedule =" in sampler_text
    frozen_adapter_sigma = bool(re.search(r"def\s+odd_teacher\s*\([^\n]*\)", qe_text) and "0.03" in qe_text)
    frozen_adapter_sigma = frozen_adapter_sigma or ("from qe_core import odd_teacher" in single_text and "odd_teacher(net,v)" in single_text)
    fixed_sigma_literal = bool(re.search(r"torch\.full\(\(len\(y\),\)\s*,\s*\.03", qe_text)) or frozen_adapter_sigma
    scale_match = re.search(r"ACCELERATION_SCALE\s*=\s*([0-9.]+)", model_text)
    sigma_match = re.search(r"SIGMA_MIN,\s*SIGMA_MAX\s*=\s*np\.float32\(([^)]+)\),\s*np\.float32\(([^)]+)\)", model_text)
    acceleration_scale = float(scale_match.group(1)) if scale_match else None
    sigma_bounds = [float(sigma_match.group(1)), float(sigma_match.group(2))] if sigma_match else None
    normalization = {
        "acceleration_scale": acceleration_scale,
        "native_teacher_input": "y_physical / ACCELERATION_SCALE",
        "native_teacher_sigma": "sigma_physical / ACCELERATION_SCALE",
        "native_teacher_output": "x_normalized * ACCELERATION_SCALE",
        "native_sigma_bounds": sigma_bounds,
        "legacy_scmc_adapter": "single.py uses z=0.03*u/s and rescales by s/0.03",
        "noise_spectrum_shape": [CH],
        "waveform_length": N,
    }
    mode_a = bool(native_predict and native_predict_stages)
    mode_b = bool(has_native_schedule)
    input_root = Path(os.environ.get("SIGMA_INPUT_ROOT") or (ROOT / "input"))
    input_manifest = input_root / "input_manifest.json"
    manifest_data = None
    manifest_error = None
    if input_manifest.exists():
        try:
            manifest_data = json.loads(input_manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            manifest_error = str(exc)
    raw_waveform_candidates = list((ROOT.parent / "sc_joint_ema").glob("**/*wave*.npy")) + list((ROOT.parent / "sc_joint_ema").glob("**/*wave*.npz"))
    quiet_spectrum_candidates = list((ROOT.parent / "sc_joint_ema").glob("**/*quiet*.npy")) + list((ROOT.parent / "sc_joint_ema").glob("**/*snn*.npy"))
    records = (manifest_data or {}).get("records", (manifest_data or {}).get("entries", [])) if manifest_data else []
    def manifest_file_ok(key):
        values = []
        for record in records:
            rel = record.get(key)
            expected = record.get(key.replace("_path", "_sha256"))
            path = input_root / rel if rel else None
            values.append(bool(path and path.exists() and (expected is None or sha(path) == expected)))
        return bool(values) and all(values)
    manifest_inputs_ok = bool(records) and manifest_file_ok("y_path") and manifest_file_ok("snn_path") and manifest_file_ok("h1_path")
    teacher_ckpt = (manifest_data or {}).get("teacher_ckpt_path") if manifest_data else None
    teacher_ckpt_path = input_root / teacher_ckpt if teacher_ckpt else None
    teacher_ckpt_ok = bool(teacher_ckpt_path and teacher_ckpt_path.exists())
    data_available = bool(raw_waveform_candidates and quiet_spectrum_candidates) or (manifest_inputs_ok and teacher_ckpt_ok)
    internal_scale_division = bool(re.search(r"/\s*ACCELERATION_SCALE", model_text))
    runnable = bool((mode_a or mode_b) and data_available)
    reason = None if runnable else ("Raw single-channel waveforms and quiet-segment S_nn arrays are absent from the sealed sc_joint_ema checkout"
                                   if not data_available else "Teacher P interface does not expose the registered sigma schedule")
    result = dict(
        source_files={"single.py": str(SINGLE.relative_to(ROOT.parent.parent)), "qe_core.py": str(QE_CORE.relative_to(ROOT.parent.parent)),
                      "sampler.py": str(SAMPLER.relative_to(ROOT.parent.parent.parent.parent.parent)),
                      "model.py": str(TEACHER_MODEL.relative_to(ROOT.parent.parent.parent.parent.parent))},
        mode_A=dict(available=mode_a, arbitrary_sigma=native_predict, native_predict_stages=native_predict_stages),
        mode_B=dict(available=mode_b, fixed_sigma_literal=fixed_sigma_literal, native_schedule_exposed=has_native_schedule,
                    sampler_steps=4 if has_native_schedule else None),
        frozen_scmc_adapter=dict(fixed_sigma_003=frozen_adapter_sigma, sigma_argument=False),
        data_inventory=dict(raw_waveform_files=len(raw_waveform_candidates), quiet_snn_files=len(quiet_spectrum_candidates),
                            missing_waveforms=not bool(raw_waveform_candidates),
                            missing_quiet_segments=not bool(quiet_spectrum_candidates),
                            missing_h1=not manifest_file_ok("h1_path"), available=data_available,
                            input_manifest=str(input_manifest), manifest_error=manifest_error,
                            manifest_inputs_ok=manifest_inputs_ok, teacher_ckpt_ok=teacher_ckpt_ok,
                            data_channel=os.environ.get("SIGMA_DATA_CHANNEL", "none"),
                            reason="summary/calls/vectors archive has no recoverable y, quiet S_nn arrays or H1 waveforms"),
        single_channel=dict(signature=has_single_signature, shape_check=has_single_channel_shapes, cross_channel_input=False),
        normalization=normalization,
        internal_accel_scale_division=internal_scale_division,
        probe_runnable=runnable,
        blocked_reason=reason,
        training=0,
    )
    (RESULTS / "teacher_interface.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    parseval_test()
    print("::notice::probe_runnable=" + str(runnable).lower(), flush=True)
    print("::notice::parseval_passed=true", flush=True)


if __name__ == "__main__":
    main()
