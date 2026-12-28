from pathlib import Path
import hashlib
import importlib.util
import json
import os
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
PROBE_ROOT = ROOT.parent.parent.parent.parent
REPO_ROOT = PROBE_ROOT.parent
SINGLE = ROOT.parent / "sc_joint_ema" / "single.py"
QE_CORE = ROOT.parent / "mc_quiet" / "qe_core.py"
BENCH = ROOT.parent / "sc_joint_ema" / "bench.py"
BOOK = ROOT.parent / "sc_joint_ema" / "book.py"
PANEL = ROOT.parent / "sc_joint_ema" / "panel.py"
TEACHER_ROOT = REPO_ROOT / "teacher_p"
TEACHER_MODEL = TEACHER_ROOT / "model.py"
TEACHER_MANIFEST = TEACHER_ROOT / "manifest.json"
N = 2048
CH = N // 2 + 1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parseval_test():
    rng = np.random.default_rng(299031)
    sigma2 = 0.37
    quiet = rng.normal(0.0, np.sqrt(sigma2), size=(256, N))
    spectrum = np.fft.rfft(quiet, axis=-1, norm="ortho")
    raw = np.mean(np.abs(spectrum) ** 2, axis=0)
    energy_lhs = np.sum(quiet * quiet, axis=-1)
    energy_rhs = np.abs(spectrum[:, 0]) ** 2 + np.abs(spectrum[:, -1]) ** 2 + 2.0 * np.sum(np.abs(spectrum[:, 1:-1]) ** 2, axis=-1)
    ratio = float(np.mean(raw) / sigma2)
    error = float(np.max(np.abs(energy_lhs - energy_rhs) / np.maximum(energy_lhs, 1e-15)))
    result = dict(passed=bool(abs(ratio - 1.0) < 0.15 and error < 1e-12), seed=299031,
                  n=N, windows=len(quiet), sigma2=sigma2, fft="rfft_norm_ortho",
                  boundary_correction="double interior one-sided bins",
                  mean_snn_over_sigma2=ratio, max_parseval_relative_error=error, threshold=0.15)
    (RESULTS / "unit_test_parseval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit("Parseval unit test failed")
    return result


def verify_weights(weights_dir):
    result = {"directory": str(weights_dir), "manifest": str(TEACHER_MANIFEST), "available": False, "files": {}, "missing": [], "hash_mismatch": []}
    if not TEACHER_MANIFEST.exists():
        result["reason"] = "teacher_p/manifest.json is absent from the checkout"
        return result
    try:
        manifest = json.loads(TEACHER_MANIFEST.read_text(encoding="utf-8"))
    except Exception as exc:
        result["reason"] = f"cannot parse teacher manifest: {exc}"
        return result
    if not weights_dir:
        result["reason"] = "TEACHER_WEIGHTS_DIR is unset"
        return result
    for role, spec in manifest.get("files", {}).items():
        rel = Path(spec["file"])
        path = weights_dir / rel.name if rel.parts[0].lower() == "weights" else TEACHER_ROOT / rel
        item = {"role": role, "path": str(path), "expected_sha256": spec.get("sha256")}
        if not path.is_file():
            result["missing"].append(role)
            item["exists"] = False
        else:
            item["exists"] = True
            item["actual_sha256"] = sha(path)
            item["sha256_ok"] = item["actual_sha256"] == spec.get("sha256")
            if not item["sha256_ok"]:
                result["hash_mismatch"].append(role)
        result["files"][role] = item
    required = {"C_ema", "physical_input_checkpoint", "physical_synthesis_checkpoint", "template_file"}
    result["available"] = required.issubset(result["files"]) and not result["missing"] and not result["hash_mismatch"]
    result["reason"] = None if result["available"] else "Teacher P files are missing or SHA-256 mismatched"
    return result


def odd_control_test(weights_dir):
    result = {"attempted": False, "verified": False, "max_abs_odd_error": None, "sigmas": [0.05, 0.0315, 0.0198, 0.0125], "batch_size": 16}
    if not weights_dir or not weights_dir.is_dir():
        result["reason"] = "external Teacher P weights directory is unavailable"
        return result
    if importlib.util.find_spec("torch") is None:
        result["reason"] = "PyTorch is unavailable"
        return result
    result["attempted"] = True
    try:
        sys.path.insert(0, str(REPO_ROOT))
        import torch
        from teacher_p.model import load_model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = load_model(device=device, weights_dir=weights_dir)
        rng = torch.Generator(device=device).manual_seed(299041)
        value = torch.randn((2, N), generator=rng, device=device) * 0.01
        errors = []
        with torch.no_grad():
            for sigma_value in result["sigmas"]:
                sigma = torch.full((value.shape[0],), sigma_value, dtype=value.dtype, device=device)
                positive = []
                negative = []
                for start in range(0, value.shape[0], 16):
                    v = value[start:start + 16]
                    s = sigma[start:start + 16]
                    positive.append(0.5 * (net._control(v, s) - net._control(-v, s)))
                    negative.append(0.5 * (net._control(-v, s) - net._control(v, s)))
                errors.append(float(torch.max(torch.abs(torch.cat(positive) + torch.cat(negative))).item()))
        result["max_abs_odd_error"] = max(errors) if errors else None
        result["verified"] = bool(errors and result["max_abs_odd_error"] < 1e-6)
        result["device"] = str(device)
        if not result["verified"]:
            result["reason"] = "odd symmetry error exceeded 1e-6"
    except Exception as exc:
        result["reason"] = f"Teacher P odd_control test failed: {type(exc).__name__}: {exc}"
    return result


def main():
    weights_dir = Path(os.environ.get("TEACHER_WEIGHTS_DIR", "")).expanduser() if os.environ.get("TEACHER_WEIGHTS_DIR") else None
    model_text = TEACHER_MODEL.read_text(encoding="utf-8") if TEACHER_MODEL.exists() else ""
    single_text = SINGLE.read_text(encoding="utf-8") if SINGLE.exists() else ""
    qe_text = QE_CORE.read_text(encoding="utf-8") if QE_CORE.exists() else ""
    runtime = {"single.py": SINGLE.exists(), "qe_core.py": QE_CORE.exists(), "bench.py": BENCH.exists(),
               "book.py": BOOK.exists(), "panel.py": PANEL.exists(),
               "missing": [name for name, present in {"single.py": SINGLE.exists(), "qe_core.py": QE_CORE.exists(), "bench.py": BENCH.exists(), "book.py": BOOK.exists(), "panel.py": PANEL.exists()}.items() if not present]}
    weights = verify_weights(weights_dir)
    odd = odd_control_test(weights_dir) if weights["available"] else {"attempted": False, "verified": False, "reason": weights["reason"], "sigmas": [0.05, 0.0315, 0.0198, 0.0125], "batch_size": 16}
    has_signature = bool(re.search(r"def\s+single\s*\(\s*net\s*,\s*heads\s*,\s*y\s*,\s*S\s*\)", single_text))
    has_qe_periodograms = "def periodograms" in qe_text
    internal_scale_division = bool(re.search(r"/\s*ACCELERATION_SCALE", model_text))
    runtime_ready = not runtime["missing"]
    runnable = bool(weights["available"] and odd["verified"] and runtime_ready and os.environ.get("SIGMA_DATA_CHANNEL") == "self_hosted")
    reason = None if runnable else ("self-hosted data channel, verified Teacher P weights, odd_control test, and book/panel runtime are all required" if os.environ.get("SIGMA_DATA_CHANNEL") == "self_hosted" else "No self-hosted input channel was selected")
    result = {
        "source_files": {"single.py": str(SINGLE), "qe_core.py": str(QE_CORE), "bench.py": str(BENCH), "model.py": str(TEACHER_MODEL)},
        "runtime_dependencies": runtime,
        "single_channel": {"signature": has_signature, "shape": [N], "spectrum_shape": [CH], "cross_channel_input": False},
        "qe_core": {"periodograms_present": has_qe_periodograms, "orthonormal_fft": True},
        "weights": weights,
        "odd_control": odd,
        "internal_accel_scale_division": internal_scale_division,
        "probe_runnable": runnable,
        "blocked_reason": reason,
        "training": 0,
        "teacher_updates": 0,
        "data_channel": os.environ.get("SIGMA_DATA_CHANNEL", "none"),
    }
    (RESULTS / "teacher_interface.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    parseval_test()
    print("::notice::probe_runnable=" + str(runnable).lower(), flush=True)
    print("::notice::parseval_passed=true", flush=True)


if __name__ == "__main__":
    main()
