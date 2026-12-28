from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REQUIRED_RESULTS = ["teacher_interface.json", "unit_test_parseval.json", "operator_smoke.json", "input_manifest.json", "probe_status.json", "method_ledger.csv", "delta_summary.csv", "decision.json"]
CODE_FILES = {"PLAN.md": ROOT / "PLAN.md", "inspect_teacher.py": ROOT / "inspect_teacher.py", "run_probe.py": ROOT / "run_probe.py", "audit.py": ROOT / "audit.py", "verify.py": ROOT / "verify.py", "RESULTS_REPORT.md": ROOT / "RESULTS_REPORT.md", "DECISION.md": ROOT / "DECISION.md", "teacher_p/model.py": ROOT.parents[4] / "teacher_p" / "model.py"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite(value):
    try:
        return bool(pd.notna(value) and np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def verify_core():
    for name in REQUIRED_RESULTS:
        assert (RESULTS / name).exists(), name
    parseval = json.loads((RESULTS / "unit_test_parseval.json").read_text(encoding="utf-8"))
    assert parseval["passed"] is True
    probe = json.loads((RESULTS / "probe_status.json").read_text(encoding="utf-8"))
    assert probe["strict_single_channel"] is True and probe["training"] == 0 and probe.get("teacher_updates", 0) == 0
    assert "clip_ratio" in probe and 0.0 <= float(probe["clip_ratio"]) <= 1.0
    assert probe["status"] != "ready"
    ledger = pd.read_csv(RESULTS / "method_ledger.csv", low_memory=False)
    required_cols = {"panel", "spectrum", "gate", "method", "f1", "matched", "unmatched", "loh_err"}
    assert required_cols <= set(ledger.columns)
    counts = ledger.groupby("gate").size().to_dict()
    assert set(counts) >= {3, 4} and counts[3] == counts[4]
    delta = pd.read_csv(RESULTS / "delta_summary.csv", low_memory=False)
    assert "gate" in delta.columns
    dcounts = delta.groupby("gate").size().to_dict()
    assert set(dcounts) == {3, 4} and dcounts[3] == dcounts[4]
    decision = json.loads((RESULTS / "decision.json").read_text(encoding="utf-8"))
    assert decision["gate_policy"]["primary"] == 3
    assert decision["primary_spectra"] == ["W", "Mx", "X"]
    assert "R" not in decision["primary_spectra"]
    assert "appendix_R" in decision
    assert decision["training"] == 0 and decision["teacher_updates"] == 0 and decision["strict_single_channel"] is True
    status = probe["status"]
    if status.startswith("blocked_"):
        variants = ledger[ledger.method.isin(["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"])]
        assert variants["f1"].isna().all() and variants["unmatched"].isna().all()
        assert decision["branch"] == "unresolved"
    elif status == "completed_stage1_stop_b2":
        assert float(probe["scmc_repro_max_abs_diff"]) < 0.05 and float(probe["wsingle_repro_max_abs_diff"]) < 0.05
        assert float(probe["clip_ratio"]) == 0.0 and decision["branch"] == "train_native_colored_base"
    elif status == "completed_full":
        assert float(probe["scmc_repro_max_abs_diff"]) < 0.05 and float(probe["wsingle_repro_max_abs_diff"]) < 0.05
        assert float(probe["clip_ratio"]) == 0.0
        scores = pd.read_csv(RESULTS / "probe_scores.csv", low_memory=False)
        required_scores = scores[(scores.gate.isin([3, 4])) & scores.method.isin(["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"])]
        assert not required_scores.empty
        assert required_scores[["f1", "matched", "unmatched", "loh_err"]].applymap(finite).all().all()
    else:
        raise AssertionError(f"unsupported probe status {status}")
    return probe, ledger, decision


def main(stage):
    if stage == "check":
        stage = "preflight"
    probe, ledger, decision = verify_core()
    if stage == "preflight":
        print("::notice::verify=preflight-passed", flush=True)
        return
    if stage == "release":
        seal = ROOT / "SEAL.json"
        if seal.exists():
            seal.unlink()
        files = {p.name: sha(p) for p in sorted(RESULTS.iterdir()) if p.is_file()}
        code = {name: sha(path) for name, path in CODE_FILES.items()}
        seal.write_text(json.dumps(dict(commit=os.environ.get("GITHUB_SHA", "local"), run=os.environ.get("GITHUB_RUN_ID", "local"),
            training=int(probe.get("training", 0)), strict_single_channel=True, teacher_updates=int(probe.get("teacher_updates", 0)),
            forward=int(probe.get("forward", 0)), h1=int(probe.get("h1", 0)), plscf=int(probe.get("plscf", 0)),
            lsfd=int(probe.get("lsfd", 0)), files=files, code=code,
            checks=dict(rows=len(ledger), decision=decision["branch"], parseval=True, probe_status=probe["status"])),
            indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif stage == "verify":
        seal = ROOT / "SEAL.json"
        assert seal.exists()
        saved = json.loads(seal.read_text(encoding="utf-8"))
        assert saved["training"] == 0 and saved["teacher_updates"] == 0 and saved["strict_single_channel"] is True
        for name, digest in saved["files"].items():
            assert sha(RESULTS / name) == digest, name
        for name, digest in saved["code"].items():
            assert sha(ROOT / name) == digest, name
    else:
        raise SystemExit(f"unsupported verification stage {stage}")
    print("::notice::verify=passed", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "verify")
