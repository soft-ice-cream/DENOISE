from pathlib import Path
import hashlib
import json
import os
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REQUIRED_RESULTS = ["teacher_interface.json", "unit_test_parseval.json", "operator_smoke.json", "input_manifest.json", "probe_status.json", "method_ledger.csv", "delta_summary.csv", "decision.json"]
CODE_FILES = ["PLAN.md", "prepare_inputs.py", "inspect_teacher.py", "run_probe.py", "audit.py", "verify.py", "RESULTS_REPORT.md", "DECISION.md"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(stage):
    for name in REQUIRED_RESULTS:
        assert (RESULTS / name).exists(), name
    parseval = json.loads((RESULTS / "unit_test_parseval.json").read_text(encoding="utf-8"))
    assert parseval["passed"] is True
    probe = json.loads((RESULTS / "probe_status.json").read_text(encoding="utf-8"))
    assert probe["strict_single_channel"] is True and probe["training"] == 0
    assert "clip_ratio" in probe and 0.0 <= float(probe["clip_ratio"]) <= 1.0
    assert probe["status"] != "ready", "ready is not a releasable probe status"
    ledger = pd.read_csv(RESULTS / "method_ledger.csv")
    required_cols = {"panel", "spectrum", "gate", "method", "f1", "matched", "unmatched", "loh_err"}
    assert required_cols <= set(ledger.columns)
    counts = ledger.groupby("gate").size().to_dict()
    assert set(counts) >= {3, 4} and counts[3] == counts[4]
    delta = pd.read_csv(RESULTS / "delta_summary.csv")
    assert "gate" in delta.columns
    dcounts = delta.groupby("gate").size().to_dict()
    assert set(dcounts) == {3, 4} and dcounts[3] == dcounts[4]
    decision = json.loads((RESULTS / "decision.json").read_text(encoding="utf-8"))
    assert decision["gate_policy"]["primary"] == 3
    assert decision["primary_spectra"] == ["W", "Mx", "X"]
    assert "R" not in decision["primary_spectra"]
    assert "appendix_R" in decision
    assert decision["training"] == 0 and decision["strict_single_channel"] is True
    if probe["status"].startswith("blocked_"):
        variants = ledger[ledger.method.isin(["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"])]
        assert variants.f1.isna().all() and variants.unmatched.isna().all()
        assert decision["branch"] == "unresolved"
    elif probe["status"] == "completed_stage1_stop_b2":
        assert float(probe["scmc_repro_max_abs_diff"]) < 0.05
        assert float(probe["wsingle_repro_max_abs_diff"]) < 0.05
        assert float(probe["clip_ratio"]) == 0.0
        assert decision["branch"] == "train_native_colored_base"
    elif probe["status"] == "completed_full":
        assert float(probe["scmc_repro_max_abs_diff"]) < 0.05
        assert float(probe["wsingle_repro_max_abs_diff"]) < 0.05
        assert float(probe["clip_ratio"]) == 0.0
        assert (RESULTS / "probe_scores.csv").exists()
    else:
        raise AssertionError(f"unsupported probe status {probe['status']}")
    if stage == "preflight":
        print("::notice::verify=preflight-passed", flush=True)
        return
    if stage == "release":
        seal = ROOT / "SEAL.json"
        if seal.exists():
            seal.unlink()
        files = {p.name: sha(p) for p in sorted(RESULTS.iterdir()) if p.is_file()}
        code = {name: sha(ROOT / name) for name in CODE_FILES}
        seal.write_text(json.dumps(dict(commit=os.environ.get("GITHUB_SHA", "local"), run=os.environ.get("GITHUB_RUN_ID", "local"),
            training=0, strict_single_channel=True, teacher_updates=0, forward=0, h1=0, plscf=0, lsfd=0,
            files=files, code=code, checks=dict(rows=len(ledger), decision=decision["branch"],
            parseval=True, probe_status=probe["status"])), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        seal = ROOT / "SEAL.json"
        assert seal.exists()
        saved = json.loads(seal.read_text(encoding="utf-8"))
        assert saved["training"] == 0 and saved["strict_single_channel"] is True
        for name, digest in saved["files"].items():
            assert sha(RESULTS / name) == digest, name
        for name, digest in saved["code"].items():
            assert sha(ROOT / name) == digest, name
    print("::notice::verify=passed", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "verify")
