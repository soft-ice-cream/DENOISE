"""Fail closed on missing folds, changed inputs, inconsistent decisions or stale releases."""
import sys
import os
import numpy as np
import pandas as pd
from runtime import (BASELINE, MANIFEST, ROOT, REPO, RESULTS, PRIMARY, VARIANTS,
                     ROLES, TEST_SIGMAS, read, save, sha)
from audit import aggregate, baseline_errors, deltas, reference, KEY, METRICS

FILES = {"unit_test_parseval.json", "teacher_interface.json", "input_manifest.json",
         "decision.json", "probe_status.json", "method_ledger.csv", "probe_scores.csv",
         "delta_summary.csv", "appendix_R.csv", "fold_scores.csv"}
COUNTS = ["forward", "h1", "plscf", "lsfd", "training", "teacher_updates", "strict_single_channel"]


def csv(name):
    return pd.read_csv(RESULTS/(name+".csv"), float_precision="round_trip")


def same(a, b):
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-12, atol=1e-12)


def independent(ledger, status):
    if status.startswith("blocked_"):
        return "unresolved", None, []
    data = ledger[(ledger.gate == 3) & ledger.spectrum.isin(PRIMARY)].set_index(KEY).f1
    def mean(m, p="T", spectra=("Mx", "X")):
        return sum(data[p, w, 3, m] for w in spectra)/len(spectra)
    def gap(m, p, spectra):
        return mean(m, p, spectra)-mean("Wsingle", p, spectra)
    best = max(VARIANTS, key=mean)
    passed = [m for m in VARIANTS if mean(m)-mean("SC-MC") >= 5 and
              (mean(m)-mean("Wsingle") >= -2.5 or mean(m) > mean("SC-A")) and
              gap(m, "T", ["W"]) >= 0]
    assert bool(passed) == (status == "completed_full")
    ok = (best in passed and gap(best, "Q", ["W"]) >= 0 and
          gap(best, "Q", ["Mx", "X"]) >= -2 and gap(best, "F", PRIMARY) >= -2)
    return ("unroll_from_teacher_p" if ok else "train_native_colored_base"), best, passed


def verify_measured(s, fold, scores, info, interface):
    assert info["channel"] in {"self_hosted", "cpu_preflight"}
    assert interface["device"].startswith("cuda" if info["channel"] == "self_hosted" else "cpu")
    assert interface["internal_accel_scale_division"] is False
    assert interface["odd_symmetry_verified"] is True and interface["forward"] == 32
    assert [t["sigma"] for t in interface["tests"]] == TEST_SIGMAS
    assert all(t["finite"] and 0 <= t["max_odd_error"] < 1e-6 for t in interface["tests"])
    for role in ROLES:
        asset = info["weights"][role]
        assert asset["ok"] and asset["sha256"] == read(MANIFEST)["files"][role]["sha256"]
    assert sorted(x["uid"] for x in info["T0"]) == [0, 1, 2]
    assert np.isfinite(fold[METRICS]).all().all() and fold.f1.between(0, 100).all()
    assert (fold[["matched", "unmatched", "loh_err"]] >= 0).all().all()
    assert not fold.duplicated(KEY+["uid", "batch", "holdout"]).any()
    for col in ["raw", "force", "Y", "S", "H1", "output"]:
        assert fold[col].str.fullmatch("[0-9a-f]{64}").all()
    for t in info["T0"]:
        rows = fold[(fold.panel == "T") & (fold.uid == t["uid"])]
        assert rows.raw.eq(t["raw"]).all() and rows.force.eq(t["force"]).all()
    by_input = ["panel", "uid", "spectrum", "batch"]
    assert fold.groupby(by_input)[["raw", "force", "Y", "S", "waveforms", "case"]].nunique().eq(1).all().all()
    assert fold.groupby(by_input+["method", "holdout"])[["H1", "output"]].nunique().eq(1).all().all()
    complete = s["status"].startswith("completed_")
    panels = "TQF" if s["status"] == "completed_full" else "T"
    assert set(fold.panel) == set(panels)
    for pn in panels:
        part = fold[fold.panel == pn]
        methods = (["Wsingle", "SC-MC"] if pn == "T" else []) + (VARIANTS if complete else [])
        spectra = PRIMARY + ([] if pn == "T" else ["R"])
        uids = {"Q": range(645600, 645696), "T": range(6), "F": range(16)}[pn]
        holds = [2] if pn == "Q" else range(3)
        expected = pd.MultiIndex.from_product([methods, spectra, [3, 4], uids, list("OV"), holds])
        got = pd.MultiIndex.from_frame(part[["method", "spectrum", "gate", "uid", "batch", "holdout"]])
        assert len(expected) == len(got) and got.isin(expected).all(), pn
    assert len(fold) == s["lsfd"] == 2*s["h1"] == 2*s["plscf"]
    waves = fold.drop_duplicates(by_input+["method"])
    steps = int(waves[waves.method.isin(["DC_Y_outZ", "DC_W_outZ"])].waveforms.sum())*4
    assert s["sigma_steps"] == steps and s["clipped"] == 0
    assert s["forward"] == 32 + 2*(steps + waves[waves.method == "SC-MC"].waveforms.sum())
    errors = baseline_errors(scores)
    for k, v in errors.items():
        assert abs(s[k]-v) < 1e-10
    assert (max(errors.values()) < .05) == complete
    if complete:
        assert s["clip_ratio"] == 0 and steps > 0


def check():
    assert __debug__ and {f.name for f in RESULTS.iterdir()} == FILES
    info = read(RESULTS/"input_manifest.json")
    assert info["method_ledger"] == sha(BASELINE) and info["teacher_manifest"] == sha(MANIFEST)
    assert read(RESULTS/"unit_test_parseval.json")["passed"] is True
    s = read(RESULTS/"probe_status.json")
    status = s["status"]
    assert status in {"blocked_missing_inputs", "blocked_baseline_mismatch",
                      "completed_stage1_stop_b2", "completed_full"}
    assert s["training"] == s["teacher_updates"] == 0 and s["strict_single_channel"] is True
    assert all(type(s[k]) is int and s[k] >= 0 for k in COUNTS[:4])
    fold, scores, ledger = csv("fold_scores"), csv("probe_scores"), csv("method_ledger")
    assert not ledger.duplicated(KEY).any() and ledger.db.eq(5).all() and ledger.cal.eq("L4").all()
    same(aggregate(fold), scores)
    v = scores[scores.method.isin(VARIANTS)]
    same(ledger.loc[ledger.source == "probe", scores.columns], v)
    refcols = KEY+["n", "f1", "unmatched", "loh_err", "weak_pct"]
    same(ledger.loc[ledger.source == "sc_5db_mainline", refcols], reference()[refcols])
    assert len(ledger) == len(reference())+len(v)
    d = deltas(scores)
    same(csv("delta_summary"), d[d.spectrum != "R"])
    same(csv("appendix_R"), d[d.spectrum == "R"])
    if status == "blocked_missing_inputs":
        assert info["channel"] == "none" and fold.empty and not any(s[k] for k in COUNTS[:4])
    else:
        verify_measured(s, fold, scores, info, read(RESULTS/"teacher_interface.json"))
    dec = read(RESULTS/"decision.json")
    branch, best, passed = independent(ledger, status)
    assert dec["status"] == status and dec["gate"] == 3 and dec["spectra"] == PRIMARY
    assert dec["branch"] == branch and dec.get("best_T") == best and dec.get("stage_one_passed", []) == passed
    for name in ["RESULTS_REPORT.md", "DECISION.md"]:
        report = (ROOT/name).read_text(encoding="utf-8")
        assert branch in report and status in report
    print(status, branch, info["channel"], flush=True)
    return s, info


def seal(s, info):
    paths = [ROOT/n for n in ("PLAN.md", "runtime.py", "inspect_teacher.py", "run_probe.py",
                              "audit.py", "verify.py", "RESULTS_REPORT.md", "DECISION.md")]
    paths += [REPO/"teacher_p/model.py", MANIFEST, BASELINE, REPO/".github/workflows/audit-spectrum-simoc2-sigma.yml"]
    paths += [RESULTS/n for n in FILES]
    return dict(commit=info["commit"], run=info["run"], channel=info["channel"], status=s["status"],
                sha256={p.relative_to(REPO).as_posix(): sha(p) for p in paths},
                **{k: s[k] for k in COUNTS})


def main(stage):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert stage in ("check", "preflight", "release", "verify")
    s, info = check()
    if stage != "verify":
        assert info["commit"] == os.getenv("GITHUB_SHA") and info["run"] == os.getenv("GITHUB_RUN_ID")
    doc = seal(s, info)
    if stage == "release":
        assert info["channel"] == "self_hosted" and s["status"] != "blocked_missing_inputs"
        save(ROOT/"SEAL.json", doc)
    elif stage == "verify":
        assert read(ROOT/"SEAL.json") == doc
    print(stage, len(doc["sha256"]), "hashes checked")


if __name__ == "__main__":
    main(sys.argv[1])
