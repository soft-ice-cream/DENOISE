from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASELINE = ROOT.parent / "sc_5db_mainline" / "results" / "method_ledger.csv"
PANELS = ["Q", "T", "F"]
SPECTRA = ["W", "Mx", "X", "R"]
GATES = [3, 4]
VARIANTS = ["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"]


def baseline_rows():
    if not BASELINE.exists():
        return []
    src = pd.read_csv(BASELINE, low_memory=False)
    src = src[src.panel.isin(PANELS) & src.spectrum.isin(SPECTRA) & src.gate.isin(GATES)].copy()
    out = []
    for row in src.to_dict("records"):
        out.append(dict(panel=row["panel"], spectrum=row["spectrum"], gate=int(row["gate"]), method=row["method"],
                        f1=row.get("f1", np.nan), matched=row.get("J", row.get("matched", np.nan)),
                        unmatched=row.get("unmatched", np.nan), loh_err=row.get("loh_err", row.get("forecast", np.nan)),
                        status="baseline_frozen", source="sc_5db_mainline"))
    return out


def merge_scores(rows, status):
    scores = RESULTS / "probe_scores.csv"
    if not scores.exists():
        for panel in PANELS:
            for spectrum in SPECTRA:
                for gate in GATES:
                    for method in VARIANTS:
                        rows.append(dict(panel=panel, spectrum=spectrum, gate=gate, method=method, f1=np.nan,
                                         matched=np.nan, unmatched=np.nan, loh_err=np.nan, status=status, source="new_probe"))
        return
    score = pd.read_csv(scores, low_memory=False)
    required = {"panel", "spectrum", "gate", "method", "f1", "matched", "unmatched", "loh_err"}
    missing = required - set(score.columns)
    if missing:
        raise SystemExit(f"probe_scores.csv missing columns: {sorted(missing)}")
    for row in score.to_dict("records"):
        rows.append(dict(panel=row["panel"], spectrum=row["spectrum"], gate=int(row["gate"]), method=row["method"],
                         f1=row["f1"], matched=row["matched"], unmatched=row["unmatched"], loh_err=row["loh_err"],
                         status=status, source="new_probe"))


def decision_branch(probe, ledger):
    status = probe["status"]
    if status.startswith("blocked_"):
        return "unresolved", False, "The probe is blocked before real panel scores were produced"
    if status == "completed_stage1_stop_b2":
        return "train_native_colored_base", True, "Stage 1 gate rejected the registered variants"
    if status != "completed_full":
        return "unresolved", False, f"Unsupported probe status {status}"
    primary = ledger[(ledger.gate == 3) & ledger.spectrum.isin(["W", "Mx", "X"]) & ledger.panel.isin(["Q", "T", "F"])]
    if primary.empty or primary[["f1", "matched", "unmatched", "loh_err"]].isna().any().any():
        return "unresolved", False, "completed_full requires finite gate=3 W/Mx/X scores"
    # B1 is evaluated only from registered primary spectra and gate 3.
    def f1(panel, spectrum, method):
        hit = primary[(primary.panel == panel) & (primary.spectrum == spectrum) & (primary.method == method)]
        return float(hit.iloc[0].f1) if len(hit) == 1 else np.nan
    checks = []
    for spectrum in ["Mx", "X"]:
        dc = max([f1("T", spectrum, m) for m in VARIANTS])
        ws = f1("T", spectrum, "Ws")
        sca = f1("T", spectrum, "SA0")
        checks.append((dc - ws >= 5.0 and dc - ws >= -2.5) or (dc >= sca))
    checks.append(all(f1("T", "W", m) >= f1("T", "W", "Ws") for m in VARIANTS))
    checks.append(all(f1("Q", spectrum, m) - f1("Q", spectrum, "Ws") >= -2.0 for spectrum in ["Mx", "X"] for m in VARIANTS))
    checks.append(all(f1("F", spectrum, m) - f1("F", spectrum, "Ws") >= -2.0 for spectrum in ["W", "Mx", "X"] for m in VARIANTS))
    return ("unroll_from_teacher_p", False, "All registered B1 primary-spectrum thresholds passed") if all(checks) else ("train_native_colored_base", True, "At least one registered B1 threshold failed")


def main():
    probe = json.loads((RESULTS / "probe_status.json").read_text(encoding="utf-8"))
    rows = baseline_rows()
    merge_scores(rows, probe["status"])
    ledger = pd.DataFrame(rows, columns=["panel", "spectrum", "gate", "method", "f1", "matched", "unmatched", "loh_err", "status", "source"])
    ledger.to_csv(RESULTS / "method_ledger.csv", index=False, float_format="%.15g")

    delta_rows = []
    for panel in PANELS:
        for spectrum in SPECTRA:
            for gate in GATES:
                subset = ledger[(ledger.panel == panel) & (ledger.spectrum == spectrum) & (ledger.gate == gate)]
                ws = subset[subset.method == "Ws"]
                sc = subset[subset.method == "C"]
                for method in VARIANTS:
                    current = subset[subset.method == method]
                    value = lambda col, frame: float(frame.iloc[0][col]) if len(frame) == 1 and pd.notna(frame.iloc[0][col]) else np.nan
                    f = value("f1", current)
                    w = value("f1", ws)
                    c = value("f1", sc)
                    u = value("unmatched", current)
                    uw = value("unmatched", ws)
                    delta_rows.append(dict(panel=panel, spectrum=spectrum, gate=gate, method=method,
                                           delta_vs_wsingle=f - w if np.isfinite(f) and np.isfinite(w) else np.nan,
                                           delta_vs_scmc=f - c if np.isfinite(f) and np.isfinite(c) else np.nan,
                                           unmatched_delta_vs_wsingle=u - uw if np.isfinite(u) and np.isfinite(uw) else np.nan,
                                           status=probe["status"]))
    pd.DataFrame(delta_rows).to_csv(RESULTS / "delta_summary.csv", index=False, float_format="%.15g")
    branch, b2, reason = decision_branch(probe, ledger)
    decision = dict(branch=branch, decision_status=probe["status"], evidence_scope="gate=3 primary spectra W/Mx/X",
                    primary_spectra=["W", "Mx", "X"], appendix_R={"status": "diagnostic_only", "spectrum": "R"},
                    gate_policy={"primary": 3, "diagnostic": 4}, probe_status=probe["status"], best_variant=None,
                    b1_criteria={"evaluated": probe["status"] == "completed_full", "reason": reason}, b2_candidate=b2,
                    next_action=reason, training=0, teacher_updates=0, strict_single_channel=True,
                    baseline_source=str(BASELINE), rows=len(ledger))
    (RESULTS / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report = "\n".join([
        "# Sigma decouple probe report", "", "## Result", "",
        f"Probe status is `{probe['status']}`. Data channel is `{probe.get('data_channel', 'none')}`.",
        f"The automatic branch is `{branch}`. {reason}.",
        "", "The primary decision scope is gate 3 with spectra W, Mx and X. R remains diagnostic only.",
        f"Training is {probe.get('training', 0)} and Teacher P updates are {probe.get('teacher_updates', 0)}.", "",
        "## Method ledger", "", f"The ledger contains {len(ledger)} rows. All rows are written from the frozen baseline or probe_scores.csv.", ""])
    (ROOT / "RESULTS_REPORT.md").write_text(report, encoding="utf-8")
    (ROOT / "DECISION.md").write_text(f"# Decision\n\nBranch: `{branch}`\n\nProbe status: `{probe['status']}`\n\n{reason}.\n", encoding="utf-8")
    print(f"::notice::ledger_rows={len(ledger)}", flush=True)
    print("::notice::decision=" + branch, flush=True)


if __name__ == "__main__":
    main()
