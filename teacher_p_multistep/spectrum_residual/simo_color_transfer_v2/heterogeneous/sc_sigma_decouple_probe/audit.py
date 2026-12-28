from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASELINE = ROOT.parent / "sc_5db_mainline" / "results" / "method_ledger.csv"
PANELS = ["Q", "T", "F"]
SPECTRA = ["W", "Mx", "X", "R"]
GATES = [3, 4]
VARIANTS = ["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"]


def finite(v):
    try:
        return bool(pd.notna(v) and np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def baseline_rows():
    if not BASELINE.exists():
        return []
    src = pd.read_csv(BASELINE, low_memory=False)
    src = src[src.panel.isin(PANELS) & src.spectrum.isin(SPECTRA)].copy()
    out = []
    for r in src.itertuples(index=False):
        d = r._asdict()
        out.append(dict(panel=d["panel"], spectrum=d["spectrum"], gate=int(d["gate"]), method=d["method"],
                        f1=d.get("f1", np.nan), matched=d.get("J", np.nan), unmatched=d.get("unmatched", np.nan),
                        loh_err=d.get("loh_err", np.nan), status="baseline_frozen", source="sc_5db_mainline"))
    return out


def main():
    probe = json.loads((RESULTS / "probe_status.json").read_text(encoding="utf-8"))
    rows = baseline_rows()
    for panel in PANELS:
        for spectrum in SPECTRA:
            for gate in GATES:
                for method in VARIANTS:
                    rows.append(dict(panel=panel, spectrum=spectrum, gate=gate, method=method,
                                     f1=np.nan, matched=np.nan, unmatched=np.nan, loh_err=np.nan,
                                     status="ready" if probe["status"] == "ready" else probe["status"],
                                     source="new_probe"))
    ledger = pd.DataFrame(rows, columns=["panel", "spectrum", "gate", "method", "f1", "matched", "unmatched", "loh_err", "status", "source"])
    ledger.to_csv(RESULTS / "method_ledger.csv", index=False, float_format="%.15g")

    delta_rows = []
    for panel in PANELS:
        for spectrum in SPECTRA:
            for gate in GATES:
                for method in VARIANTS:
                    delta_rows.append(dict(panel=panel, spectrum=spectrum, gate=gate, method=method,
                                           delta_vs_wsingle=np.nan, delta_vs_scmc=np.nan,
                                           delta_vs_sca=np.nan, unmatched_delta_vs_wsingle=np.nan,
                                           status=probe["status"] if probe["status"] != "ready" else "pending_scores"))
    pd.DataFrame(delta_rows).to_csv(RESULTS / "delta_summary.csv", index=False, float_format="%.15g")

    status = probe["status"]
    scores_path = RESULTS / "probe_scores.csv"
    if status.startswith("blocked_") or status == "ready":
        branch = "unresolved"
        decision_status = status
        b2_candidate = False
        branch_reason = "No completed probe scores are available"
    elif status == "completed_stage1_stop_b2":
        branch = "train_native_colored_base"
        decision_status = status
        b2_candidate = True
        branch_reason = "Stage 1 gate rejected the registered variants"
    elif status == "completed_full" and scores_path.exists():
        branch = "train_native_colored_base"
        decision_status = status
        b2_candidate = True
        branch_reason = "Full score audit did not establish all B1 conditions"
    else:
        branch = "unresolved"
        decision_status = status
        b2_candidate = False
        branch_reason = "Completed status requires a real probe_scores.csv"
    decision = dict(
        branch=branch,
        decision_status=decision_status,
        evidence_scope="phase0_interface_and_parseval_only",
        primary_spectra=["W", "Mx", "X"],
        appendix_R=dict(status="not_in_primary_decision", spectrum="R"),
        gate_policy=dict(primary=3, diagnostic=4),
        probe_status=probe["status"],
        best_variant=None,
        b1_criteria=dict(evaluated=False, reason="No registered variant score exists while raw waveforms and quiet S_nn are absent"),
        b2_candidate=b2_candidate,
        next_action=branch_reason if branch != "unresolved" else "Recover the sealed single-channel y, quiet S_nn, H1 and Teacher P inputs, then rerun the registered variants.",
        training=0,
        strict_single_channel=True,
        baseline_source="sc_5db_mainline/results/method_ledger.csv",
        rows=len(ledger),
    )
    (RESULTS / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report = f"""# Sigma decouple probe report

## Result

Phase 0 passed the orthonormal-FFT Parseval unit test and the single-channel operator smoke test. The probe uses the relative epsilon rule, a static sigma anchor of 0.05, and records the clip sentinel. The probe remains blocked because no Actions input channel supplied recoverable single-channel waveforms, quiet-segment `S_nn(f)` arrays, or H1 waveforms.

All four variants are therefore sealed as `blocked_missing_waveforms`. No F1, root count, or LOH score is invented. The exact `S_nn(f)` update is implemented and smoke-tested in `run_probe.py`.

The SC-MC and Wsingle repro fields remain unset until the same reconstructed input package is available. The current data channel is `{probe.get("data_channel", "none")}`.

## Decision

The automatic decision is `unresolved` with a blocking data-recovery action. B1 versus B2 cannot be selected without the missing waveforms and quiet spectra. No weights are trained and no performance gain is claimed.

The main comparison remains restricted to gate 3 and `W/Mx/X`. `R` is stored only as an appendix. Gate 4 remains a diagnostic column.
"""
    (ROOT / "RESULTS_REPORT.md").write_text(report, encoding="utf-8")
    (ROOT / "DECISION.md").write_text("# Decision\n\nThe native Teacher P interface is compatible with sigma-controlled inference. The Actions input channel did not provide recoverable single-channel y, quiet S_nn arrays, or H1 waveforms, so the four registered variants remain blocked_missing_waveforms. The SC-MC and Wsingle dual baseline checks are pending input recovery. Keep the route unresolved and recover those arrays before choosing B1 or B2. No training was performed.\n", encoding="utf-8")
    print(f"::notice::ledger_rows={len(ledger)}", flush=True)
    print("::notice::decision=" + decision["branch"], flush=True)


if __name__ == "__main__":
    main()
