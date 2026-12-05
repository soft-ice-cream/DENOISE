from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(r"C:\DENOISE")
CASE_DIR = PROJECT / "RESULTS" / "9_13" / "cantilever_beam"
META_PATH = PROJECT / "data" / "9_13" / "cantilever_beam" / "metadata.json"
OUT_DIR = CASE_DIR / "MA_evaluation"

FILES = {
    "clean": "frf_clean.csv",
    "noisy": "frf_noisy.csv",
    "n70": "frf_imd_n70.csv",
    "sure": "frf_imd_sure.csv",
    "vmd": "frf_imd_vmd.csv",
    "ssa": "frf_imd_ssa.csv",
    "wavelet": "frf_imd_wavelet.csv",
    "smd": "frf_imd_smd.csv",
    "standard_wiener": "frf_imd_standard_wiener.csv",
    "hankel_sobi": "frf_imd_hankel_sobi.csv",
}

PROMINENCE_LEVELS = [0.02, 0.03, 0.05, 0.08, 0.12]
FMIN = 5.0
FMAX = 700.0
WINDOW_HZ = 5.0
MIN_DISTANCE_HZ = 2.0
FREQ_TOL_PCT = 1.0
DAMPING_TOL_ABS = 0.01
MIN_PERSISTENCE = 0.6


def load_ma():
    path = PROJECT / "MA" / "MA.py"
    spec = importlib.util.spec_from_file_location("project_ma", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def match_modes(stable, true_freqs, true_zetas):
    remaining = set(range(len(stable)))
    rows = []
    for order, (true_f, true_zeta) in enumerate(zip(true_freqs, true_zetas), start=1):
        tolerance = max(2.0, 0.02 * true_f)
        candidates = [
            index for index in remaining
            if abs(float(stable[index]["fn_hz"]) - true_f) <= tolerance
        ]
        if candidates:
            index = min(candidates, key=lambda j: abs(float(stable[j]["fn_hz"]) - true_f))
            remaining.remove(index)
            mode = stable[index]
            estimated_f = float(mode["fn_hz"])
            estimated_zeta = float(mode["zeta"])
            rows.append({
                "mode_order": order,
                "true_frequency_hz": true_f,
                "estimated_frequency_hz": estimated_f,
                "frequency_error_hz": estimated_f - true_f,
                "frequency_abs_error_percent": 100.0 * abs(estimated_f - true_f) / true_f,
                "true_damping_percent": 100.0 * true_zeta,
                "estimated_damping_percent": 100.0 * estimated_zeta,
                "damping_abs_error_percentage_points": 100.0 * abs(estimated_zeta - true_zeta),
                "persistence": float(mode["persistence"]),
                "matched": True,
            })
        else:
            rows.append({
                "mode_order": order,
                "true_frequency_hz": true_f,
                "estimated_frequency_hz": np.nan,
                "frequency_error_hz": np.nan,
                "frequency_abs_error_percent": np.nan,
                "true_damping_percent": 100.0 * true_zeta,
                "estimated_damping_percent": np.nan,
                "damping_abs_error_percentage_points": np.nan,
                "persistence": np.nan,
                "matched": False,
            })
    return rows, sorted(remaining)


def main():
    ma = load_ma()
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    true_freqs = np.asarray(metadata["frequencies_hz"], float)
    true_zetas = np.asarray(metadata["damping_ratios"], float)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    match_rows = []
    stable_by_method = {}

    for method, filename in FILES.items():
        source = CASE_DIR / filename
        if not source.exists():
            continue
        f, channels = ma.read_frf_csv(source)
        result = ma.analyze(
            f=f,
            channels=channels,
            fmin=FMIN,
            fmax=FMAX,
            prominence_levels=PROMINENCE_LEVELS,
            window_hz=WINDOW_HZ,
            min_distance_hz=MIN_DISTANCE_HZ,
            freq_tol_pct=FREQ_TOL_PCT,
            damping_tol_abs=DAMPING_TOL_ABS,
            min_persistence=MIN_PERSISTENCE,
        )
        method_dir = OUT_DIR / method
        ma.save_results(result, method_dir)
        ma.plot_frf(result, method_dir)
        ma.plot_stability(result, method_dir)

        stable = result["stable_modes"]
        stable_by_method[method] = stable
        matches, false_indices = match_modes(stable, true_freqs, true_zetas)
        for row in matches:
            match_rows.append({"method": method, **row})
        matched = sum(row["matched"] for row in matches)
        false_count = len(false_indices)
        freq_errors = [row["frequency_abs_error_percent"] for row in matches if row["matched"]]
        damping_errors = [row["damping_abs_error_percentage_points"] for row in matches if row["matched"]]
        implausible_damping = sum(
            (float(mode["damping_percent"]) < 0.05) or (float(mode["damping_percent"]) > 10.0)
            for mode in stable
        )
        summary_rows.append({
            "method": method,
            "valid_frf_samples_used": len(result["frequency"]),
            "stable_mode_count": len(stable),
            "matched_true_modes": matched,
            "true_mode_count": len(true_freqs),
            "false_stable_modes": false_count,
            "precision": matched / max(matched + false_count, 1),
            "recall": matched / len(true_freqs),
            "frequency_mae_percent": float(np.mean(freq_errors)) if freq_errors else np.nan,
            "damping_mae_percentage_points": float(np.mean(damping_errors)) if damping_errors else np.nan,
            "implausible_damping_count": implausible_damping,
            "unstable_cluster_count": len(result["unstable_modes"]),
        })

    summary = pd.DataFrame(summary_rows)
    matches = pd.DataFrame(match_rows)
    summary.to_csv(OUT_DIR / "modal_analysis_comparison.csv", index=False)
    matches.to_csv(OUT_DIR / "modal_matches_by_method.csv", index=False)

    methods = summary["method"].tolist()
    x = np.arange(len(methods))
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [1.0, 1.25]})
    axes[0].bar(x - 0.18, summary["matched_true_modes"], 0.36, label="Matched true modes", color="#2b8cbe")
    axes[0].bar(x + 0.18, summary["false_stable_modes"], 0.36, label="False stable modes", color="#de2d26")
    axes[0].axhline(len(true_freqs), color="black", ls="--", lw=1.0, label="True mode count")
    axes[0].set(ylabel="Count", title="MA.py modal identification quality")
    axes[0].set_xticks(x, methods, rotation=25, ha="right")
    axes[0].grid(axis="y", ls="--", alpha=0.3)
    axes[0].legend(ncol=3)

    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))
    for idx, method in enumerate(methods):
        subset = matches[(matches["method"] == method) & matches["matched"]]
        axes[1].scatter(subset["true_frequency_hz"], subset["estimated_frequency_hz"],
                        s=45, color=colors[idx], label=method, alpha=0.85)
    lo, hi = min(true_freqs) - 10, max(true_freqs) + 15
    axes[1].plot([lo, hi], [lo, hi], color="black", ls="--", lw=1.0)
    axes[1].set(xlim=(lo, hi), ylim=(lo, hi), xlabel="True natural frequency / Hz",
                ylabel="Estimated natural frequency / Hz", title="Matched modal frequencies")
    axes[1].grid(ls="--", alpha=0.3)
    axes[1].legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "modal_analysis_comparison.png", dpi=200)
    plt.close(fig)

    config = {
        "ma_script": str(PROJECT / "MA" / "MA.py"),
        "case": metadata["name"],
        "true_frequencies_hz": true_freqs.tolist(),
        "true_damping_ratios": true_zetas.tolist(),
        "parameters": {
            "fmin_hz": FMIN, "fmax_hz": FMAX,
            "prominence_levels": PROMINENCE_LEVELS,
            "window_hz": WINDOW_HZ,
            "min_distance_hz": MIN_DISTANCE_HZ,
            "freq_tol_pct": FREQ_TOL_PCT,
            "damping_tol_abs": DAMPING_TOL_ABS,
            "min_persistence": MIN_PERSISTENCE,
            "truth_match_tolerance": "max(2 Hz, 2% of true frequency)",
        },
        "important_limitation": (
            "MA.py persistence is repeatability across peak-prominence thresholds, "
            "not a model-order stabilization diagram."
        ),
    }
    (OUT_DIR / "evaluation_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(summary.to_string(index=False))
    print("\nMatched modes:")
    print(matches.to_string(index=False))


if __name__ == "__main__":
    main()
