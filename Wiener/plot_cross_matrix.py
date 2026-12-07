"""Summarize paired Test metrics and draw the four-domain comparison."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from denoisers import GRID, METHODS
from generate_benchmark import CLASSES, FS, REPLICAS, SNRS, TIME, sha256, write_json
from run_traditional_baselines import write_rows
from structure_metrics import FREQ, STRUCTURE_METRICS, frf

LABELS = {
    "noisy": "Noisy", "wiener_welch": "Wiener (Welch)", "wavelet": "Wavelet",
    "tv": "1D-TV", "nlm": "1D-NLM", "wiener_oracle": "Wiener (oracle spectrum)",
}
DOMAIN_LABELS = ("S1 Harmonics", "S2 Steps", "S3 Transients", "S4 Hammer + modes")
HOME = {"S1": "wiener_welch", "S2": "tv", "S3": "wavelet"}


def make_groups(source, manifest):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != manifest["rows"]:
        raise ValueError("Unexpected number of Test rows.")
    groups = {}
    keys = {"class", "snr_db", "parent_id", "replica", "method"}
    for row in rows:
        group = groups.setdefault((row["class"], int(row["snr_db"])), {})
        identity = row["method"], row["parent_id"], int(row["replica"])
        if identity in group:
            raise ValueError(f"Duplicate observation/method: {identity}")
        group[identity] = {k: float(v) for k, v in row.items() if k not in keys and v != ""}
    count = manifest["test"]["parents_per_class"]
    if set(groups) != {(domain, db) for domain in CLASSES for db in SNRS}:
        raise ValueError("Missing Test class or SNR.")
    for (domain, _), group in groups.items():
        expected = {(method, f"test-{domain}-{parent:04d}", replica)
                    for method in METHODS for parent in range(count) for replica in range(REPLICAS)}
        if set(group) != expected:
            raise ValueError("Test replicas, methods or parents are unpaired.")
    return groups


def bootstrap(groups, count, resamples, seed):
    summaries, comparisons = [], []
    for (domain, db), group in groups.items():
        metrics = next(iter(group.values())).keys()
        domain_seed = np.random.SeedSequence([seed, CLASSES.index(domain), SNRS.index(db)])
        rng = np.random.default_rng(domain_seed)
        indices = rng.integers(0, count, size=(resamples, count))
        for metric in metrics:
            parent_values = np.asarray([
                [[group[method, f"test-{domain}-{parent:04d}", replica][metric] for replica in range(REPLICAS)]
                 for parent in range(count)] for method in METHODS
            ]).mean(axis=-1)
            point = parent_values.mean(axis=1)
            draws = np.stack([values[indices].mean(axis=1) for values in parent_values])
            common = {"class": domain, "snr_db": db, "metric": metric, "parents": count}
            for i, method in enumerate(METHODS):
                lo, hi = np.quantile(draws[i], (.025, .975))
                summaries.append({**common, "method": method, "mean": point[i], "ci_low": lo, "ci_high": hi})
            for i, j in combinations(range(len(METHODS)), 2):
                lo, hi = np.quantile(draws[i] - draws[j], (.025, .975))
                comparisons.append({**common, "method_a": METHODS[i], "method_b": METHODS[j],
                                    "a_minus_b": point[i] - point[j], "ci_low": lo, "ci_high": hi})
    return summaries, comparisons


def home_comparisons(comparisons):
    results = []
    for row in comparisons:
        category, metric = row["class"], row["metric"]
        if category not in HOME or row["snr_db"] != 10:
            continue
        home = HOME[category]
        first, second = row["method_a"], row["method_b"]
        if home not in (first, second) or first not in GRID or second not in GRID:
            continue
        direction = {"delta_snr_db": 1, **STRUCTURE_METRICS[category]}.get(metric)
        if direction is None:
            continue
        multiplier = direction * (1 if first == home else -1)
        low, high = sorted((multiplier * row["ci_low"], multiplier * row["ci_high"]))
        results.append({"class": category, "snr_db": 10, "metric": metric, "home": home,
                        "challenger": second if first == home else first,
                        "home_advantage": multiplier * row["a_minus_b"], "ci_low": low, "ci_high": high,
                        "ci_supports_home": low > 0, "ci_supports_away_gap_2db": low >= 2 if metric == "delta_snr_db" else "",
                        "ci_supports_away_gap_4db": low >= 4 if metric == "delta_snr_db" else ""})
    return results


def heatmap(summary, out):
    matrix = np.array([[summary[domain, 10, "delta_snr_db", method]["mean"]
                        for domain in CLASSES] for method in GRID])
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    picture = axis.imshow(matrix, cmap="cividis", aspect="auto")
    for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]
        gap = value - matrix[:, j].max()
        color = "white" if picture.norm(value) < .55 else "black"
        axis.text(j, i, f"{value:+.2f} dB\n({gap:+.2f} vs best)", ha="center", va="center", color=color)
    axis.set_xticks(range(len(CLASSES)), DOMAIN_LABELS)
    axis.set_yticks(range(len(GRID)), [LABELS[m] for m in GRID])
    axis.set_title("Paired Test performance at 10 dB")
    figure.colorbar(picture, ax=axis, label="SNR gain (dB)")
    figure.savefig(out / "figure_1_cross_matrix.png", dpi=200)
    plt.close(figure)


def diagnostic_panels(data_path, out):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    styles = {"clean": ("#181c24", "Clean"), "noisy": ("#a1a8b3", "Noisy"),
              "wiener_welch": ("#006f9e", LABELS["wiener_welch"]),
              "tv": ("#bd541a", LABELS["tv"]), "wavelet": ("#00795d", LABELS["wavelet"])}
    with np.load(data_path, allow_pickle=False) as data:
        jumps = json.loads(data["S2_10_meta"].item())["jump_samples"]
        cases = (
            ("S2_10", slice(jumps[0] - 20, jumps[0] + 21), ("clean", "noisy", "wiener_welch", "tv"), "A. Step transition, 10 dB"),
            ("S1_10", slice(512, 577), ("clean", "noisy", "wiener_welch", "tv"), "B. Harmonic detail, 10 dB"),
            ("S4_20", slice(0, 50), ("clean", "noisy", "wiener_welch"), "C. First 50 samples, 20 dB"),
        )
        for axis, (prefix, window, names, title) in zip(axes.flat, cases):
            for name in names:
                color, label = styles[name]
                axis.plot(TIME[window] * 1000, data[f"{prefix}_{name}"][window], color=color,
                          label=label, linewidth=1 if name == "noisy" else 1.5)
            axis.set(xlabel="Time (ms)", ylabel="Normalized response", title=title)
            axis.legend(fontsize=8)
        axis = axes.flat[3]
        meta = json.loads(data["S4_10_meta"].item())
        pair = np.array(meta["frequencies_hz"])[meta["close_pair_indices"]]
        weak = meta["frequencies_hz"][meta["weak_index"]]
        visible = (FREQ >= min(pair) - 3) & (FREQ <= max(pair) + 3)
        for name in ("clean", "noisy", "wavelet"):
            color, label = styles[name]
            h = frf(data[f"S4_10_{name}"], meta["onset_sample"])
            axis.plot(FREQ[visible], abs(h[visible]) / FS, color=color, label=label)
        for truth in pair:
            axis.axvline(truth, color="#596579", linestyle=":" if truth != weak else "--", alpha=.8)
        if weak not in pair:
            axis.text(.03, .04, f"Weak mode {weak:.2f} Hz lies outside this panel.", transform=axis.transAxes,
                      fontsize=8)
        axis.set(xlabel="Frequency (Hz)", ylabel="Synthetic FRF magnitude (s)", title="D. Close-pair zoom, 10 dB")
        axis.legend(fontsize=8)
    figure.savefig(out / "figure_2_local_details.png", dpi=200)
    plt.close(figure)


def s4_table(summary, out):
    columns = {
        "Close pair, strict (%)": ("close_pair_strict", 10, 100),
        "Weak mode, strict (%)": ("weak_mode_strict", 10, 100),
        "Close pair, frequency hit (%)": ("close_pair_hit", 10, 100),
        "Weak mode, frequency hit (%)": ("weak_mode_hit", 10, 100),
        "Off-peak FRF relative L2": ("off_peak_frf_relative_l2", 10, 1),
        "Front SNR change (dB)": ("front_snr_change_db", 20, 1),
    }
    lines = ["# S4 synthetic hammer benchmark", "",
             "| Method | " + " | ".join(columns) + " |", "| --- |" + " ---: |" * len(columns)]
    rows = []
    for method in METHODS:
        entries = []
        for label, (metric, db, scale) in columns.items():
            stat = summary["S4", db, metric, method]
            mean, low, high = (stat[key] * scale for key in ("mean", "ci_low", "ci_high"))
            entries.append(f"{mean:.3f} [{low:.3f}, {high:.3f}]")
            rows.append({"method": method, "metric": metric, "snr_db": db, "display_metric": label,
                         "mean": mean, "ci_low": low, "ci_high": high, "parents": stat["parents"]})
        lines.append(f"| {LABELS[method]} | " + " | ".join(entries) + " |")
    lines += ["", "Intervals are nominal percentile 95% CIs, resampled by parent.",
              "Strict scoring requires every true mode and zero extra estimates, so the two strict rates coincide.",
              "Frequency-hit columns show each target separately. Front SNR change is relative to the paired noisy input.",
              "S4 uses a synthetic unit-impulse reference. The modal reader also has a clean-input diagnostic in the evaluation manifest."]
    (out / "table_1_s4.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_rows(out / "table_1_s4.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True, help="Test stage directory")
    parser.add_argument("--out", type=Path, required=True, help="New report directory")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=21391)
    args = parser.parse_args()
    if args.resamples < 2 or args.seed < 0:
        parser.error("Use at least two resamples and a nonnegative seed.")
    manifest = json.loads((args.test / "evaluation.json").read_text(encoding="utf-8"))
    for filename in ("test_metrics.csv", "example_waveforms.npz"):
        if sha256(args.test / filename) != manifest["sha256"][filename]:
            raise ValueError(f"SHA-256 mismatch for {filename}")
    groups = make_groups(args.test / "test_metrics.csv", manifest)
    summary, comparisons = bootstrap(groups, manifest["test"]["parents_per_class"], args.resamples, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "summary.csv", summary)
    write_rows(args.out / "paired_comparisons.csv", comparisons)
    write_rows(args.out / "home_advantages.csv", home_comparisons(comparisons))
    lookup = {(r["class"], r["snr_db"], r["metric"], r["method"]): r for r in summary}
    heatmap(lookup, args.out)
    diagnostic_panels(args.test / "example_waveforms.npz", args.out)
    s4_table(lookup, args.out)
    write_json(args.out / "report.json", {"test_manifest_sha256": sha256(args.test / "evaluation.json"),
                                        "resamples": args.resamples, "seed": args.seed,
                                        "confidence": 0.95, "interval": "paired parent percentile, nominal"})


if __name__ == "__main__":
    main()
