"""Tune only on Dev, then evaluate the frozen denoisers on paired Test observations."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numba
import numpy as np
import pywt
import scipy
from threadpoolctl import threadpool_limits

from denoisers import GRID, METHODS, candidates, wiener_candidates
from generate_benchmark import CLASSES, N, REPLICAS, SIGMAS, SNRS, load_split, sha256, write_json
from structure_metrics import MODAL_CONFIG, evaluate_structure, global_metrics, identify_modes, modal_metrics

SOURCE_FILES = ("generate_benchmark.py", "denoisers.py", "structure_metrics.py", "run_traditional_baselines.py")


def implementation():
    return {name: sha256(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pywavelets": pywt.__version__, "numba": numba.__version__}


def waveform_hashes(clean):
    return {hashlib.sha256(row.astype("<f8", copy=False).tobytes()).hexdigest()
            for row in clean.reshape(-1, N)}


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tune(data, out):
    s, x, _, info = load_split(data, "dev")
    chosen, audit = {}, []
    for ci, category in enumerate(CLASSES):
        for si, (snr_db, sigma) in enumerate(zip(SNRS, SIGMAS)):
            truth = np.repeat(s[ci], REPLICAS, axis=0)
            observed = x[ci, si].reshape(-1, N)
            key = f"{category}/{snr_db}"
            chosen[key] = {}
            for method, options in GRID.items():
                predictions = candidates(method, observed, sigma, options)
                scores = np.asarray([global_metrics(truth, observed, y)["delta_snr_db"].mean() for y in predictions])
                if len(scores) != len(options) or not np.isfinite(scores).all():
                    raise ValueError(f"{key} / {method}: invalid candidate scores")
                index = int(np.argmax(scores))
                chosen[key][method] = options[index]
                for i, (params, score) in enumerate(zip(options, scores)):
                    audit.append({"class": category, "snr_db": snr_db, "method": method, "grid_index": i,
                                  "params": json.dumps(params, sort_keys=True), "dev_delta_snr_db": score,
                                  "selected": i == index})
            print(f"Dev tuning complete for {key}", flush=True)
    write_rows(out / "dev_grid.csv", audit)
    write_json(out / "best_params.json", {"dev": info, "selection_metric": "mean Dev delta_snr_db",
                                         "implementation": implementation(), "versions": versions(),
                                         "dev_waveforms_sha256": sorted(waveform_hashes(s)),
                                         "modal_config": MODAL_CONFIG, "params": chosen})


def evaluate(data, params_file, out):
    lock = json.loads(params_file.read_text(encoding="utf-8"))
    if (lock["implementation"] != implementation() or lock["modal_config"] != MODAL_CONFIG
            or lock["versions"] != versions()):
        raise ValueError("The locked implementation, configuration or runtime differs from Dev tuning.")
    expected = {f"{category}/{snr_db}" for category in CLASSES for snr_db in SNRS}
    if set(lock["params"]) != expected:
        raise ValueError("Invalid class and SNR keys in the parameter lock.")
    for params in lock["params"].values():
        if set(params) != set(GRID) or any(p not in GRID[m] for m, p in params.items()):
            raise ValueError("Parameters outside the frozen grid.")
    s, x, metadata, info = load_split(data, "test")
    if info["seed"] != lock["dev"]["seed"] or waveform_hashes(s).intersection(lock["dev_waveforms_sha256"]):
        raise ValueError("Test seed does not match the experiment or splits share a clean waveform.")
    rows, examples = [], {}
    for ci, category in enumerate(CLASSES):
        for si, (snr_db, sigma) in enumerate(zip(SNRS, SIGMAS)):
            truth = np.repeat(s[ci], REPLICAS, axis=0)
            observed = x[ci, si].reshape(-1, N)
            key = f"{category}/{snr_db}"
            predictions = {"noisy": observed, "wiener_oracle": next(wiener_candidates(observed, sigma, (), clean=truth))}
            for method, params in lock["params"][key].items():
                predictions[method] = next(candidates(method, observed, sigma, [params]))
            for method in METHODS:
                y = predictions[method]
                if not np.isfinite(y).all():
                    raise ValueError(f"Nonfinite prediction in {key} / {method}.")
                scores = global_metrics(truth, observed, y)
                for i, (s_i, x_i, y_i) in enumerate(zip(truth, observed, y)):
                    parent, replica = divmod(i, REPLICAS)
                    meta = metadata[ci][parent]
                    rows.append({"class": category, "snr_db": snr_db, "parent_id": meta["parent_id"],
                                 "replica": replica, "method": method,
                                 **{k: v[i] for k, v in scores.items()},
                                 **evaluate_structure(category, s_i, x_i, y_i, meta)})
            if snr_db in (10, 20):
                # Use the first Test parent and its first noise replica for descriptive plots.
                prefix = f"{category}_{snr_db}"
                examples[f"{prefix}_clean"] = truth[0]
                examples[f"{prefix}_meta"] = np.asarray(json.dumps(metadata[ci][0]))
                examples.update({f"{prefix}_{method}": predictions[method][0] for method in METHODS})
            print(f"Test evaluation complete for {key}", flush=True)
    write_rows(out / "test_metrics.csv", rows)
    np.savez_compressed(out / "example_waveforms.npz", **examples)
    clean_modal = [modal_metrics(meta["frequencies_hz"], identify_modes(wave),
                                meta["close_pair_indices"], meta["weak_index"])
                   for wave, meta in zip(s[CLASSES.index("S4")], metadata[CLASSES.index("S4")])]
    clean_modal_counts = {metric: sum(record[metric] for record in clean_modal) for metric in clean_modal[0]}
    write_json(out / "evaluation.json", {"test": info, "dev": lock["dev"], "modal_config": MODAL_CONFIG,
                                         "clean_modal_diagnostic": {"parents": len(clean_modal), **clean_modal_counts},
                                         "implementation": lock["implementation"], "versions": versions(),
                                         "best_params_sha256": sha256(params_file), "rows": len(rows),
                                         "sha256": {name: sha256(out / name) for name in
                                                    ("test_metrics.csv", "example_waveforms.npz")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("tune", "test"):
        command = sub.add_parser(stage)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True, help="New stage output directory")
        if stage == "test":
            command.add_argument("--params", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        if args.stage == "tune":
            tune(args.data, args.out)
        else:
            evaluate(args.data, args.params, args.out)


if __name__ == "__main__":
    main()
