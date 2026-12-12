"""Apply the archived R1 evaluator and compare the four fixed spectral-context waveform arms."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ACC = HERE.parents[1]
REF = HERE.parent / "reference_evaluation"
sys.path.insert(0, str(REF))
import evaluate_reference as ref

np = ref.np
ARMS = ("raw", "C", "permuted", "adjacent")
CONTRASTS = [(a, b) for i, b in enumerate(ARMS) for a in ARMS[:i]]
METRICS = ("true_matches", "n_report", "recall", "extra", "any_extra", "complete",
           "weakest", "both_closest", "waveform_mse", "waveform_relative_rmse",
           "direct_frf_error", "modal_frf_error")
PARAMS = ("freq_abs_error", "alpha_abs_error", "zeta_abs_error", "residue_abs_error_scaled")
CUT = 4.0264551179034065
sha, read, write = ref.sha, ref.read, ref.write


def inputs(split):
    root = ACC / "dense_modal_pilot" if split == "dev" else HERE
    dataset = root / "data" / (split + ".npz")
    prediction = HERE / "predictions" / (split + ".npz")
    status = read(prediction.with_suffix(".json"))
    manifest = root / "data/manifest.json"
    seal = HERE / "models/ENDPOINTS.json"
    assert sha(seal) == status["endpoints_sha256"]
    assert sha(dataset) == status["input_sha256"] == read(manifest)["splits"][split]["npz_sha256"]
    assert sha(prediction) == status["output_sha256"]
    if split == "confirm":
        assert sha(dataset) == read(seal)["confirmation_input_sha256"]
    with np.load(dataset, allow_pickle=False) as d, np.load(prediction, allow_pickle=False) as p:
        assert set(p.files) == {"parent", *ARMS}
        assert np.array_equal(d["parent"], p["parent"]) and np.array_equal(d["noisy"], p["raw"])
        assert len(set(d["geometry_sha256"])) == len(set(d["parent"])) == len(d["parent"])
        assert tuple(Counter(d["group"])[g] for g in ("dense5", "dense8", "guard")) == (
            (32, 32, 24) if split == "dev" else (192, 192, 96))
        waves = [p[k] for k in ARMS]
        clean = d["x"]
        assert all(w.shape == clean.shape and np.isfinite(w).all() for w in waves)
        data = {k: d[k] for k in ("parent", "group", "n_modes", "fd", "alpha", "residues",
                                  "mode_peak", "impulse")}
    jobs = []
    for i, count in enumerate(data["n_modes"]):
        args = (str(data["parent"][i]), str(data["group"][i]),
                *(data[k][i, :count] for k in ("fd", "alpha", "residues", "mode_peak")),
                data["impulse"][i], clean[i])
        jobs.append((args, [w[i] for w in waves]))
    identities = dict(data=sha(dataset), manifest=sha(manifest), predictions=sha(prediction),
                      prediction_status=sha(prediction.with_suffix(".json")), endpoints=sha(seal))
    return jobs, identities


def score(job):
    args, waves = job
    scores, poles, modes = [], [], []
    # ref.one reads one candidate per supplied label. Its third slot is an
    # optional clean comparator, while args carries the actual clean target.
    for start in range(0, len(ARMS), 2):
        labels = ARMS[start:start + 2]
        pair = waves[start:start + 2]
        if len(pair) == 1:
            pair = [pair[0], None]
        ref.ARMS = labels
        s, p, m = ref.one((*args, *pair, CUT))
        scores.extend(s)
        poles.extend(p)
        modes.extend(m)
    return scores, poles, modes


def interval(diff, draws):
    valid = np.isfinite(diff)
    if not valid.any():
        return dict(parents=0, delta=None, lo95=None, hi95=None)
    counts = valid[draws].sum(axis=1)
    sums = np.where(valid, diff, 0.)[draws].sum(axis=1)
    lo, hi = np.quantile(sums[counts > 0] / counts[counts > 0], [.025, .975])
    return dict(parents=int(valid.sum()), delta=float(diff[valid].mean()), lo95=lo, hi95=hi)


def aggregate(records, modes):
    lookup = {(r["parent"], r["arm"]): r for r in records}
    mode_hits = defaultdict(dict)
    for r in modes:
        if r["hit"]:
            mode_hits[r["parent"], r["arm"]][r["t"]] = r
    summary, contrasts, common = [], [], []
    for group in ("all", "dense", "dense5", "dense8", "guard"):
        ps = [p for (p, arm), r in lookup.items() if arm == "raw" and (
            group == "all" or group == r["group"] or group == "dense" and r["group"] in ("dense5", "dense8"))]
        strata = defaultdict(list)
        for i, p in enumerate(ps):
            r = lookup[p, "raw"]
            strata[r["group"], r["n_modes"]].append(i)
        rng = np.random.default_rng(ref.SEED)
        draws = np.concatenate([rng.choice(ix, (2500, len(ix))) for ix in strata.values()], axis=1)
        series = {}
        for arm in ARMS:
            row = dict(group=group, arm=arm, parents=len(ps), true_modes=sum(lookup[p, arm]["n_modes"] for p in ps))
            for m in METRICS:
                values = np.array([lookup[p, arm][m] for p in ps], dtype=float)
                series[arm, m] = values
                row["mean_" + m] = np.nanmean(values)
                if m in ("true_matches", "n_report", "extra", "any_extra", "complete", "weakest", "both_closest"):
                    row["total_" + m] = int(np.nansum(values))
                    row["eligible_" + m] = int(np.isfinite(values).sum())
            summary.append(row)
        for base, arm in CONTRASTS:
            for m in METRICS:
                diff = series[arm, m] - series[base, m]
                contrasts.append(dict(group=group, relative_to=base, arm=arm, metric=m, **interval(diff, draws),
                                      higher=int((diff > 0).sum()), same=int((diff == 0).sum()),
                                      lower=int((diff < 0).sum())))
            common_hits = [(mode_hits[p, base], mode_hits[p, arm]) for p in ps]
            shared = [sorted(a.keys() & b.keys()) for a, b in common_hits]
            for m in PARAMS:
                means = np.array([[np.mean([row[t][m] for t in ids]) if ids else np.nan for row in pair]
                                  for ids, pair in zip(shared, common_hits, strict=True)])
                diff = means[:, 1] - means[:, 0]
                is_valid = np.isfinite(diff)
                common.append(dict(group=group, relative_to=base, arm=arm, metric=m,
                                   common_modes=sum(map(len, shared)), **interval(diff, draws),
                                   baseline_mean=np.mean(means[is_valid, 0]) if is_valid.any() else None,
                                   compared_mean=np.mean(means[is_valid, 1]) if is_valid.any() else None))
    return summary, contrasts, common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = HERE / "results"
    dst = root / args.split
    previous = read(REF / "historical/VERIFY.json")
    assert sha(Path(ref.__file__)) == previous["evaluator_sha"]
    assert ref.ret.compare.signature() == previous["signature"]
    assert ref.ret.previous.thresholds()[0]["reference"] == previous["threshold"] == CUT
    lock_path = HERE / "EVALUATION_LOCK.json"
    lock = read(lock_path)
    assert lock["cutoff"] == CUT and lock["arms"] == list(ARMS)
    for name, digest in lock["files"].items():
        assert sha(HERE / name) == digest, name
    jobs, provenance = inputs(args.split)
    ids = dict(inputs=provenance, threshold=CUT, parents=len(jobs), split=args.split,
               evaluation_lock_sha=sha(lock_path),
               evaluator_sha=sha(Path(__file__)), protocol_sha=sha(HERE / "EVALUATION_PROTOCOL.md"),
               reference_evaluator_sha=previous["evaluator_sha"], reference_signature=previous["signature"])
    if dst.exists():
        saved = read(dst / "VERIFY.json")
        assert all(saved[k] == v for k, v in ids.items()) and all(
            sha(dst / (k + ".csv")) == digest for k, digest in saved["outputs"].items())
        return
    scores, poles, modes = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (s, p, m) in enumerate(pool.map(score, jobs, chunksize=2), 1):
            scores.extend(s)
            poles.extend(p)
            modes.extend(m)
            if i % 32 == 0:
                print(args.split, i, "/", len(jobs), flush=True)
    assert len(scores) == len(jobs) * len(ARMS) and len(modes) == sum(s["n_modes"] for s in scores)
    assert len(poles) == sum(s["n_report"] for s in scores)
    summary, contrasts, common = aggregate(scores, modes)
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / args.split
        staging.mkdir()
        outputs = dict(scores=scores, poles=poles, modes=modes, summary=summary, intervals=contrasts,
                       common_parameter_errors=common)
        for key, rows in outputs.items():
            ref.ret.compare.csv_out(staging / (key + ".csv"), rows)
        write(staging / "VERIFY.json", dict(**ids, outputs={k: sha(staging / (k + ".csv")) for k in outputs}))
        staging.rename(dst)
    print(args.split, len(jobs), "completed", flush=True)


if __name__ == "__main__":
    main()
