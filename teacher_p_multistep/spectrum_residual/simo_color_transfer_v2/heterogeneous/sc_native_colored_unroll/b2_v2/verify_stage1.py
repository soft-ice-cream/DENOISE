"""Read-only proof and reduction for the B2-v2 stage-one replay."""
from collections import Counter
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE))
from full25k import (HERE as PARENT, REPO, H, JOINT, SHARDS, PRIMARY, REFS,
                     OBS, METRICS, N, archive, intervals, parts, sources,
                     csv, read, save, sha)

OUT = HERE / "results"
MODELS = ["B2-v2", "B2-v2+Protect"]
TABLES = [OUT / "stage1_summary.csv", OUT / "stage1_guard.csv", OUT / "stage1_appendix_R.csv"]
REPORT = HERE / "B2V2_STAGE1_REPORT.md"
FINAL_SEAL = HERE / "B2V2_STAGE1_SEAL.json"


def stage_summary(x):
    assert x.db.eq(5).all() and x.cal.eq("L4").all() and x.kind.eq("Added").all()
    keys = ["panel", "spectrum", "gate", "method"]
    g = x.groupby(keys, dropna=False)
    out = g[METRICS].mean()
    out["n"] = g.size()
    out["weak_pct"] = 100 * g.weak_hit.sum() / g.weak.sum().replace(0, np.nan)
    out = out.reset_index()
    expected = {"Q": 192, "T": 36, "F": 96}
    for r in out.itertuples():
        multiplier = 2 if r.method in ("SC-A", "SC-Tune") else 1
        assert r.n == expected[r.panel] * multiplier, (r.panel, r.spectrum, r.gate, r.method, r.n)
    return out


def validate_shard(shard, x, meta, dest):
    assert meta["training"] == 0 and meta["shard"] == shard
    assert sha(dest / f"live-{shard}.csv.gz") == meta["sha256"]
    assert len(x) == meta["rows"]
    assert x.panel.eq(shard[0]).all() and x.gate.isin([3, 4]).all()
    assert x.holdout.isin([2] if shard.startswith("Q") else [0, 1, 2]).all()
    assert x.output.str.fullmatch("[a-f0-9]{64}").all()
    assert x.H1.str.fullmatch("[a-f0-9]{64}").all()
    assert np.isfinite(x[METRICS]).all().all() and x.f1.between(0, 100).all()
    assert x.groupby(OBS + ["method"]).output.nunique().eq(1).all()
    assert x.groupby(OBS + ["method", "holdout"]).H1.nunique().eq(1).all()
    assert set(x.method) == set(MODELS) | ({"raw"} if shard.startswith("Q") else set())
    if shard.startswith("Q"):
        assert np.isfinite(x.energy).all() and x.energy.ge(0).all()


def collect(dest, run, source):
    frames = []
    counts = Counter()
    hashes = {}
    for shard in SHARDS:
        p = dest / f"live-{shard}.csv.gz"
        m = dest / f"live-{shard}.json"
        info = read(m)
        assert info["run"] == run and info["source"] == source
        assert info["weight"] == sha(OUT / "B2-v2-s0-step15000-ema.pt")
        x = csv(p)
        validate_shard(shard, x, info, dest)
        frames.append(x)
        counts.update(info["counts"])
        hashes[p.name] = sha(p)
        hashes[m.name] = sha(m)
    all_rows = pd.concat(frames, ignore_index=True)
    assert not all_rows.duplicated(OBS + ["method", "holdout", "gate"]).any()
    assert counts["h1"] == counts["plscf"] and counts["lsfd"] == 2 * counts["h1"]
    return all_rows, dict(counts), hashes


def baseline(dest):
    frames = [csv(dest / f"base-{s}.csv.gz") for s in SHARDS]
    x = pd.concat(frames, ignore_index=True)
    assert set(x.method) == {"Wsingle", "SC-MC"}
    # The sealed full25k reducer is the baseline oracle.
    from full25k import align
    errors = align(x)
    return errors


def reduce_live(x, baseline_errors):
    hist = archive()
    low_ref = hist[(hist.db == 5) & hist.method.isin(REFS)]
    low_b2 = x[x.db == 5].copy()
    main = stage_summary(pd.concat([low_ref, low_b2], ignore_index=True))
    main["role"] = np.where(main.gate == 3, "primary", "diagnostic")
    # Bring the already sealed 25k TimeOnly aggregate into the comparison
    # table. It is a read-only reference and is never mixed into scoring or
    # guard decisions for the new 15k model.
    prior_path = HERE.parent / "results" / "full25k_summary.csv"
    if prior_path.is_file():
        prior = pd.read_csv(prior_path)
        prior = prior[(prior.method == "B2-TimeOnly") & (prior.db == 5) &
                      prior.spectrum.isin(PRIMARY)].copy()
        keep = ["panel", "spectrum", "gate", "method", *METRICS,
                "n", "weak_pct", "db", "cal", "role"]
        prior = prior[keep]
        main = pd.concat([main, prior], ignore_index=True)
    # Keep R out of the main table even though it is replayed in the same job.
    appendix = main[main.spectrum == "R"].copy()
    main = main[main.spectrum.isin(PRIMARY)].copy()
    # The frozen guard reducer is defined for the primary gate only.  Keep
    # gate=4 as a diagnostic column in the main table, but do not pass it into
    # the high-SNR guard interval calculation.
    qhigh = x[(x.panel == "Q") & (x.db >= 20) & (x.gate == 3) &
              x.spectrum.isin(PRIMARY[1:]) &
              x.method.isin(MODELS + ["raw"])]
    guard = intervals(qhigh, True, MODELS)
    guard["training"] = 0
    guard["endpoint"] = "outZ"
    guard["role"] = "guard"
    return main, guard, appendix


def _seal(summary, guard, appendix, baseline_errors, counts, run, source):
    """Write a content-addressed release seal after all reducers succeed."""
    from report_stage1 import write
    training_path = OUT / "train_s0.json"
    training = read(training_path) if training_path.is_file() else {}
    report = write(summary, guard, baseline_errors, training, REPORT)
    source_files = [HERE / n for n in
                    ("model.py", "synth_data.py", "losses.py", "train.py",
                     "make_m0_seal.py", "eval_stage1.py", "verify_stage1.py",
                     "report_stage1.py", "M0_SEAL.json")]
    files = [*TABLES, report, OUT / "m0_check.json", training_path,
             OUT / "B2-v2-s0-step15000-ema.pt", *source_files]
    files = [p for p in files if p.is_file()]
    hashes = {p.relative_to(HERE).as_posix(): sha(p) for p in files}
    payload = dict(training=0, run=run, source=source, endpoint="outZ",
                   strict_single_channel=True, third_specimen_sealed=True,
                   baseline_errors_pp=baseline_errors, counts=counts,
                   rows=dict(summary=len(summary), guard=len(guard), appendix_R=len(appendix)),
                   sha256=hashes)
    save(FINAL_SEAL, payload)
    return payload


def verify_seal():
    seal = read(FINAL_SEAL)
    assert seal["training"] == 0 and seal["endpoint"] == "outZ"
    assert seal["strict_single_channel"] and seal["third_specimen_sealed"]
    for rel, digest in seal["sha256"].items():
        p = HERE / rel
        assert p.is_file() and sha(p) == digest, rel
    assert len(csv(TABLES[0])) == seal["rows"]["summary"]
    assert len(csv(TABLES[1])) == seal["rows"]["guard"]
    assert len(csv(TABLES[2])) == seal["rows"]["appendix_R"]
    return seal


def main(stage, dest=None):
    assert __debug__
    if stage == "hash":
        verify_seal()
        print("stage-one seal verified")
        return
    assert stage in ("release", "verify") and dest is not None
    seal = read(HERE / "M0_SEAL.json")
    run, source = (os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_SHA"])
    if stage == "verify":
        old = read(HERE / "B2V2_STAGE1_SEAL.json")
        run, source = old["run"], old["source"]
    base_errors = baseline(dest)
    x, counts, artifacts = collect(dest, run, source)
    summary, guard, appendix = reduce_live(x, base_errors)
    if stage == "release":
        OUT.mkdir(parents=True, exist_ok=True)
        summary.to_csv(TABLES[0], index=False, lineterminator="\n")
        guard.to_csv(TABLES[1], index=False, lineterminator="\n")
        appendix.to_csv(TABLES[2], index=False, lineterminator="\n")
    assert len(summary) in (108, 126) and len(guard) == 80 and len(appendix) == 36
    if stage == "release":
        _seal(summary, guard, appendix, base_errors, counts, run, source)
    else:
        verify_seal()
    print("stage1", counts, base_errors, len(summary), len(guard), len(appendix))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("release", "verify", "hash"))
    p.add_argument("dest", nargs="?", type=Path)
    a = p.parse_args()
    main(a.stage, a.dest)
