"""Frozen stage-one evaluator for the isolated B2-v2 directory.

This is a thin adapter around the already sealed ``eval_full25k`` replay.  It
changes only the denoiser and adds the registered single-channel Protect
post-processing.  No labels, panels, or test spectra enter the model.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent)); sys.path.insert(0, str(HERE))
import eval_ema as e
import eval_full25k as frozen
from full25k import SHARDS, PRIMARY, SPECTRA, parts, read, save, sha

OUT = HERE / "results"
WEIGHT = OUT / "B2-v2-s0-step15000-ema.pt"
METHOD = "B2-v2"
PROTECTED = "B2-v2+Protect"


def load_model():
    from model import B2v2Net
    net = B2v2Net()
    state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def outputs(net, u, k, counts):
    y = torch.as_tensor(u, dtype=torch.float32)
    s = torch.as_tensor(k, dtype=torch.float32)
    assert y.shape == (len(u), 2048) and s.shape == (len(u), 1025)
    vals = [net(a, b, endpoint="outZ")
            for a, b in zip(y.split(8), s.split(8), strict=True)]
    out = torch.cat(vals).double().numpy()
    assert out.shape == u.shape and np.isfinite(out).all()
    counts["b2_waveforms"] += len(u)
    counts["b2_batches"] += len(vals)
    return out


def outputs_with_protect(net, u, k, counts):
    pred = outputs(net, u, k, counts)
    from single import protect
    protected = protect(u, k, pred)
    assert protected.shape == pred.shape and np.isfinite(protected).all()
    counts["protected_waveforms"] += len(u)
    return {METHOD: pred, PROTECTED: protected}


def score_live(b, net, data, noise, counts, rows):
    tag, u, k, item, _ = data
    signals = outputs_with_protect(net, u, k, counts)
    if tag["db"] >= 20:
        assert tag["panel"] == "Q"
        signals["raw"] = u
        counts["raw_waveforms"] += len(u)
    start = len(rows)
    original = e.run_probe.denoise
    try:
        # evaluate() remains the frozen H1, pLSCF, LSFD and grade chain.
        e.run_probe.denoise = lambda prepared, *unused: prepared
        e.evaluate(b, signals, data, False, counts, rows)
    finally:
        e.run_probe.denoise = original
    if tag["panel"] == "Q":
        x = item[3]
        bins = b.ps.grid("Q")
        i, j, _ = b.ps.p.folds[0]
        shape = x[:, :2].shape
        def pair(a):
            return b.ps.tx(a, bins)[:, [i, j]]
        den = b.energy(pair(noise.reshape(shape)))
        assert den > 0
        truth = pair(x)
        energy = {m: b.energy(pair(v.reshape(shape)) - truth) / den
                  for m, v in signals.items()}
        if tag["kind"] == "Probe":
            assert energy["raw"] == 0
        for row in rows[start:]:
            row["energy"] = energy[row["method"]]


def worker(arg):
    stage, items = arg
    torch.set_num_threads(1)
    b = e.runtime.backend()
    net = e.runtime.frozen() if stage == "base" else load_model()
    counts = Counter()
    rows = []
    for part, value in items:
        item = b.parent(80700 + int(part[1:]), value) if part.startswith("Q") else value
        for data, noise in frozen.observations(b, part, item, stage == "base"):
            if stage == "base":
                e.evaluate(b, net, data, True, counts, rows)
            else:
                score_live(b, net, data, noise, counts, rows)
        print(part, item[1], dict(counts), flush=True)
    return rows, counts


def run(stage, shard, dest):
    assert __debug__ and os.environ.get("GITHUB_ACTIONS") == "true"
    assert os.environ.get("RUNNER_OS") == "Linux" and not torch.cuda.is_available()
    if stage == "live":
        # M0_SEAL records repository-relative paths, while older handoffs used
        # only the basename. Accept either representation during the migration.
        m0 = read(HERE / "M0_SEAL.json")
        recorded = m0.get("sha256", {})
        digest = recorded.get(WEIGHT.relative_to(HERE).as_posix(), recorded.get(WEIGHT.name))
        assert WEIGHT.is_file() and sha(WEIGHT) == digest
    if shard.startswith("Q"):
        items = [(shard, i) for i in range(8)]
    else:
        b = e.runtime.backend()
        b.ps.cases = lru_cache(maxsize=2)(b.ps.cases)
        items = [(p, item) for p in sorted({r[0] for r in parts(shard)})
                 for item in b.preparation(p)]
        assert sorted((p, item[1]) for p, item in items) == parts(shard)
    n = min(4, len(items))
    total = Counter()
    rows = []
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
        for batch, counts in pool.map(worker, [(stage, items[i::n]) for i in range(n)]):
            rows.extend(batch)
            total.update(counts)
    dest.mkdir(parents=True, exist_ok=True)
    name = f"{stage}-{shard}"
    path = dest / (name + ".csv.gz")
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n",
                              compression={"method": "gzip", "mtime": 0})
    save(dest / (name + ".json"), dict(training=0, stage=stage, shard=shard,
         run=os.environ["GITHUB_RUN_ID"], source=os.environ["GITHUB_SHA"],
         rows=len(rows), counts=dict(total), sha256=sha(path),
         weight=None if stage == "base" else sha(WEIGHT)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("base", "live"))
    p.add_argument("shard", choices=SHARDS)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    run(a.stage, a.shard, a.dest)
