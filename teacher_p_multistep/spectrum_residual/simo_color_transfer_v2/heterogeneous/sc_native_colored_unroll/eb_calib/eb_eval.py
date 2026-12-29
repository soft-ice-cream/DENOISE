"""Frozen EB-Calib shard worker.

The base replay delegates to the sealed full25k evaluator.  Live shards score
the two sealed TimeOnly EMA weights, ordinary Protect, and EB-Calib+Protect on
the same observations before the frozen H1/pLSCF/LSFD chain is invoked.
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
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(PARENT.parent))
sys.path.insert(0, str(HERE))

import eval_full25k as frozen
import eval_ema as e
import diag25k_ckpt as ck
from full25k import SHARDS, SPECTRA, parts, read, save, sha
from eb_core import apply as eb_apply

S0, S1 = ck.S0, ck.S1
P0, P1 = "B2-TimeOnly+Protect-s0", "B2-TimeOnly+Protect-s1"
E0, E1 = "B2-TimeOnly+EB+Protect-s0", "B2-TimeOnly+EB+Protect-s1"
LIVE = [P0, P1, E0, E1]


def models():
    from ablation3k.model import AblationNet
    out = {}
    for name in (S0, S1):
        ck.identity(name)
        net = AblationNet("B2-TimeOnly")
        net.load_state_dict(torch.load(ck.SNAPSHOTS[name], map_location="cpu", weights_only=True), strict=True)
        assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in net.parameters())
        out[name] = net.eval().requires_grad_(False)
    return out


def protect_active(y, psd, x):
    from single import protect
    out = y.copy()
    active = psd.max(axis=1) > 0
    if active.any():
        out[active] = protect(y[active], psd[active], x[active])
    return out


def score_live(b, nets, data, noise, counts, rows, gamma_rows):
    tag, y, k, item, _ = data
    x = frozen.outputs(nets, y, k, counts)
    signals = {
        P0: protect_active(y, k, x[S0]),
        P1: protect_active(y, k, x[S1]),
    }
    eb_gammas = {}
    for name, p_name in ((S0, E0), (S1, E1)):
        signals[p_name], gamma = eb_apply(nets[name], y, k, counts)
        eb_gammas[name] = gamma
    if tag["db"] >= 20:
        assert tag["panel"] == "Q"
        signals["raw"] = y
        counts["raw_waveforms"] += len(y)

    for gamma in eb_gammas.values():
        for i, value in enumerate(gamma):
            gamma_rows.append(dict(panel=tag["panel"], uid=tag["uid"],
                spectrum=tag["spectrum"], batch=tag["batch"], case=tag["case"],
                db=tag["db"], cal=tag["cal"], kind=tag["kind"], seed="pooled",
                gamma=float(value)))

    start = len(rows)
    original = e.run_probe.denoise
    try:
        e.run_probe.denoise = lambda prepared, *unused: prepared
        e.evaluate(b, signals, data, False, counts, rows)
    finally:
        e.run_probe.denoise = original

    if tag["panel"] == "Q":
        xref = item[3]
        bins = b.ps.grid("Q")
        i, j, _ = b.ps.p.folds[0]
        shape = xref[:, :2].shape
        def pair(a):
            return b.ps.tx(a, bins)[:, [i, j]]
        den = b.energy(pair(noise.reshape(shape)))
        assert den > 0
        truth = pair(xref)
        energy = {m: b.energy(pair(v.reshape(shape)) - truth) / den
                  for m, v in signals.items()}
        if tag["kind"] == "Probe":
            assert energy["raw"] == 0
        for row in rows[start:]:
            row["energy"] = energy[row["method"]]


def worker(items):
    torch.set_num_threads(1)
    b = e.runtime.backend()
    nets = models()
    frozen.SPECTRA = SPECTRA
    counts = Counter()
    rows, gamma_rows = [], []
    for part, value in items:
        item = b.parent(80700 + int(part[1:]), value) if part.startswith("Q") else value
        for data, noise in frozen.observations(b, part, item, False):
            score_live(b, nets, data, noise, counts, rows, gamma_rows)
        print(part, item[1], dict(counts), flush=True)
    return rows, gamma_rows, counts


def run(stage, shard, dest):
    assert __debug__ and os.environ.get("GITHUB_ACTIONS") == "true"
    assert os.environ.get("RUNNER_OS") == "Linux" and not torch.cuda.is_available()
    if stage == "base":
        frozen.run("base", shard, dest)
        return
    assert stage == "live" and shard in SHARDS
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
    rows, gamma_rows = [], []
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
        for batch, gammas, counts in pool.map(worker, [items[i::n] for i in range(n)]):
            rows.extend(batch)
            gamma_rows.extend(gammas)
            total.update(counts)
    dest.mkdir(parents=True, exist_ok=True)
    scores = dest / f"live-{shard}-scores.csv.gz"
    gammas = dest / f"live-{shard}-gamma.csv.gz"
    pd.DataFrame(rows).to_csv(scores, index=False, lineterminator="\n",
                              compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(gamma_rows).to_csv(gammas, index=False, lineterminator="\n",
                                   compression={"method": "gzip", "mtime": 0})
    save(dest / f"live-{shard}.json", dict(training=0, endpoint="outZ", shard=shard,
        source=os.environ["GITHUB_SHA"], run=os.environ["GITHUB_RUN_ID"],
        rows=len(rows), gamma_rows=len(gamma_rows), counts=dict(total),
        files={scores.name: sha(scores), gammas.name: sha(gammas)},
        weights={name: ck.identity(name) for name in (S0, S1)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("base", "live"))
    p.add_argument("shard", choices=SHARDS)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    run(a.stage, a.shard, a.dest)

