"""Frozen T replay. M0 baseline mode or two 3k EMA arms with both endpoints."""
import argparse
import numpy as np
import torch
from model import NativeColoredUnrollNet
from functools import lru_cache
import os
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
sys.path.insert(0, str(HERE.parent/"sc_sigma_decouple_probe"))
import runtime
import run_probe
from run_probe import observe, evaluate, COLUMNS
from audit import aggregate, baseline_errors


def replay(probe):
    assert __debug__ and os.environ.get("GITHUB_ACTIONS") == "true"
    b = runtime.backend()
    b.ps.cases = lru_cache(maxsize=2)(b.ps.cases)
    # The registered baseline branch computes Wsingle and SC-MC together.
    teacher = runtime.frozen()
    rows, cache = [], []
    counts = dict(forward=0, h1=0, plscf=0, lsfd=0)
    for part in ("T0", "T1"):
        items = b.preparation(part)
        assert len(items) == 3
        for item in items:
            print(part, item[1], flush=True)
            for data in observe(b, part, item):
                evaluate(b, teacher, data, True, counts, rows)
                if probe:
                    cache.append(data)
    folds = pd.DataFrame(rows, columns=COLUMNS)
    scores = aggregate(folds)
    errors = baseline_errors(scores)
    print(scores.to_string(index=False), errors, counts, flush=True)
    assert max(errors.values()) < .05, errors
    if probe:
        return score_probe(b, cache, rows, errors, counts)
    OUT.mkdir(exist_ok=True)
    folds.to_csv(OUT/"baseline_folds.csv", index=False, lineterminator="\n")
    scores.to_csv(OUT/"method_ledger.csv", index=False, lineterminator="\n")
    runtime.save(OUT/"alignment.json", dict(counts=counts, **errors,
                 run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                 baseline_sha256=runtime.sha(runtime.BASELINE)))
    assert errors["wsingle_repro_max_abs_diff"] < .05, errors


PROBE = OUT/"probe3k"


def load_arms():
    models = {}
    for name in ("B2-Base", "B2-Full"):
        meta = runtime.read(PROBE/(name+".json"))
        assert meta["steps"] == 3000 and meta["seed"] == 0 and meta["arm"] == name
        path = PROBE/f"{name}-ema-s0-step3000.pt"
        assert runtime.sha(path) == meta["sha256"]
        model = NativeColoredUnrollNet()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models[name] = model.eval().requires_grad_(False)
    return models


@torch.inference_mode()
def ema_outputs(models, u, k, baseline, counts):
    assert not baseline
    inputs = torch.as_tensor(u, dtype=torch.float32)
    noise = torch.as_tensor(k, dtype=torch.float32)
    assert torch.isfinite(inputs).all() and torch.isfinite(noise).all() and noise.min() >= 0
    outputs = {}
    for name, model in models.items():
        for endpoint in ("outZ", "outX"):
            key = name+"_"+endpoint
            results = [model(y, s, endpoint=endpoint)
                       for y, s in zip(inputs.split(8), noise.split(8), strict=True)]
            # Convert the predicted time samples to the frozen double precision EMA input.
            outputs[key] = torch.cat(results).double().numpy()
            assert outputs[key].shape == u.shape and np.isfinite(outputs[key]).all()
            counts["b2_waveforms"] += len(u)
    return outputs


def score_probe(b, cache, rows, errors, counts):
    assert len(cache) == 36 and len(rows) == 432
    models = load_arms()
    counts["b2_waveforms"] = 0
    # The original single-process evaluator resolves its denoiser at module scope.
    # Bind only that function during inference. All scoring code and files remain frozen.
    original = run_probe.denoise
    try:
        run_probe.denoise = ema_outputs
        for index, data in enumerate(cache, 1):
            print("T replay", index, data[0]["spectrum"], data[0]["batch"], flush=True)
            evaluate(b, models, data, False, counts, rows)
    finally:
        run_probe.denoise = original
    assert len(rows) == 1296
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(PROBE/"folds.csv", index=False, lineterminator="\n")
    runtime.save(PROBE/"replay.json", dict(counts=counts, **errors,
                 run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                 baseline_sha256=runtime.sha(runtime.BASELINE),
                 weights={m: runtime.read(PROBE/(m+".json"))["sha256"] for m in models}))
    print(aggregate(df).to_string(index=False), counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe3k", action="store_true")
    replay(parser.parse_args().probe3k)
