"""Frozen T-only replay using reloaded, post-check EMA snapshots."""
import os
from functools import lru_cache
import pandas as pd
import torch

import eval_ema as e
from ablation3k.model import AblationNet, ARMS
from runtime import read, sha, save
from verify_ablation import D, training_evidence


def run():
    if not __debug__ or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Use the registered Actions replay with assertions enabled")
    evidence = training_evidence()
    torch.set_num_threads(1)
    models = {}
    for arm in ARMS:
        meta = read(D/(arm+".json"))
        path = D/meta["file"]
        assert sha(path) == evidence["weights"][arm]
        net = AblationNet(arm)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True),strict=True)
        assert sum(p.numel() for p in net.parameters()) == evidence["parameters"][arm]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        models[arm] = net.eval().requires_grad_(False)
    b = e.runtime.backend()
    b.ps.cases = lru_cache(maxsize=2)(b.ps.cases)
    teacher = e.runtime.frozen()
    rows, cache = [], []
    counts = dict(forward=0,h1=0,plscf=0,lsfd=0,b2_waveforms=0)
    for part in ("T0","T1"):
        items = b.preparation(part)
        assert len(items)==3
        for item in items:
            for data in e.observe(b, part, item):
                e.evaluate(b,teacher,data,True,counts,rows)
                cache.append(data)
    errors = e.baseline_errors(e.aggregate(pd.DataFrame(rows)))
    print("baseline replay",errors,flush=True)
    assert len(cache)==36 and len(rows)==432 and max(errors.values())<.05
    original = e.run_probe.denoise
    try:
        e.run_probe.denoise = e.ema_outputs
        for i, data in enumerate(cache,1):
            print("T", i, data[0]["spectrum"], data[0]["batch"], flush=True)
            e.evaluate(b,models,data,False,counts,rows)
    finally:
        e.run_probe.denoise = original
    df = pd.DataFrame(rows, columns=e.COLUMNS)
    df.to_csv(D/"folds.csv",index=False,lineterminator="\n")
    save(D/"replay.json",dict(counts=counts,errors=errors,weights=evidence["weights"],
         run=os.environ["GITHUB_RUN_ID"], source=os.environ["GITHUB_SHA"],
         diagnostic_sha256=sha(D/"zf0_diag.json"),folds_sha256=sha(D/"folds.csv")))
    print(e.aggregate(df).to_string(index=False),counts,flush=True)


if __name__=="__main__":
    run()
