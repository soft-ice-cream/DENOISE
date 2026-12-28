"""M0 replays the existing paired baseline path without evaluating smoke weights."""
from functools import lru_cache
import os
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
sys.path.insert(0, str(HERE.parent/"sc_sigma_decouple_probe"))
import runtime
from run_probe import observe, evaluate, COLUMNS
from audit import aggregate, baseline_errors


def replay():
    assert __debug__ and os.environ.get("GITHUB_ACTIONS") == "true"
    b = runtime.backend()
    b.ps.cases = lru_cache(maxsize=2)(b.ps.cases)
    # The registered baseline branch computes Wsingle and SC-MC together.
    teacher = runtime.frozen()
    rows = []
    counts = dict(forward=0, h1=0, plscf=0, lsfd=0)
    for part in ("T0", "T1"):
        items = b.preparation(part)
        assert len(items) == 3
        for item in items:
            print(part, item[1], flush=True)
            for data in observe(b, part, item):
                evaluate(b, teacher, data, True, counts, rows)
    folds = pd.DataFrame(rows, columns=COLUMNS)
    scores = aggregate(folds)
    errors = baseline_errors(scores)
    print(scores.to_string(index=False), errors, counts, flush=True)
    OUT.mkdir(exist_ok=True)
    folds.to_csv(OUT/"baseline_folds.csv", index=False, lineterminator="\n")
    scores.to_csv(OUT/"method_ledger.csv", index=False, lineterminator="\n")
    runtime.save(OUT/"alignment.json", dict(counts=counts, **errors,
                 run=os.environ["GITHUB_RUN_ID"], commit=os.environ["GITHUB_SHA"],
                 baseline_sha256=runtime.sha(runtime.BASELINE)))
    assert errors["wsingle_repro_max_abs_diff"] < .05, errors


if __name__ == "__main__":
    replay()
