"""Frozen inputs, output paths, and local reuse of the v14 experiment."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import os
import sys

PROGRAM = Path(__file__).resolve().parent
RUN = PROGRAM.parent
ROOT = RUN.parents[1]
V14 = RUN.with_name("mechanical_v14_01")
PLAN = ROOT / "conv_cp_1d_v14b_teacher_retained_crossgrid_plan_refined.md"
DATA = RUN / "data"
COMPARISON = RUN / "comparison"
PROTOCOL = RUN / "protocol.json"
HISTORY = V14 / "training_protocol.json"
MIXTURE = "mixture7030"
ANCHOR_FRACTION = .225
BOOTSTRAP_SEED = 202612081421
CONFIRM_SEED = 202612081422

# Spawned scoring workers and the deterministic CUDA replay use the same settings.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

sys.path.insert(0, str(V14 / "program"))
from v14_grid_common import (  # noqa: E402
    ANCHOR, COMMON_BAND, CONFIRM_GRIDS, DEV_GRIDS, GEOMETRY_GRIDS, SEEDS, TRAIN_GRIDS,
    V13, V13_FREEZE, check, configure, hot_models, hot_name, np, read_json, read_npz,
    sha_file, source_hashes, support, verify_file, verify_sources, write_csv, write_json,
)
from v13_common import frozen_json  # noqa: E402


@contextmanager
def module_options(module, **options):
    previous = {key: getattr(module, key) for key in options}
    try:
        for key, value in options.items():
            setattr(module, key, value)
        yield
    finally:
        for key, value in previous.items():
            setattr(module, key, value)


def status(stage, **values):
    write_json(RUN / "status.json",
               dict(stage=stage, at=datetime.now(timezone.utc).isoformat(), **values))


def grid_name(grid):
    return f"{grid[0]}/{grid[1]}"


def freeze_inputs(specs):
    legacy = read_json(HISTORY)
    verify_sources(legacy["sources"])
    verification = read_json(V14 / "verification.json")
    verify_sources(verification["files"])
    check(verification["verified"] and verification["action"] == "warmup_stopped",
          "Expected the completed v14 clean-supervision comparison")
    mixture = V14 / "data" / MIXTURE / "seal.json"
    verify_sources(read_json(mixture)["files"])
    check(legacy["warmup"]["backup_anchor_fraction"] == ANCHOR_FRACTION
          and legacy["training_rates"] == dict(head=.0003, backbone=.0001, final=.00001)
          and legacy["batch"] == 32 and tuple(legacy["seeds"]) == SEEDS,
          "The frozen v14 warm schedule differs from v14b")
    from v12_common import CALIBRATION
    from v6_common import teacher_assets
    from v14_resume import archived_control_paths

    input_paths = [HISTORY, V14 / "verification.json", mixture, V13_FREEZE, CALIBRATION, PLAN]
    input_paths.extend(sorted((V14 / "program").glob("*.py")))
    input_paths.extend(sorted(PROGRAM / name for name in
                              ("v14b_common.py", "v14b_evaluate.py", "v14b_train.py")
                              if (PROGRAM / name).is_file()))
    for directories in archived_control_paths().values():
        input_paths.extend(path / "audit.json" for path in directories)
    protocol = dict(
        files=source_hashes(input_paths), hot=specs, teacher=teacher_assets(), seeds=list(SEEDS),
        development_grids=[list(grid) for grid in DEV_GRIDS],
        planned_confirmation_grids=[list(grid) for grid in CONFIRM_GRIDS],
        microbatches=legacy["microbatches"], first_schedule=legacy["training_rates"],
        retry=dict(warmup=500, backbone=3e-5, head=1e-4, final=1e-5),
        mixture_phase="warm", anchor_fraction=ANCHOR_FRACTION, batch=32,
        milestones=dict(indomain=[4000], mixed=[4000, 8000]),
        rolling_interval=500, development_bootstrap=10000,
        warm_margin=-.03, select_margin=-.02, front_tail_margin=-1., zero_margin=.03,
    )
    # JSON round-trip normalizes integer keys in the archived seed specification.
    import json
    protocol = json.loads(json.dumps(protocol))
    frozen_json(PROTOCOL, protocol)
    return protocol
