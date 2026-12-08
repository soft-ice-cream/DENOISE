"""Paths, frozen v13 reference weights, and registered acquisition grids."""

from datetime import datetime, timezone
from pathlib import Path
import sys

PROGRAM = Path(__file__).resolve().parent
RUN = PROGRAM.parent
V13 = RUN.with_name("mechanical_v13_01")
ROOT = RUN.parents[1]
PLAN = ROOT / "Conv-CP-1D_跨采样率与跨时长保守势验证方案_v14.md"
PREFLIGHT = RUN / "preflight"
sys.path.insert(0, str(V13 / "program"))

from v13_common import (
    SEEDS, check, configure, development_data, np, read_json, read_npz, sha_file, source_hashes,
    support, verify_file, verify_sources, write_csv, write_json,
)
from v11_evaluate import read_forecast
from v8_evaluate import Students
from v2_support import ACC, PORTABLE, SCALE
import torch

ANCHOR = (512, 2048)
FIXED_DURATION = ((256, 1024), ANCHOR, (1024, 4096), (2048, 8192))
FIXED_RATE = ((512, 512), (512, 1024), ANCHOR, (512, 4096))
TRAIN_GRIDS = tuple((fs, n) for fs in (512, 1024) for n in (1536, 2048, 3072))
DEV_GRIDS = (*TRAIN_GRIDS, (512, 2560))
CONFIRM_GRIDS = tuple(dict.fromkeys((*FIXED_DURATION, *FIXED_RATE)))
GEOMETRY_GRIDS = (*CONFIRM_GRIDS, (512, 1027))
COMMON_BAND = (10., 100.)
FULL_BAND = (10., 220.)
PHYSICAL_SEED = 202612081401
GEOMETRY_SEED = 202612081402
IMMUTABLE_NAMES = {17: 136, 29: 124}
V13_FREEZE = V13 / "comparison/confirm/freeze.json"


def status(stage, **values):
    write_json(RUN / "status.json", dict(stage=stage, at=datetime.now(timezone.utc).isoformat(), **values))


def hot_name(seed):
    return f"Hot_{seed}_s24000"


def hot_models(device):
    verification = read_json(V13 / "verification.json")
    check(verification["verified"] and verification["action"] == "confirmed", "The v13 source is unverified")
    verify_file(V13_FREEZE, verification["files"][str(V13_FREEZE)])
    freeze = read_json(V13_FREEZE)
    check(freeze["chosen"] == "Hot" and freeze["step"] == 24000, "Unexpected v13 anchor recipe")
    students = Students(device)
    models, specs = {}, {}
    for seed in SEEDS:
        spec = freeze["models"][hot_name(seed)]
        path = Path(spec["checkpoint"])
        verify_file(path, spec["checkpoint_sha256"])
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        check(checkpoint["config"]["seed"] == seed and checkpoint["config"]["phase"] == "initialization"
              and checkpoint["step"] == checkpoint["counts"]["Hot"] == 24000,
              f"The frozen Hot checkpoint does not identify seed {seed}")
        model, _ = students.student("G", "physical", seed)
        model.load_state_dict(checkpoint["models"]["Hot"], strict=True)
        models[seed], specs[seed] = model.eval().requires_grad_(False), spec
    return models, specs


def hot_archive(seed, observations):
    return read_forecast(V13 / "predictions/dev" / (hot_name(seed) + ".npz"), observations)
