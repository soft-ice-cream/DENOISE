"""Immutable inputs and output locations for the v3 experiment."""

from functools import lru_cache
from pathlib import Path
import sys


PROGRAM = Path(__file__).resolve().parent
RUN = PROGRAM.parent
ROOT = RUN.parents[1]
V2 = RUN.with_name("mechanical_v2_01")
DATA = RUN / "data"
sys.path.append(str(V2 / "program"))

from v2_support import (
    ACC, BASE_COMMIT, CUT, FS, N, PORTABLE, REPO, ROUTE3, SCALE,
    key_seed, np, read_json, read_npz, sha_file, source_hashes, write_json, write_npz,
)


PLAN = ROOT / "Conv-CP-1D_近频模态四组对照实验方案_v3.md"
DATA_SEAL = RUN / "data_seal.json"
FREEZE = RUN / "freeze.json"
ARMS = ("A", "B", "C", "D")
SEEDS = (17, 29, 43)
GROUPS = ((16, 16), (48, 16), (128, 16))
LOCAL = (1,) * 48
LONG = LOCAL[:32] + (1, 4) * 8
LEVELS = (5, 10, 20)
REPLICAS = 2
DATA_SEED = 2026120503
BOOT_SEED = 2026120519
BOOT_SAMPLES = 10000
DEV_COUNTS = dict(near=192, singleton=128, separated=128, weak=64)
CONFIRM_COUNTS = dict(near=1024, singleton=1536, separated=3072, weak=256)
CONFIRM_SHARDS = 8
FAMILIES = tuple(DEV_COUNTS)
V2_EXPECTED = "fc35cbcc3daca01aa1504ccc35ab5408a8dfe4c815f25b24dbbe519244d7835e"
V2_TRAIN_HASH = "6906fb49f189870da202801afe0f37af13314d801c8b23891de58147c46b4cbe"
CAL_IDS_HASH = "7ab14eeb9372690ecad00235f6d43fa18012b7fd43114d8a28ecdb11b1e13c46"
CAL_FACTOR = 0.153300350093728
MARGINS = dict(near=-.05, singleton=.03, separated=.03, prefix=-1., gain=.03)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def arm_dilation(arm):
    return LONG if arm in ("C", "D") else LOCAL


def checkpoint_file(arm, seed, step=12000):
    return RUN / "training" / f"{arm}_{seed}" / f"step_{step:05d}.pt"


@lru_cache(maxsize=64)
def verify_file(path, digest):
    check(sha_file(path) == digest, f"File digest changed: {path}")


def verify_sources(entries):
    for file, digest in entries.items():
        verify_file(Path(file), digest)


def b0_assets():
    sys.path.append(str(ACC))
    from experiment import PLAN as acceleration_plan, PROJECT
    source = PROJECT / acceleration_plan["checkpoint"]["B0"]
    verify_file(source, acceleration_plan["checkpoint_sha256"]["B0"])
    return source, list(acceleration_plan["sigma_limits"])


def reader_sources():
    modal = PORTABLE / "direct_frf_modal"
    diagnostics = modal.parents[3] / "diagnostics" / "pure_v2_modal_identification"
    return [
        V2 / "program" / "v2_score.py",
        modal / "solver.py",
        modal / "run_fits.py",
        modal / "inputs.py",
        diagnostics / "modal.py",
        PORTABLE / "all_mode_review" / "reconstruction.py",
        PORTABLE / "run01" / "ACQUISITION.npz",
    ]


def write_csv(path, records):
    from v2_score import write_csv as writer
    writer(path, records)
