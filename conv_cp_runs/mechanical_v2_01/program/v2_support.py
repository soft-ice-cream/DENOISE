"""Paths, provenance and atomic writes for the Conv-CP-1D v2 experiment."""

import hashlib
import json
import os
from pathlib import Path
import sys


for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
# Required by Torch's deterministic CuBLAS attention and matrix multiplications.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PROGRAM = Path(__file__).resolve().parent
RUN = PROGRAM.parent
ROOT = RUN.parents[1]
REPO = ROOT.parents[1] / "DENOISE-work"
ROUTE3 = ROOT / "route3_test_code"
ACC_REL = Path("experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer")
ACC = ROOT / "unconditional_score" / ACC_REL
ARCHIVE = ACC / "route3_lse_sub_evaluation"
PORTABLE = ROUTE3 / "unconditional_score" / ACC_REL
HIST = RUN / "historical"
DATA = RUN / "data"
SCALE = 69332.40595134764
FS, N, CUT = 512, 2048, 38
BASE_COMMIT = "4f6cb4d84635c2d3d5f7e8b67c9e6886055e666e"

sys.path.insert(0, str(REPO))

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def key_seed(*tokens):
    payload = json.dumps(tokens, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def source_hashes(files):
    return {str(Path(file).resolve()): sha_file(file) for file in files}
