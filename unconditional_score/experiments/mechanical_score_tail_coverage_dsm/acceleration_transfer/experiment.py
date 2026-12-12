"""Frozen sources, atomic artifacts and reproducible random streams."""

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
TAIL = HERE.parent
PROJECT = HERE.parents[2]
ACQUISITION = TAIL / "single_hit_measured_force_recovery"
READERS = TAIL / "dual_reader_modal_validation"
BASE_LIBRARY = PROJECT / "experiments/mix26_training_repair/DATA"
HISTORY_SRC = HERE.parents[1] / "mechanical_score_tail_and_near_confirm_20261120/src"
OLD_MD = PROJECT / "冻结位移去噪器_单次锤击加速度迁移验证方案.md"
HISTORICAL = TAIL / "adaptive_long_dsm/run01/HISTORICAL_IDS.npz"
PLAN = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
ACQ = json.loads((ACQUISITION / "PROTOCOL.json").read_text(encoding="utf-8"))
FS, N, SCALE_X = int(ACQ["response_hz"]), int(ACQ["length"]), float(ACQ["scale"])
FREQ = np.fft.rfftfreq(N, 1/FS)
BAND = (FREQ >= 10) & (FREQ <= 220)
DOMAINS = ("x", "a")
FAMILIES = tuple(PLAN["family_order"])

for directory in (PROJECT, TAIL, HISTORY_SRC, ACQUISITION, READERS):
    sys.path.insert(0, str(directory))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def read(path):
    return path if isinstance(path, dict) else json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verified(path, expected):
    actual = sha(path)
    require(actual == expected, f"Source or artifact changed: {path} ({actual})")
    return actual


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        write(temporary)
        for delay in (0, .04, .1, .2, .4, .8, 1.6):
            time.sleep(delay)
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if delay == 1.6:
                    raise
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic(path, lambda p: p.write_text(data, encoding="utf-8"))


def write_text(path, data):
    atomic(path, lambda p: p.write_text(data, encoding="utf-8"))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    def write(temp):
        with temp.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, write)


def write_rows(path, rows):
    def write(temp):
        with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
    atomic(path, write)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from (json.loads(row) for row in handle)


def write_npz(path, **entries):
    def write(temp):
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **entries)
    atomic(path, write)


def arrays(path):
    with np.load(path, allow_pickle=False) as package:
        return {key: package[key] for key in package.files}


def rng(stream, *suffix):
    return np.random.default_rng(np.random.SeedSequence([PLAN["root_seed"], PLAN["streams"][stream], *suffix]))


def source_manifest(out):
    from study_common import load_generator
    gen = load_generator()
    train_manifest = read(BASE_LIBRARY / "manifest.json")
    entry = next(r for r in train_manifest["sets"] if r["name"] == "train")
    expected = {OLD_MD: PLAN["plan_sha256"], BASE_LIBRARY/"train.npz": entry["npz_sha256"],
                BASE_LIBRARY/"train.jsonl": entry["metadata_sha256"]}
    expected.update({PROJECT / path: PLAN["checkpoint_sha256"][model]
                     for model, path in PLAN["checkpoint"].items()})
    inherited = (BASE_LIBRARY / "manifest.json", HISTORICAL, Path(gen.__file__),
                 ACQUISITION / "PROTOCOL.json", ACQUISITION / "force_forward.py",
                 HISTORY_SRC / "study_common.py",
                 READERS / "protocol.json", READERS / "readers.py",
                 PROJECT / "experiments/mechanical_score_blind_modal_validation_20261120/src/blind_readout.py",
                 PROJECT / "experiments/mechanical_score_blind_modal_validation_20261120/configs/DESIGN.json",
                 TAIL / "near_pair_observation_support/protocol.json", TAIL / "run_paired.py",
                 TAIL / "protocol.json", TAIL / "paired_increment_supervision/increment_training.py",
                 PROJECT / "experiments/v13_time_context_residual_score/source_bridge.py",
                 PROJECT / "experiments/mix26_training_repair/build_data.py",
                 PROJECT / "experiments/rb_dsm_target_trial_v1/trial_common.py", PROJECT / "train_score.py")
    result = {path.relative_to(PROJECT).as_posix(): verified(path, identity)
              for path, identity in expected.items()}
    result.update({path.relative_to(PROJECT).as_posix(): sha(path) for path in inherited})
    path = out / "SOURCE_MANIFEST.json"
    if path.exists():
        require(read(path) == result, "Source manifest changed")
    else:
        write_json(path, result)
    return gen, entry


def seal(folder, artifacts, **metadata):
    path = folder / "SEAL.json"
    result = dict(**metadata, files={name: sha(folder/name) for name in artifacts}, at=stamp())
    write_json(path, result)
    return result


def check_seal(folder):
    data = read(folder / "SEAL.json")
    for name, identity in data["files"].items():
        verified(folder/name, identity)
    return data


def register(out, stage, **details):
    write_json(out / "STATUS.json", dict(stage=stage, at=stamp(), **details))
    print(stage, details, flush=True)
