"""Create the pre-evaluation M0 seal after local Seed-0 training.

This helper only hashes the isolated B2-v2 files. It does not train, score, or
read any panel artifacts.
"""
from pathlib import Path
import argparse
import json
import hashlib

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seal(path=None):
    weight = OUT / "B2-v2-s0-step15000-ema.pt"
    m0 = OUT / "m0_check.json"
    train = OUT / "train_s0.json"
    assert weight.is_file() and m0.is_file() and train.is_file()
    files = [HERE / n for n in ("model.py", "synth_data.py", "losses.py", "train.py",
                                "eval_stage1.py", "verify_stage1.py", "report_stage1.py")]
    files += [m0, train, weight]
    hashes = {p.relative_to(HERE).as_posix(): digest(p) for p in files if p.is_file()}
    report = json.loads(m0.read_text(encoding="utf8"))
    assert report["training"] == 0 and 190000 <= report["parameters"] <= 220000
    info = json.loads(train.read_text(encoding="utf8"))
    assert info["seed"] == 0 and info["steps"] == 15000 and info["endpoint"] == "outZ"
    payload = dict(training=0, endpoint="outZ", strict_single_channel=True,
                   third_specimen_sealed=True, parameters=report["parameters"],
                   weight=weight.name, sha256=hashes, baseline_errors_pp={})
    path = HERE / "M0_SEAL.json" if path is None else Path(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf8")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", type=Path)
    print(seal(p.parse_args().path))

