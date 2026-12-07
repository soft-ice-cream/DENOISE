"""Generate independent, paired synthetic vibration benchmarks and seal each split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FS = 512
N = 2048
CLASSES = ("S1", "S2", "S3", "S4")
SNRS = (5, 10, 20)
REPLICAS = 2
SEED = 20261207
SIGMAS = 10.0 ** (-np.asarray(SNRS) / 20)
TIME = np.arange(N) / FS
SCHEMA = 1


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def gaps(rng, count, low, high, minimum):
    return np.sort(rng.uniform(low, high - (count - 1) * minimum, count)) + minimum * np.arange(count)


def make_parent(category, rng):
    if category == "S1":
        count = rng.integers(3, 7)
        f = gaps(rng, count, 15, 200, 15)
        cosines = np.cos(2 * np.pi * f[:, None] * TIME + rng.uniform(0, 2 * np.pi, (count, 1)))
        s = rng.uniform(0.35, 1.0, count) @ cosines
        meta = {"frequencies_hz": f.tolist()}
    elif category == "S2":
        count = rng.integers(4, 9)
        jumps = gaps(rng, count, 96, N - 96, 96).astype(int)
        levels = [rng.uniform(-2, 2)]
        for _ in jumps:
            choices = rng.uniform(-2, 2, 32)
            levels.append(choices[np.argmax(abs(choices - levels[-1]) >= 0.45)]
                          if np.any(abs(choices - levels[-1]) >= 0.45)
                          else (-2.0 if levels[-1] > 0 else 2.0))
        s = np.empty(N)
        for level, start, stop in zip(levels, np.r_[0, jumps], np.r_[jumps, N]):
            slope = rng.uniform(-0.12, 0.12) if rng.random() < 0.5 else 0.0
            s[start:stop] = np.linspace(level, level + slope, stop - start, endpoint=False)
        meta = {"jump_samples": jumps.tolist()}
    elif category == "S3":
        count = rng.integers(3, 6)
        onsets = gaps(rng, count, 100, N - 160, 160).astype(int)
        tau = rng.uniform(0.015, 0.04, count)
        freq = rng.uniform(25, 165, count)
        amplitude = rng.uniform(0.65, 1.45, count) * rng.choice([-1, 1], count)
        s = np.zeros(N)
        for start, decay, f, a in zip(onsets, tau, freq, amplitude):
            t = TIME[:N - start]
            s[start:] += a * np.exp(-t / decay) * np.cos(2 * np.pi * f * t)
        meta = {"impact_samples": onsets.tolist(), "tau_s": tau.tolist()}
    else:
        count = rng.integers(2, 5)
        close = rng.uniform(45, 130)
        freq = [close, close + rng.uniform(1, 4)]
        while len(freq) < count:
            candidate = rng.uniform(18, 200)
            if min(abs(candidate - np.asarray(freq))) >= 12:
                freq.append(candidate)
        weak = 1 if count == 2 else 2
        amplitude = rng.uniform(0.55, 1.0, count)
        amplitude[0] = 1.0
        amplitude[weak] = rng.uniform(0.15, 0.30)
        start = int(rng.integers(34, 38))
        t = TIME[:N - start]
        tau = rng.uniform(0.30, 1.15, count)
        phase = rng.uniform(-np.pi, np.pi, count)
        modes = np.exp(-t / tau[:, None]) * np.cos(2 * np.pi * np.asarray(freq)[:, None] * t + phase[:, None])
        s = np.zeros(N)
        s[start:] = amplitude @ modes
        s[start:start + 4] += rng.uniform(2.5, 4.5) * np.array([1.0, -0.55, 0.24, -0.08])
        meta = {"onset_sample": start, "frequencies_hz": freq, "tau_s": tau.tolist(),
                "close_pair_indices": [0, 1], "weak_index": weak,
                "relative_modal_amplitudes": amplitude.tolist()}
    return s / np.sqrt(np.mean(s * s)), meta


def generate_split(split, count, seed):
    split_key = ("dev", "test").index(split)
    clean = np.empty((len(CLASSES), count, N))
    observed = np.empty((len(CLASSES), len(SNRS), count, REPLICAS, N))
    metadata = []
    for ci, category in enumerate(CLASSES):
        records = []
        for parent in range(count):
            spawn_key = (split_key, ci, parent)
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(*spawn_key, 0)))
            s, meta = make_parent(category, rng)
            clean[ci, parent] = s
            records.append({"parent_id": f"{split}-{category}-{parent:04d}", **meta})
            for si, sigma in enumerate(SIGMAS):
                for replica in range(REPLICAS):
                    noise_seed = np.random.SeedSequence(seed, spawn_key=(*spawn_key, 1, si, replica))
                    noise = np.random.default_rng(noise_seed).standard_normal(N)
                    observed[ci, si, parent, replica] = s + sigma * noise
        metadata.append(records)
    return {"clean": clean, "observed": observed, "metadata_json": np.asarray(json.dumps(metadata))}


def seal_split(folder, split, count, seed):
    path = folder / f"{split}.npz"
    np.savez_compressed(path, **generate_split(split, count, seed))
    write_json(folder / f"{split}.json", {
        "schema": SCHEMA, "split": split, "seed": seed, "parents_per_class": count,
        "sample_rate_hz": FS, "samples": N, "classes": CLASSES, "snrs_db": SNRS,
        "replicas": REPLICAS, "sha256": sha256(path),
    })


def load_split(folder, split):
    path = folder / f"{split}.npz"
    info = json.loads((folder / f"{split}.json").read_text(encoding="utf-8"))
    protocol = (info["schema"], info["split"], info["sample_rate_hz"], info["samples"],
                tuple(info["classes"]), tuple(info["snrs_db"]), info["replicas"])
    if protocol != (SCHEMA, split, FS, N, CLASSES, SNRS, REPLICAS) or sha256(path) != info["sha256"]:
        raise ValueError(f"{split}: protocol or SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        clean, observed = data["clean"], data["observed"]
        metadata = json.loads(data["metadata_json"].item())
    count = info["parents_per_class"]
    if clean.shape != (len(CLASSES), count, N) or observed.shape != (len(CLASSES), len(SNRS), count, REPLICAS, N):
        raise ValueError(f"{split}: unexpected data shapes")
    for category, records in zip(CLASSES, metadata, strict=True):
        expected = [f"{split}-{category}-{parent:04d}" for parent in range(count)]
        if [record["parent_id"] for record in records] != expected:
            raise ValueError(f"{split}: unexpected parent IDs")
    return clean, observed, metadata, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dev-parents", type=int, default=64)
    parser.add_argument("--test-parents", type=int, default=200)
    args = parser.parse_args()
    if min(args.dev_parents, args.test_parents) < 1 or args.seed < 0:
        parser.error("Parent counts must be positive and the seed must be nonnegative.")
    args.out.mkdir(parents=True, exist_ok=False)
    seal_split(args.out, "dev", args.dev_parents, args.seed)
    seal_split(args.out, "test", args.test_parents, args.seed)


if __name__ == "__main__":
    main()
