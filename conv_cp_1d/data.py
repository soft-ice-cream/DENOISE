"""Validated waveform archives and deterministic development data."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def id_fingerprint(ids: np.ndarray) -> str:
    return sha256(json.dumps(ids.tolist(), ensure_ascii=False).encode("utf-8")).hexdigest()


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _strings(values: np.ndarray, key: str) -> np.ndarray:
    if values.ndim != 1 or values.dtype.kind not in ("S", "U"):
        raise ValueError(f"{key} must be a one-dimensional string array, got {values.shape}/{values.dtype}")
    result = np.char.decode(values, "utf-8") if values.dtype.kind == "S" else values
    if any(not value or "\n" in value or "\r" in value for value in result):
        raise ValueError(f"{key} contains an empty value or a line break")
    return result


def unique_ids(values: np.ndarray, key: str = "id") -> np.ndarray:
    ids = _strings(values, key)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{key} contains duplicate IDs")
    return ids


def _real(values: np.ndarray, key: str) -> np.ndarray:
    if values.dtype.kind not in "fiu":
        raise ValueError(f"{key} must be real numeric, got {values.dtype}")
    result = values.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{key} contains nonfinite values")
    return result


def _require(archive, keys) -> None:
    missing = set(keys) - set(archive.files)
    if missing:
        raise ValueError(f"missing NPZ keys {sorted(missing)}")


@dataclass(frozen=True)
class Observations:
    ids: np.ndarray
    raw: np.ndarray
    sigma: np.ndarray

    def take(self, indices: list[int]):
        return Observations(self.ids[indices], self.raw[indices], self.sigma[indices])


@dataclass(frozen=True)
class Truth:
    ids: np.ndarray
    clean: np.ndarray
    parent: np.ndarray | None = None
    group: np.ndarray | None = None
    snr: np.ndarray | None = None


def load_observations(path: Path, ids_file: Path | None = None, limit: int | None = None) -> Observations:
    with np.load(path, allow_pickle=False) as archive:
        _require(archive, ("id", "raw", "sigma"))
        ids = unique_ids(archive["id"])
        raw = _real(archive["raw"], "raw")
        sigma = _real(archive["sigma"], "sigma")
    if raw.ndim != 2 or not raw.size or raw.shape[0] != len(ids):
        raise ValueError(f"raw must have a nonempty shape [len(id),N], got {raw.shape} for {len(ids)} IDs")
    if sigma.shape != ids.shape or (sigma <= 0).any():
        raise ValueError(f"sigma must have shape {ids.shape} and be positive, got {sigma.shape}")
    observations = Observations(ids, raw, sigma)
    if ids_file is None and limit is None:
        return observations
    requested = ids
    if ids_file is not None:
        requested = unique_ids(np.array(ids_file.read_text(encoding="utf-8-sig").splitlines(), dtype=str), "--ids")
        if not len(requested):
            raise ValueError(f"ID list is empty: {ids_file}")
    index = {record_id: i for i, record_id in enumerate(ids)}
    missing = [record_id for record_id in requested if record_id not in index]
    if missing:
        raise ValueError(f"{len(missing)} IDs absent from {path}: {missing[:5]}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    return observations.take([index[record_id] for record_id in requested[:limit]])


def load_truth(path: Path, observations: Observations) -> Truth:
    with np.load(path, allow_pickle=False) as archive:
        _require(archive, ("id", "clean"))
        ids = unique_ids(archive["id"])
        clean = _real(archive["clean"], "clean")
        if clean.shape != (len(ids), observations.raw.shape[1]):
            raise ValueError(f"clean shape {clean.shape} is incompatible with IDs and observations")
        metadata = {}
        for key in ("parent", "group", "snr"):
            if key in archive:
                values = _real(archive[key], key) if key == "snr" else _strings(archive[key], key)
                if values.shape != ids.shape:
                    raise ValueError(f"{key} shape {values.shape} differs from id shape {ids.shape}")
                metadata[key] = values
    index = {record_id: i for i, record_id in enumerate(ids)}
    try:
        order = [index[record_id] for record_id in observations.ids]
    except KeyError as error:
        raise ValueError(f"clean archive is missing ID {error.args[0]!r}") from error
    return Truth(observations.ids, clean[order], **{key: values[order] for key, values in metadata.items()})


def check_splits(train: Truth, validation: Truth) -> None:
    for key in ("ids", "parent"):
        first, second = getattr(train, key), getattr(validation, key)
        if first is not None and second is not None:
            overlap = sorted(set(first).intersection(second))
            if overlap:
                raise ValueError(f"training and validation {key} overlap: {overlap[:5]}")
    train_waves = {sha256(wave.tobytes()).digest() for wave in train.clean}
    for record_id, wave in zip(validation.ids, validation.clean, strict=True):
        if sha256(wave.tobytes()).digest() in train_waves:
            raise ValueError(f"validation clean signal {record_id!r} also appears in training")


def _fixture_signal(group: str, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    baseline = rng.uniform(0.12, 0.32)
    amplitude = rng.uniform(0.6, 1.2)
    if group == "step":
        start, end = rng.uniform(0.15, 0.38), rng.uniform(0.6, 0.85)
        wave = np.where(t < start, -0.2, np.where(t < end, 1.0, 0.45))
    elif group == "chirp":
        phase = rng.uniform(2, 5) * t + rng.uniform(8, 21) * t**2
        wave = np.sin(2 * np.pi * phase)
    else:
        local_t = np.maximum(t - rng.uniform(0.035, 0.12), 0)
        oscillation = np.cos(2 * np.pi * rng.uniform(12, 24) * local_t)
        wave = np.where(local_t > 0, oscillation * np.exp(-rng.uniform(4, 9) * local_t), 0)
    return baseline + amplitude * wave


def make_fixture(out: Path, seed: int = 0, n: int = 256) -> None:
    if n < 2:
        raise ValueError(f"fixture length must be at least 2, got {n}")
    split_seeds = np.random.SeedSequence(seed).spawn(3)
    out.mkdir(parents=True)
    t = np.arange(n) / n
    groups = ("step", "chirp", "decay")
    for (split, count), split_seed in zip((("train", 8), ("val", 2), ("test", 2)), split_seeds, strict=True):
        fields: dict[str, list] = {key: [] for key in ("id", "parent", "group", "raw", "clean", "sigma")}
        seeds = split_seed.spawn(count * len(groups))
        for index, record_seed in enumerate(seeds):
            group = groups[index // count]
            rng = np.random.default_rng(record_seed)
            clean = _fixture_signal(group, t, rng)
            sigma = rng.uniform(0.16, 0.38)
            parent = f"fixture-{split}-{group}-{index % count:02d}"
            for key, value in (
                ("id", parent + "-0"), ("parent", parent), ("group", group),
                ("raw", clean + sigma * rng.standard_normal(n)), ("clean", clean), ("sigma", sigma),
            ):
                fields[key].append(value)
        np.savez_compressed(out / f"{split}.npz", **{key: np.asarray(values) for key, values in fields.items()})
    write_json(out / "fixture.json", {"panel": "fixture", "seed": seed, "length": n, "counts": {"train": 24, "val": 6, "test": 6}})
