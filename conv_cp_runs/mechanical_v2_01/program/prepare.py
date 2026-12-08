"""Prepare disjoint physical parent panels and seal the final observations."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

from v2_support import ACC, BASE_COMMIT, DATA, HIST, N, REPO, ROOT, ROUTE3, RUN, SCALE
from v2_support import key_seed, np, read_json, read_npz, source_hashes, write_json, write_npz


FAMILIES = ("singleton", "separated", "near", "weak")
DENSE = ACC / "dense_modal_pilot/data"
LONG = ACC / "long_tail_paired_pilot/run01/data"


def waveform_key(wave):
    wave = np.asarray(wave, dtype=np.float64)
    peak = wave[np.argmax(abs(wave))]
    if not np.isfinite(wave).all() or peak == 0:
        raise ValueError("Invalid waveform for duplicate scan")
    import hashlib
    return hashlib.sha256(np.rint(wave / peak * 1e6).astype("<i4").tobytes()).hexdigest()


def originals(panel, folder):
    roots = read_json(folder / "parents.json")
    panel.update({row["id"]: row["parent_hash"] for row in roots})


def history_keys(recipe):
    keys = {}
    for name in ("parents", "natural_null"):
        originals(keys, ACC / "run01/Q1" / name)
    keys.update({r["id"]: r["parent_hash"] for r in read_json(LONG / "confirm.json")})
    forward = ACC / "long_tail_paired_pilot/pole_support_validation/forward_time/run/new/data/confirm.json"
    keys.update({r["id"]: r["parent_hash"] for r in read_json(forward)})
    keys.update({r["parent"]: r["geometry_sha256"] for r in read_json(DENSE / "confirm_parents.json")})
    return {
        panel: {keys[r["parent"]] for r in recipe["records"][panel]}
        for panel in ("q1", "dense", "latest")
    }


def item(clean, parent, group, branch, source, fd, alpha, impulse, residues=None):
    fd, alpha = np.asarray(fd), np.asarray(alpha)
    clean = np.asarray(clean, dtype=np.float32)
    if len(fd) == 0 or clean.shape != (N,) or not np.isfinite(clean).all() or not len(parent) == 64:
        raise ValueError(f"Invalid parent {parent}")
    return dict(clean=clean, parent=str(parent), group=str(group), branch=str(branch), source=source,
                fd=np.pad(fd, (0, 10-len(fd))), alpha=np.pad(alpha, (0, 10-len(fd))),
                residues=np.pad(np.zeros_like(fd) if residues is None else residues, (0, 10-len(fd))),
                impulse=float(impulse), n_modes=len(fd))


def dense_rows(archive, source="dense"):
    data = read_npz(archive)
    result = []
    for i, n in enumerate(data["n_modes"]):
        result.append(item(data["x"][i], data["geometry_sha256"][i], data["group"][i],
                           data["branch"][i], source, data["fd"][i, :n], data["alpha"][i, :n],
                           data["impulse"][i], data["residues"][i, :n]))
    return result


def long_rows(archive):
    data = read_npz(archive)
    result = []
    for i, n in enumerate(data["modes"]):
        row = item(data["x"][i], data["parent_hash"][i], data["group"][i], data["branch"][i],
                   "longtail", data["fd"][i, :n], data["alpha"][i, :n], data["effective_impulse"][i])
        if not np.isclose(np.sqrt(np.mean(row["clean"].astype(float)**2) / 10), data["nominal_sigma_10db"][i],
                          rtol=3e-6):
            raise ValueError("Long-tail waveform and noise scale disagree")
        result.append(row)
    return result


def regular_rows(panel, name, count, offset):
    from signals import quotas

    eligible = read_json(ACC / "run01/ELIGIBILITY.json")
    source, parents = panel.make_rows(
        DATA / "generated" / name, "dev", quotas(eligible, {family: count for family in FAMILIES}),
        training=True, offset=offset,
    )
    if Counter(row["family"] for row in parents) != dict.fromkeys(FAMILIES, count):
        raise ValueError(f"Incomplete regular families for {name}")
    result = []
    for clean, parent in zip(source["clean"], parents, strict=True):
        residue = parent["engine_output_gain"] * np.asarray(parent["beta"]) * np.asarray(parent["gamma"])
        result.append(item(clean.astype(float) / SCALE, parent["parent_hash"], parent["family"],
                           parent["branch"], "regular", parent["fd_hz"], parent["decay"],
                           parent["effective_impulse"], residue))
    return result


def new_dense(known):
    import importlib.util

    src = ACC / "dense_modal_pilot/data.py"
    spec = importlib.util.spec_from_file_location("original_dense_gen", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = DATA / "generated" / "blind_dense"
    if not (out / "manifest.json").exists():
        module.SPLITS = {"conv_cp_blind": (32, 32, 24)}
        module.SEEDS = {"conv_cp_blind": 120265397}
        original_history = module.history

        def history_with_current_splits():
            used, files = original_history()
            return used | known, files

        module.history = history_with_current_splits
        module.generate(out)
    return dense_rows(out / "conv_cp_blind.npz", "dense_blind")


def save_parents(name, rows):
    if len({row["parent"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate parent within {name}")
    arrays = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    write_npz(DATA / f"{name}_parents.npz", **arrays)
    return arrays


def observations(name, rows, snrs, replicas=1, blind=False):
    base = {k: [] for k in ("id", "raw", "clean", "sigma", "snr", "rep", "parent", "group",
                           "source", "branch", "fd", "alpha", "residues", "impulse", "n_modes")}
    for row in rows:
        clean = row["clean"]
        rms = np.sqrt(np.mean(clean.astype(float)**2))
        for db in snrs:
            sd = np.float32(rms * 10**(-db/20))
            for rep in range(replicas):
                rng = np.random.default_rng(key_seed(2026120517, name, row["parent"], db, rep))
                raw = clean + sd * rng.standard_normal(N, dtype=np.float32)
                record = {**row, "raw": raw, "sigma": sd, "snr": db, "rep": rep,
                          "id": f"{name}/{row['parent']}/{db}/{rep}"}
                for k in base:
                    base[k].append(record[k])
    arrays = {key: np.asarray(items) for key, items in base.items()}
    if blind:
        write_npz(DATA / f"{name}.npz", **{key: arrays[key] for key in ("id", "raw", "sigma")})
        write_npz(DATA / f"{name}_truth.npz", **{key: arr for key, arr in arrays.items() if key != "raw"})
    else:
        write_npz(DATA / f"{name}.npz", **arrays)
    return len(arrays["id"])


def main():
    sys.path.insert(0, str(ACC))
    from experiment import BASE_LIBRARY
    from signals import Panels, PhysicalResponse
    from study_common import load_generator

    DATA.mkdir(parents=True, exist_ok=True)
    if (RUN / "data_seal.json").is_file():
        raise FileExistsError("Data is already sealed")
    entry = next(r for r in read_json(BASE_LIBRARY / "manifest.json")["sets"] if r["name"] == "train")
    if read_json(ACC / "run01/scale/SCALE.json")["a"] != SCALE:
        raise ValueError("Original acceleration scale changed")
    recipe = read_json(ROUTE3 / "recipes/frozen_inputs.json")
    if recipe["scale"] != SCALE:
        raise ValueError("Replay scale changed")
    history = history_keys(recipe)
    gen = load_generator()
    panel = Panels(PhysicalResponse(), gen, entry)
    training = dense_rows(DENSE / "train.npz") + long_rows(LONG / "train.npz")
    calibration = dense_rows(DENSE / "dev.npz") + long_rows(LONG / "tune.npz")
    panel.used.update(set().union(*history.values(), {r["parent"] for r in training + calibration}))
    splits = {}
    for name, count, offset, source in (
        ("train", 256, 51001, training), ("train_extra", 128, 51002, []),
        ("dev", 64, 51003, calibration), ("verify", 32, 51004, []),
        ("blind_regular", 96, 51005, []),
    ):
        splits[name] = regular_rows(panel, name, count, offset) + source
        print(name, Counter(row["group"] for row in splits[name]), flush=True)
    splits["blind_dense"] = new_dense(set().union(*history.values(), panel.used))

    parents = {name: {r["parent"] for r in rows} for name, rows in splits.items()}
    signatures = {name: {waveform_key(r["clean"]) for r in rows} for name, rows in splits.items()}
    for panel_name in ("q1", "dense", "latest"):
        parents[panel_name] = history[panel_name]
        _, index = np.unique([r["parent"] for r in recipe["records"][panel_name]], return_index=True)
        clean = read_npz(HIST / f"{panel_name}.npz")["clean"]
        signatures[panel_name] = {waveform_key(clean[i]) for i in index}
    intersections = {}
    for left, right in combinations(parents, 2):
        overlap = [len(parents[left] & parents[right]), len(signatures[left] & signatures[right])]
        intersections[f"{left}/{right}"] = overlap
        if any(overlap) and (left in splits or right in splits):
            raise ValueError(f"Parent/normalized waveform overlap {left}/{right}: {overlap}")

    counts = {}
    for name, rows in splits.items():
        blind = name.startswith("blind")
        if not blind:
            save_parents(name, rows)
        snrs = (0, 5, 10, 20, 25) if name in ("dev", "verify") else (5, 10, 20)
        counts[name] = {"parents": len(rows), "observations": observations(name, rows, snrs, 2 if blind else 1, blind),
                        "groups": dict(Counter(r["group"] for r in rows)), "snrs": snrs}
    write_json(RUN / "data_seal.json", {
        "design": {
            "scale": SCALE, "base_commit": BASE_COMMIT, "panel_seed_root": 2026120517,
            "prefix_limit_db": -1.0, "false_peak_limit": 0.03, "b0_noninferiority": -0.05,
            "bootstrap_seed": 2026120531, "bootstrap_samples": 2000, "seeds": [17, 29, 43],
            "smoke_updates": 300, "screen_updates": 3000, "final_updates": 12000,
        },
        "counts": counts, "parent_and_normalized_clean_intersections": intersections,
        "data": source_hashes(DATA.glob("*.npz")),
        "sources": source_hashes([
            ROOT / "Conv-CP-1D_完整训练与分支调整方案_v2.md", Path(__file__),
            ACC / "signals.py", ACC / "dense_modal_pilot/data.py",
            DENSE / "train.npz", DENSE / "dev.npz", LONG / "train.npz", LONG / "tune.npz",
            ROUTE3 / "recipes/frozen_inputs.json", *sorted((REPO / "conv_cp_1d").glob("*.py")),
        ]),
    })
    print("data sealed", counts, flush=True)


if __name__ == "__main__":
    main()
