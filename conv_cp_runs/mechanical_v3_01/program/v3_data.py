"""Generate independent physical parents and write separate confirmation inputs and truth."""

import argparse
from collections import Counter
from itertools import combinations
from time import perf_counter
import sys

from v3_common import (
    ACC, BASE_COMMIT, CONFIRM_COUNTS, CONFIRM_SHARDS, DATA, DATA_SEAL, DATA_SEED,
    DEV_COUNTS, FAMILIES, FREEZE, LEVELS, N, PLAN, REPLICAS, ROUTE3, SCALE, V2,
    V2_EXPECTED, V2_TRAIN_HASH, b0_assets, check, key_seed, np, read_json, read_npz,
    reader_sources, sha_file, source_hashes, verify_file, write_json, write_npz,
)
from prepare import history_keys, item, waveform_key


def clean_keys(clean):
    return {waveform_key(wave) for wave in clean}


def existing_keys():
    result = {}
    for name in ("train", "train_extra", "dev", "verify", "blind_regular", "blind_dense"):
        suffix = "_truth" if name.startswith("blind") else "_parents"
        archive = DATA.parent.parent / V2.name / "data" / f"{name}{suffix}.npz"
        with np.load(archive, allow_pickle=False) as panel:
            parent, indices = np.unique(panel["parent"], return_index=True)
            result[f"v2_{name}"] = set(parent.tolist()), clean_keys(panel["clean"][indices])
    recipe = read_json(ROUTE3 / "recipes" / "frozen_inputs.json")
    for name, geometry in history_keys(recipe).items():
        _, indices = np.unique([r["parent"] for r in recipe["records"][name]], return_index=True)
        with np.load(V2 / "historical" / f"{name}.npz", allow_pickle=False) as panel:
            result[f"historical_{name}"] = geometry, clean_keys(panel["clean"][indices])
    with np.load(V2 / "data" / "generic8_v2.npz", allow_pickle=False) as panel:
        result["v2_generic8"] = set(), clean_keys(panel["clean"])
    return result


def save_panel(name, parents, split):
    n = len(parents) * len(LEVELS) * REPLICAS
    clean = np.stack([p["clean"] for p in parents])
    rms = np.sqrt(np.mean(clean.astype(np.float64)**2, axis=1))
    check(np.isfinite(rms).all() and (rms > 0).all(), "Invalid clean RMS")
    wave = np.empty((n, N), dtype=np.float32)
    ids = []
    sigma, levels, replicas, parent_index = [], [], [], []
    for i, row in enumerate(parents):
        parent = row["parent"]
        for snr in LEVELS:
            noise_sd = np.float32(rms[i] * 10**(-snr/20))
            for rep in range(REPLICAS):
                rng = np.random.default_rng(key_seed(DATA_SEED, "v3-noise", split, name, parent, snr, rep))
                wave[len(ids)] = clean[i] + noise_sd * rng.standard_normal(N, dtype=np.float32)
                ids.append(f"v3/{split}/{parent}/{snr}/{rep}")
                parent_index.append(i)
                sigma.append(noise_sd)
                levels.append(snr)
                replicas.append(rep)
    obs = dict(id=np.asarray(ids), raw=wave, sigma=np.asarray(sigma, dtype=np.float32))
    truth = {key: np.asarray([p[key] for p in parents])[parent_index] for key in parents[0]}
    truth.update(id=obs["id"], sigma=obs["sigma"], snr=np.array(levels), rep=np.array(replicas))
    obs_path, truth_path = DATA / f"{name}_observed.npz", DATA / f"{name}_truth.npz"
    write_npz(obs_path, **obs)
    write_npz(truth_path, **truth)
    return obs_path, truth_path, n


def summarize_parents(rows):
    near_gap = [abs(np.diff(p["fd"][:2])[0]) for p in rows if p["group"] == "near"]
    check(near_gap and min(near_gap) >= 1 and max(near_gap) <= 4, "Invalid near gap")
    return {
        "parents": len(rows),
        "families": dict(Counter(p["group"] for p in rows)),
        "by_branch": {group: dict(Counter(p["branch"] for p in rows if p["group"] == group))
                      for group in FAMILIES},
        "near_gap_counts": [int(v) for v in np.histogram(near_gap, (1, 2, 3, 4))[0]],
    }


def prepare():
    if DATA_SEAL.is_file():
        seal = read_json(DATA_SEAL)
        for shard in seal["panels"].values():
            for key in ("observed", "truth"):
                verify_file(DATA / shard[key]["file"], shard[key]["sha256"])
        print("Existing v3 data seal verified", flush=True)
        return

    start = perf_counter()
    sys.path.append(str(ACC))
    from experiment import BASE_LIBRARY
    from signals import Panels, PhysicalResponse, quotas
    from study_common import load_generator

    verify_file(V2 / "data" / "train.npz", V2_TRAIN_HASH)
    verify_file(V2 / "release" / "checkpoint.pt", V2_EXPECTED)
    check(read_json(ACC / "run01" / "scale" / "SCALE.json")["a"] == SCALE, "Scale changed")
    known = existing_keys()
    entry = next(r for r in read_json(BASE_LIBRARY / "manifest.json")["sets"] if r["name"] == "train")
    panel = Panels(PhysicalResponse(), load_generator(), entry)
    panel.used.update(set().union(*(p for p, _ in known.values())))
    eligibility_path = ACC / "run01" / "ELIGIBILITY.json"
    eligible = read_json(eligibility_path)
    split_plan = [("dev", "dev", DEV_COUNTS)] + [
        (f"confirm_{i:02d}", "confirm", {f: n // CONFIRM_SHARDS for f, n in CONFIRM_COUNTS.items()})
        for i in range(CONFIRM_SHARDS)
    ]
    offsets = {name: (key_seed(DATA_SEED, "v3-parent", split, name) % (2**31 - 60001)) + 60001
               for name, split, _ in split_plan}
    check(len(set(offsets.values())) == len(offsets), "Seed offsets collided")
    receipt = {}
    for name, split, counts in split_plan:
        quota = quotas(eligible, counts)
        folder = DATA / "generated" / name
        source, parents = panel.make_rows(folder, "dev", quota, training=True, offset=offsets[name])
        rows = []
        for wave, p in zip(source["clean"], parents, strict=True):
            residues = p["engine_output_gain"] * np.asarray(p["beta"]) * np.asarray(p["gamma"])
            rows.append(item(wave.astype(float) / SCALE, p["parent_hash"], p["family"], p["branch"],
                             "regular", p["fd_hz"], p["decay"], p["effective_impulse"], residues))
        got = Counter((r["group"], r["branch"]) for r in rows)
        expected = {(family, branch): count for branch, q in zip(("local", "global"), quota, strict=True)
                    for family, count in q.items()}
        check(got == Counter(expected), f"Generated quotas differ in {name}: {got}, expected {expected}")
        geometry = {p["parent"] for p in rows}
        signatures = clean_keys([p["clean"] for p in rows])
        check(len(geometry) == len(signatures) == len(rows), f"Repeated parent or waveform in {name}")
        known[name] = geometry, signatures
        for other, (geometry_other, signals_other) in known.items():
            if other != name:
                check(not (geometry & geometry_other or signatures & signals_other),
                      f"Parent or waveform intersection: {name} and {other}")
        obs, truth, n = save_panel(name, rows, split)
        receipt[name] = {
            **summarize_parents(rows), "split": split, "offset": offsets[name],
            "observations": n, "modal_at_10": 2 * len(rows),
            "observed": {"file": obs.name, "sha256": sha_file(obs)},
            "truth": {"file": truth.name, "sha256": sha_file(truth)},
            "generator_seal_sha256": sha_file(folder / "SEAL.json"),
        }
        print("Sealed shard", name, receipt[name]["families"], n, "seconds", round(perf_counter()-start, 1),
              flush=True)
    intersection = {f"{a}/{b}": [len(known[a][i] & known[b][i]) for i in (0, 1)]
                    for a, b in combinations(known, 2) if a in receipt or b in receipt}
    check(all(not any(v) for v in intersection.values()), "Split overlap")
    totals = {
        split: {
            "parents": sum(p["parents"] for p in receipt.values() if p["split"] == split),
            "observations": sum(p["observations"] for p in receipt.values() if p["split"] == split),
        } for split in ("dev", "confirm")
    }
    check(totals == {"dev": {"parents": 512, "observations": 3072},
                     "confirm": {"parents": 5888, "observations": 35328}}, f"Wrong totals: {totals}")
    b0, sigma_limits = b0_assets()
    write_json(DATA_SEAL, {
        "protocol_sha256": sha_file(PLAN), "root_seed": DATA_SEED, "snrs": LEVELS,
        "replicas": REPLICAS, "reference_commit": BASE_COMMIT, "training_sha256": V2_TRAIN_HASH,
        "scale": SCALE, "b0_checkpoint": str(b0), "b0_checkpoint_sha256": sha_file(b0),
        "b0_sigma_limits": sigma_limits, "panels": receipt, "totals": totals,
        "parent_and_normalized_clean_intersections": intersection,
        "sources": source_hashes([PLAN, ACC / "signals.py", ACC / "experiment.py", eligibility_path,
                                  V2 / "data_seal.json", *reader_sources()]),
        "seconds": perf_counter()-start,
    })


def panel_names(split):
    return tuple(name for name, row in read_json(DATA_SEAL)["panels"].items() if row["split"] == split)


def load_shard(name, truth=False):
    if name.startswith("confirm") and not FREEZE.is_file():
        raise RuntimeError("Confirmation is available after candidate freeze")
    seal = read_json(DATA_SEAL)
    row = seal["panels"][name]
    obs_path = DATA / row["observed"]["file"]
    verify_file(obs_path, row["observed"]["sha256"])
    obs = read_npz(obs_path)
    check(len(obs["id"]) == len(set(obs["id"].tolist())) == row["observations"], f"Bad IDs in {name}")
    check(obs["raw"].shape == (row["observations"], N) and np.isfinite(obs["raw"]).all()
          and np.isfinite(obs["sigma"]).all() and (obs["sigma"] > 0).all(), f"Bad observations in {name}")
    if not truth:
        return obs
    if name.startswith("confirm"):
        barrier = FREEZE.parent / "prediction_barrier.json"
        check(barrier.is_file() and read_json(barrier)["freeze_sha256"] == sha_file(FREEZE),
              "All confirmation predictions must be saved before scoring")
    truth_path = DATA / row["truth"]["file"]
    verify_file(truth_path, row["truth"]["sha256"])
    target = read_npz(truth_path)
    check(np.array_equal(obs["id"], target["id"]) and np.array_equal(obs["sigma"], target["sigma"]),
          f"Truth/observation alignment failed for {name}")
    return {**obs, **target}


def metadata(name, data):
    return [
        dict(id=str(sample), panel=name, parent=str(parent), rep=int(rep), snr=int(snr),
             group=str(group), branch=str(branch), state="on", model="", impulse=float(impulse),
             fd=fd[:count], alpha=alpha[:count], residues=residue[:count])
        for sample, parent, rep, snr, group, branch, impulse, fd, alpha, residue, count in zip(
            *(data[key] for key in ("id", "parent", "rep", "snr", "group", "branch", "impulse",
                                    "fd", "alpha", "residues", "n_modes")), strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()
