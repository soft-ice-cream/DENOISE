"""Prepare the equal-size data control and enroll fresh confirmation data."""

from collections import Counter
from hashlib import sha256
import sys
from types import SimpleNamespace

from v14b_common import (
    ANCHOR, CONFIRM_GRIDS, CONFIRM_SEED, DATA, MIXTURE, TRAIN_GRIDS, V14,
    check, frozen_json, grid_name, module_options, np, read_json, read_npz, sha_file, source_hashes,
    status, verify_sources,
)
from prepare import waveform_key
from v2_support import key_seed, write_npz
from v12_common import CONFIRM_COUNTS, SHARDS
from v14_acquisition import acquisition
from v14_grid_common import ACC, SCALE
from v14_data import generic_parents, generic_waves, physical_wave
from v14_evaluate import cross_observations
from v5_panels import teacher_inventory
from v6_panels import retrain_ancestry
import v14_data
import v6_panels

EQUAL = "mixture_equal_v14b"
LEVELS = (5, 10, 20)
PREFIX_GRIDS = ((512, 512), (512, 1024), ANCHOR, (512, 4096))


def seal_equal():
    folder = DATA / EQUAL
    path = folder / "seal.json"
    if path.exists():
        saved = read_json(path)
        verify_sources(saved["files"])
        return saved
    source = V14 / "data" / MIXTURE
    prior = read_json(source/"seal.json")
    verify_sources(prior["files"])
    original = read_json(source/"parents.json")
    unchanged = [i for i, row in enumerate(original) if row["group"] != "P4_variable"]
    pool = [i for i, row in enumerate(original) if row["group"] == "P4_variable"]
    rng = np.random.default_rng(key_seed(CONFIRM_SEED, EQUAL, "P4"))
    retained = sorted(unchanged+list(rng.choice(pool, 800, replace=False)))
    additional = generic_parents("P3", 400, EQUAL)
    parents = [original[i] for i in retained]+additional
    check(len({row["parent"] for row in parents}) == len(parents) == 8000
          and Counter(row["group"] for row in parents) ==
          Counter(P1=2000, P2=2000, P3=2000, P4_anchor=1200, P4_variable=800),
          "Equal-size control quotas differ")
    frozen_json(folder/"parents.json", parents)
    generated = [generic_waves(row) for row in additional]
    grids = {}
    for fs, n in TRAIN_GRIDS:
        key = grid_name((fs, n))
        archive = read_npz(prior["grids"][key]["file"])
        check(archive["parent"].tolist() == [row["parent"] for row in original], "Original bank order changed")
        clean = np.concatenate((archive["clean"][retained], np.stack([a[fs][:n] for a in generated])))
        name = folder/f"clean_{fs}_{n}.npz"
        write_npz(name, clean=clean, parent=np.asarray([row["parent"] for row in parents]))
        grids[key] = dict(file=str(name), sha256=sha_file(name), records=len(clean))
        if (fs, n) == ANCHOR:
            waves = sorted(set(map(waveform_key, clean)))
            check(len(waves) == len(clean), "Duplicate waveform in the balanced bank")
            frozen_json(folder/"fingerprints.json", dict(parent=sorted(row["parent"] for row in parents), wave=waves))
    receipt = dict(counts=dict.fromkeys(("P1", "P2", "P3", "P4"), 2000),
                   shared_parents=len(retained), new_parents=len(additional), grids=grids,
                   files=source_hashes([source/"seal.json", folder/"parents.json", folder/"fingerprints.json",
                                        *(item["file"] for item in grids.values())]))
    frozen_json(path, receipt)
    return receipt


def reserved_training():
    files = [V14/"data"/MIXTURE/"fingerprints.json", DATA/EQUAL/"fingerprints.json"]
    groups = {}
    for file in files:
        values = read_json(file)
        groups[file.parent.name] = set(values["parent"]), set(values["wave"])
    parents = read_json(DATA/"development_parents.json")
    waves = {waveform_key(physical_wave(row, *ANCHOR)) for row in parents}
    groups["v14b_development"] = {row["parent"] for row in parents}, waves
    return groups


def teacher_history():
    previous = sys.path[:]
    try:
        sys.path.insert(0, str(ACC))
        from experiment import BASE_LIBRARY, HISTORICAL, HISTORY_SRC
        sys.path.insert(0, str(HISTORY_SRC))
        from study_common import identity
        teacher, files = teacher_inventory(BASE_LIBRARY, HISTORICAL, SimpleNamespace(parent_hash=identity))
        older, original_files = retrain_ancestry()
    finally:
        sys.path[:] = previous
    return {**teacher, **older}, {**files, **original_files}


def original_panel(freeze, reserved):
    folder = DATA / "confirm" / "original"
    target = folder / "seal.json"
    if target.exists():
        saved = read_json(target)
        check(saved["freeze_sha256"] == freeze, "Wrong freeze for original confirmation data")
        verify_sources(saved["files"])
        return saved
    name = "v14b_original_confirm"
    status("enrolling_independent_original", parents=sum(CONFIRM_COUNTS.values()))
    with module_options(v14_data, DATA=folder):
        rows, identities, ancestry = v14_data.enroll_physics(name, CONFIRM_COUNTS, reserved)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["group"], row["branch"]), []).append(row)
    # Keep each physical family and branch distributed across shards.
    shards = [[] for _ in range(SHARDS)]
    for family in grouped.values():
        for i, row in enumerate(family):
            shards[i % SHARDS].append(row)
    panels = {}
    with module_options(v6_panels, DATA=folder, DATA_ROOTS={"panel": CONFIRM_SEED}):
        for i, shard in enumerate(shards):
            part = f"v14b_original_{i:02d}"
            panels[part] = v6_panels.save_panel("panel", part, shard)
    key_path = folder/"fingerprints.json"
    frozen_json(key_path, dict(parent=sorted(identities[0]), wave=sorted(identities[1])))
    receipt = dict(freeze_sha256=freeze, parents=len(rows), observations=6*len(rows), panels=panels,
                   counts=CONFIRM_COUNTS, ancestry=ancestry, fingerprints=str(key_path),
                   files=source_hashes([key_path, *(item["file"] for panel in panels.values()
                                                   for item in panel.values())]))
    check(len(rows) == 5888 and sum(row["group"] == "near" for row in rows) == 1024,
          "Independent original panel quotas differ")
    frozen_json(target, receipt)
    return receipt


def cross_parents(count):
    rng = np.random.default_rng(key_seed(CONFIRM_SEED, "cross_families"))
    parents = []
    acq = acquisition(*ANCHOR)
    for i in range(count):
        gap = float(rng.uniform(1., 4.))
        low = float(rng.uniform(14., 94.-gap))
        freq = [low, low+gap]
        decay = np.exp(rng.uniform(np.log(.6), np.log(13.), 2))
        strength = float(rng.uniform(.1, .95))
        residues = np.array([1., float(rng.choice([-1., 1.]))*strength])
        onset = 0. if i % 2 == 0 else float(rng.uniform(.04, .25))
        reference = residues@acq.modal_waveforms(freq, decay, onset=onset)
        rms = float(np.exp(rng.uniform(np.log(.08), np.log(.65))))
        impulse = rms*SCALE*np.sqrt(len(reference))/np.linalg.norm(reference)
        parent = sha256(np.asarray([*freq, *decay, *residues, onset], dtype="<f8").tobytes()).hexdigest()
        parents.append(dict(parent=parent, group="near", branch="local" if i % 2 == 0 else "global",
                            fd=freq, alpha=decay.tolist(), residues=residues.tolist(), onset=onset,
                            impulse=float(impulse), gap_hz=gap, rms=rms))
    return parents


def cross_panel(freeze, original, reserved, count):
    folder = DATA/"confirm"/"native"
    seal = folder/"seal.json"
    if seal.exists():
        prior = read_json(seal)
        check(prior["freeze_sha256"] == freeze and prior["parents"] == count, "Wrong cross-grid freeze")
        verify_sources(prior["files"])
        return prior
    parents = cross_parents(count)
    known, _, sources = v14_data.physics_history()
    ancestors, files_from_ancestors = teacher_history()
    known.update(ancestors)
    prior = read_json(original["fingerprints"])
    known.update(reserved)
    known["original_confirmation"] = set(prior["parent"]), set(prior["wave"])
    keys = {p["parent"] for p in parents}
    waves = {waveform_key(physical_wave(p, *ANCHOR)) for p in parents}
    check(len(keys) == len(waves) == count
          and not any(keys & old or waves & old_waves for old, old_waves in known.values()),
          "Overlap in the continuous confirmation bank")
    parent_path = folder/"parents.json"
    frozen_json(parent_path, parents)
    files = [parent_path]
    panels = []
    for fs, n in CONFIRM_GRIDS:
        for prefix in (False, True) if (fs, n) in PREFIX_GRIDS else (False,):
            for level in LEVELS:
                suffix = "prefix" if prefix else "independent"
                name = f"native_{fs}_{n}_{level}_{suffix}"
                status("enrolling_native_panel", panel=name)
                obs, truth = cross_observations(parents, fs, n, level=level, root=CONFIRM_SEED,
                                                lock_trajectory=prefix)
                obs["id"] = np.char.add(obs["id"], f"/{suffix}")
                observed, target = (folder/f"{name}_{kind}.npz" for kind in ("observed", "truth"))
                write_npz(observed, **obs)
                write_npz(target, id=obs["id"], sigma=obs["sigma"], clean=truth)
                files.extend([observed, target])
                panels.append(dict(name=name, fs=fs, n=n, level=level, trajectory=suffix,
                                   observations=len(truth), observed=str(observed), truth=str(target)))
    lengths = {n for _, n in PREFIX_GRIDS}
    for level in LEVELS:
        longest = read_npz(folder/f"native_512_{max(lengths)}_{level}_prefix_observed.npz")
        for n in lengths-{max(lengths)}:
            prefix = read_npz(folder/f"native_512_{n}_{level}_prefix_observed.npz")
            check(np.array_equal(prefix["sigma"], longest["sigma"])
                  and np.allclose(prefix["raw"], longest["raw"][:, :n], rtol=2e-6, atol=2e-7),
                  f"Fixed-noise observation is not a prefix at {n} points and {level} dB")
    receipt = dict(freeze_sha256=freeze, parents=count, parents_path=str(parent_path), panels=panels,
                   verified_shared_prefix=True, historical_sources={**sources, **files_from_ancestors},
                   files=source_hashes(files))
    frozen_json(seal, receipt)
    return receipt
