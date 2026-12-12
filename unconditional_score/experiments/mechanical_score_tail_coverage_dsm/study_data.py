"""Read the frozen mechanical law, generate counter-keyed training rows and seal evaluation panels."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import json
import sys
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
HISTORY = HERE.parent / "mechanical_score_tail_and_near_confirm_20261120"
M3 = HERE.parent / "mechanical_score_blind_modal_validation_20261120"
sys.path.insert(0, str(HISTORY / "src"))
from study_common import (CK, EMA_SHA, FS, N, OLD, PILOT, SCALE, digest, gain_group,
                          identity, inspect_history, load_generator, read, require,
                          sha, stamp, structure_group, truth, verified)
from study_panel import accept_parent_rows, draw_gain
sys.path.insert(0, str(PILOT))
from run_mix26 import append_jsonl, atomic_json, atomic_pt
from v14_common import replace

PROTOCOL = HERE / "protocol.json"
OLD_PG_LOCK = HISTORY / "audit/PG_WEIGHTED_PANEL_LOCK.json"
R2_CONFIG = M3 / "configs/DESIGN.json"
LMMSE_PATH = OLD / "results/LMMSE_FROM_PT.npz"
COHORTS = ("weighted_PG", "natural_sanity", "near_challenge")


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(key))


def archive(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    replace(tmp, path)


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def file_lock_sources(include_evaluator=True):
    assets = read(HISTORY / "audit/PROTECTED_INPUTS.json")
    verified(LMMSE_PATH, assets[LMMSE_PATH.relative_to(PROJECT).as_posix()])
    paths = [PROTOCOL, CK, PILOT / "config.json", PILOT / "DATA/manifest.json", OLD_PG_LOCK,
             LMMSE_PATH, R2_CONFIG, M3 / "src/blind_readout.py", M3 / "src/m3_scoring.py",
             HISTORY / "src/study_common.py", HISTORY / "src/study_panel.py", HISTORY / "src/study_eval.py",
             HISTORY / "audit/CONFIRMATION_INPUTS.json", Path(load_generator().__file__),
             HERE / "study_data.py", HERE / "run_paired.py",
             HISTORY / "reports/机械振动弱先验_回到多尺度DSM的下一步配对试验.md"]
    if include_evaluator:
        paths.append(HERE / "evaluate_pair.py")
    return {str(p.relative_to(PROJECT)): sha(p) for p in paths}


def historical_ids():
    training, _, splits, _ = inspect_history()
    information = read(HISTORY / "audit/CONFIRMATION_INPUTS.json")
    old_paths = {
        OLD / "audit/PANEL_METADATA.json",
        M3 / "independent_review/run01/data/pilot_truth.json",
    }
    for cohort, item in information.items():
        path = HISTORY / "audit" / f"{cohort}_METADATA.json"
        verified(path, item["metadata_sha256"])
        old_paths.add(path)
    for run in (M3 / "run01", HERE.parent / "mechanical_score_near_peak_spectral_audit/run01"):
        for name in ("PANEL_METADATA.json", "QUERY_METADATA.json", "DEV_METADATA.json",
                     "CONFIRM_METADATA.json", "DEV_TRUTH.json", "CONFIRM_TRUTH.json"):
            for parent in (run / "audit", run / "data"):
                if (parent / name).is_file():
                    old_paths.add(parent / name)
    for path in sorted(old_paths):
        metadata = read(path)
        parents = {r["parent_sha256"] for r in metadata if "parent_sha256" in r}
        clean = {r["clean_sha256"] for r in metadata if "clean_sha256" in r}
        require(len(parents) > 0, f"No parent identities in {path}")
        splits.append((path.relative_to(PROJECT).as_posix(), parents, clean))
    return training["x"], splits


class Draws:
    def __init__(self, protocol):
        self.c = protocol
        self.gen = load_generator()
        self.law = self.gen.Law()
        spec = protocol["sampling"]
        self.structures = spec["structure_names"]
        self.gains = spec["gain_names"]
        self.alpha = np.outer(*[[float(Fraction(p)) for p in spec[key]]
                               for key in ("structure_probability", "gain_probability")])
        self.beta = .75 * self.alpha
        self.beta[:, 2] += .25 / 3
        self.weights = (self.alpha / self.beta).astype(np.float32)
        self.rms_boundary = read(OLD_PG_LOCK)["regularity"]["beyond_PT_max"]
        self.cells = [f"{a}/{b}" for a in self.structures for b in self.gains]

    def natural(self, count, seed, step, namespace):
        branch = np.where(rng(seed, step, namespace, 0).random(count) < .5, "local", "global")
        return self.parents(branch.tolist(), seed, step, namespace)

    def parents(self, kinds, seed, step, namespace):
        result = [None] * len(kinds)
        for group, kind in enumerate(dict.fromkeys(kinds)):
            ix = [i for i, choice in enumerate(kinds) if choice == kind]
            branch = "local" if kind == "local" else "global"
            def eligible(f, _z):
                return kind == branch or structure_group(branch, f) == kind
            rows, _ = accept_parent_rows(self.law, branch, len(ix), eligible, rng(seed, step, namespace, 1, group))
            for k, row in zip(ix, rows, strict=True):
                result[k] = row
        return result

    def describe(self, row, detail):
        f, zeta, q = detail["f"], detail["zeta"], detail["Q"]
        return dict(branch=row["source"], f_hz=f.tolist(), zeta=zeta.tolist(), Q=q.tolist(),
                    beta=detail["beta"].tolist(), gamma=detail["gamma"].tolist(),
                    template_id=int(row["latent"]["anchor_template_id"]), m=len(f),
                    parent_sha256=identity(f, zeta, q))

    def train_rows(self, rows, seed, step, namespace, targeted=False):
        n = len(rows)
        h, details = self.law.h(rows, rng(seed, step, namespace, 2))
        impulse = self.gen.drawJ(rng(seed, step, namespace, 3), n)
        gain, _ = draw_gain(rng(seed, step, namespace, 4), n, "extreme" if targeted else "unconditional")
        x = (h * (impulse * gain)[:, None] / SCALE).astype(np.float32)
        metadata = []
        for i, (row, detail) in enumerate(zip(rows, details, strict=True)):
            structure = structure_group(row["source"], detail["f"])
            cell = 3*self.structures.index(structure) + self.gains.index(gain_group(gain[i]))
            meta = self.describe(row, detail)
            meta.update(cell=cell, targeted=targeted, J=float(impulse[i]), gain=float(gain[i]),
                        clean_sha256=digest(x[i]), clean_rms=float(np.sqrt(np.mean(x[i].astype(float)**2))))
            metadata.append(meta)
        return x, metadata

    def batch(self, arm, seed, step):
        shared = self.natural(6, seed, step, 1)
        shared_x, shared_info = self.train_rows(shared, seed, step, 1)
        if arm == "A":
            extra_x, extra_info = self.train_rows(self.natural(2, seed, step, 2), seed, step, 2)
        else:
            kinds = rng(seed, step, 3, 0).choice(self.structures, size=2).tolist()
            extra_x, extra_info = self.train_rows(self.parents(kinds, seed, step, 3), seed, step, 3, targeted=True)
            require([r["cell"] // 3 for r in extra_info] == [self.structures.index(k) for k in kinds],
                    "Targeted draw escaped its requested structure")
        order = rng(seed, step, 4).permutation(8)
        x = np.concatenate([shared_x, extra_x])[order]
        info = [(shared_info + extra_info)[i] for i in order]
        weight = np.ones(8, dtype=np.float32) if arm == "A" else self.weights.ravel()[[r["cell"] for r in info]]
        epsilon = rng(seed, step, 5).standard_normal(x.shape, dtype=np.float32)
        sigma = np.exp(rng(seed, step, 6).uniform(np.log(self.c["noise_support"][0]),
                                                 np.log(self.c["noise_support"][1]), len(x))).astype(np.float32)
        u = x + sigma[:, None]*epsilon
        require(np.isfinite(u).all() and np.isfinite(x).all() and np.all(x[:, 0] == 0)
                and all(r["clean_rms"] > 0 for r in info), "Invalid training data")
        return dict(u=u, x=x, epsilon=epsilon, sigma=sigma, weight=weight, records=info,
                    shared_hash=digest(shared_x), noise_hash=digest(epsilon), sigma_hash=digest(sigma),
                    permutation_hash=digest(order), input_hash=digest(u))

    def seal_panel(self, destination, cohort, splits):
        cfg = self.c["panel"]
        if cohort == "weighted_PG":
            seed = cfg["weighted_seed"]
            cells = [(s, g, int(n), float(p))
                     for (s, g), n, p in zip((k.split("/") for k in self.cells),
                                             cfg["weighted_parents_by_cell"], self.alpha.ravel(), strict=True)]
        else:
            near = cohort == "near_challenge"
            seed = cfg["near_seed"] if near else cfg["natural_seed"]
            count = cfg["near_parents_per_branch" if near else "natural_parents_per_branch"]
            cells = [(b, "unconditional", count, .5) for b in ("local", "global")]
        path = destination / f"{cohort}.npz"
        metadata_file = path.with_suffix(".json")
        x, metadata, parent_stratum, weights, selections = [], [], [], [], []
        for i, (structure, g, count, mass) in enumerate(cells):
            branch = "local" if structure == "local" else "global"
            def eligible(f, z):
                if cohort == "near_challenge":
                    return len(f) >= 2 and np.min(np.diff(f*np.sqrt(1-z*z))) <= cfg["near_gap_hz"]
                return structure == branch or structure_group(branch, f) == structure
            rows, attempts = accept_parent_rows(self.law, branch, count, eligible, rng(seed, i, 1))
            h, details = self.law.h(rows, rng(seed, i, 2))
            impulses = self.gen.drawJ(rng(seed, i, 3), 2*count)
            gains, _ = draw_gain(rng(seed, i, 4), 2*count, g)
            x_cell = (h[:, None, :] * (impulses*gains).reshape(-1, 2, 1) / SCALE).astype(np.float32)
            for j, (row, detail) in enumerate(zip(rows, details, strict=True)):
                parent = len(parent_stratum)
                parent_stratum.append(i)
                meta = self.describe(row, detail)
                for k, xk in enumerate(x_cell[j]):
                    slot = 2*j+k
                    rms = float(np.sqrt(np.mean(xk.astype(float)**2)))
                    record = dict(meta, sample_id=f"{cohort}:{parent:04d}:{k}", parent_index=parent,
                                  clean_sha256=digest(xk), clean_rms=rms, J=float(impulses[slot]),
                                  overall_gain=float(gains[slot]), impulse_area=float(impulses[slot]*gains[slot]),
                                  stratum=f"{structure}/{g}", beyond_pt_max=rms > self.rms_boundary)
                    exact = truth(record)["wave"]
                    require(rms > 0 and np.linalg.norm(xk-exact)/np.linalg.norm(exact) < 5e-8,
                            "Independent physical waveform reconstruction failed")
                    x.append(xk)
                    metadata.append(record)
                    weights.extend([mass / (4*count)] * 2)
            selections.append(dict(stratum=f"{structure}/{g}", requested=count, attempts=attempts, mass=mass))
        parent_ids = {r["parent_sha256"] for r in metadata}
        clean_ids = {r["clean_sha256"] for r in metadata}
        require(len(parent_ids) == len(parent_stratum) and len(clean_ids) == len(x),
                f"{cohort} parent or clean duplication")
        for name, hp, hx in splits:
            require(not (parent_ids & hp or clean_ids & hx), f"{cohort} overlap with {name}")
        splits.append((cohort, parent_ids, clean_ids))
        require(abs(sum(weights)-1) < 2e-13, f"{cohort} probabilities do not close")
        archive(path, clean=np.stack(x), epsilon=rng(seed, 5).standard_normal((2*len(x), N)),
                clean_index=np.repeat(np.arange(len(x)), 2), parent_index=np.repeat(np.arange(len(parent_ids)), 4),
                query_weight=np.asarray(weights), parent_stratum=np.asarray(parent_stratum),
                sample_id=np.asarray([r["sample_id"] for r in metadata]),
                query_id=np.asarray([f'{r["sample_id"]}:{k}' for r in metadata for k in range(2)]))
        atomic_json(metadata_file, metadata)
        return dict(seed=seed, parents=len(parent_ids), clean=len(x), queries=2*len(x),
                    input_sha256=sha(path), metadata_sha256=sha(metadata_file), selections=selections,
                    beyond_pt_max_parents=len({r["parent_sha256"] for r in metadata if r["beyond_pt_max"]}))


def panel_lock(out, c, draws, source_hashes):
    training, splits = historical_ids()
    max_rms = float(np.sqrt(np.mean(training.astype(float)**2, axis=1)).max())
    require(abs(max_rms - draws.rms_boundary) < 1e-12, "Historical RMS boundary changed")
    compared = [{"source": name, "parents": len(p), "clean": len(x)} for name, p, x in splits]
    panels = {name: draws.seal_panel(out / "sealed", name, splits) for name in COHORTS}
    lock = dict(sealed_at=stamp(), protocol_sha256=sha(PROTOCOL), sources=source_hashes,
                panels=panels, historical_overlap_checked=compared, beyond_pt_max=max_rms,
                lineage_ema=EMA_SHA, scale=SCALE, fs_hz=FS, length=N)
    atomic_json(out / "SEAL.json", lock)
    return lock


def load_panel(out, name, lock):
    path = out / "sealed" / f"{name}.npz"
    meta_path = path.with_suffix(".json")
    verify_panel_files(out, name, lock)
    metadata = read(meta_path)
    with np.load(path, allow_pickle=False) as z:
        panel = {name: z[name] for name in z.files}
    require(len(metadata) == len(panel["clean"]) and all(
        r["sample_id"] == sid and r["clean_sha256"] == digest(x)
        for r, sid, x in zip(metadata, panel["sample_id"], panel["clean"], strict=True)), "Panel identity mismatch")
    return panel, metadata


def verify_panel_files(out, name, lock):
    path = out / "sealed" / f"{name}.npz"
    item = lock["panels"][name]
    verified(path, item["input_sha256"])
    verified(path.with_suffix(".json"), item["metadata_sha256"])


def verify_no_training_overlap(out, log_rows, lock):
    parent_ids, clean_ids = set(), set()
    for name in COHORTS:
        _, meta = load_panel(out, name, lock)
        parent_ids.update(r["parent_sha256"] for r in meta)
        clean_ids.update(r["clean_sha256"] for r in meta)
    require(all(parent not in parent_ids and clean not in clean_ids
                for rows in log_rows for batch in rows
                for parent, clean in zip(batch["parents"], batch["cleans"], strict=True)),
            "Training overlaps the sealed evaluation panel")
