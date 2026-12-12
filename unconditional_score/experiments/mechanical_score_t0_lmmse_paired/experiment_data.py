"""Audit the frozen assets, calibrate on P_T and seal new P_G queries."""

import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
PROJECT = EXPERIMENTS.parent
PT = EXPERIMENTS / "mechanical_score_matched_prior_pivot_20261119_03"
ATTR = EXPERIMENTS / "mechanical_score_attribution_20261119_03"
PG = EXPERIMENTS / "mechanical_score_next_stage_20261120_02"
PLAN = PROJECT / "机械振动弱先验_阶段判断与下一步研究方案.md"
for src in (PT / "src", ATTR / "src", PG / "src"):
    sys.path.append(str(src))

from matched_io import CK, CK_SHA, EMA_SHA, PILOT, digest, read, sha
from pg_design import identity

SIGMAS = (0.003, 0.05, 0.7, 1.0)
PRIMARY = (
    (0.003, "dsm_risk"),
    (0.7, "dsm_risk"),
    (0.7, "complex_frf_relative_mse"),
    (0.7, "near_clean_mismatch"),
)
SEEDS = dict(structure=2026114211, impulse=2026114212, gain=2026114213, noise=2026114214,
             parent_bootstrap=2026114215)
N, FS, SCALE = 2048, 512, 0.4650187711726629
PARENTS_PER_BRANCH, CLEAN_PER_PARENT, NOISE_PER_CLEAN = 32, 2, 2
CASES_PER_PARENT = CLEAN_PER_PARENT * NOISE_PER_CLEAN
SAMPLES_PER_SCALE = 2 * PARENTS_PER_BRANCH * CASES_PER_PARENT
NETWORK_BUDGET = len(SIGMAS) * SAMPLES_PER_SCALE
BOOTSTRAP_DRAWS, NEAR_MIN_PARENTS, NEAR_MIN_PER_BRANCH = 40000, 8, 2
PT_TOLERANCE, SOLVE_TOLERANCE = 2e-12, 2e-7


def stamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def save(path, value):
    write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def table(path, records):
    tmp = path.with_suffix(path.suffix + ".tmp")
    fields = list(dict.fromkeys(k for row in records for k in row))
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def archive(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def load_arrays(path, *keys):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in keys or data.files}
    for key, value in arrays.items():
        if value.dtype.kind in "fc":
            require(np.isfinite(value).all(), f"Nonfinite archive values at {path.name}:{key}")
    return arrays


def verified(path, expected=None):
    actual = sha(path)
    if expected is not None:
        require(expected == actual, f"Source hash mismatch: {path}")
    return actual


def inspect_history():
    """Check the original library and both earlier P_G experiments' saved identities."""
    hashes = {}
    for ledger in (
        PT / "audit/TRAINING_PRIOR_HASHES.json",
        PG / "audit/INPUT_HASHES.json",
        ATTR / "configs/PG_CONFIRMATION_LOCK.json",
    ):
        hashes[ledger.relative_to(PROJECT).as_posix()] = sha(ledger)
        entries = read(ledger)
        if "generator_hashes" in entries:
            entries = entries["generator_hashes"]
        for relative, expected in entries.items():
            require(relative not in hashes or hashes[relative] == expected, f"Conflicting identity: {relative}")
            if relative not in hashes:
                hashes[relative] = verified(PROJECT / relative, expected)

    manifest = read(PILOT / "DATA/manifest.json")
    require((manifest["scale"], manifest["N"], manifest["fs_hz"]) == (SCALE, N, FS),
            "Training coordinates differ")
    training = load_arrays(PILOT / "DATA/train.npz", "x", "sample_id")
    x = training["x"]
    require(x.shape == (2048, N) and x.dtype == np.float32, "Training array shape/type differs")
    history = []
    training_metadata = None
    for split in manifest["sets"]:
        path = PILOT / "DATA" / f'{split["name"]}.jsonl'
        hashes[path.relative_to(PROJECT).as_posix()] = verified(path, split["metadata_sha256"])
        rec = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        parents = {identity(r["f_hz"], r["zeta"], r["Q"]) for r in rec}
        waveforms = {r["clean_sha256"] for r in rec}
        require(len(rec) == split["count"] == len(waveforms), f"Bad historical set at {path}")
        history.append((f'MIX26/{split["name"]}', parents, waveforms))
        if split["name"] == "train":
            require(digest(x) == split["clean_array_sha256"], "Training clean array changed")
            require(
                all(r["sample_id"] == observation and r["clean_sha256"] == digest(row)
                    for r, observation, row in zip(rec, training["sample_id"], x, strict=True)),
                "Training row identity mismatch",
            )
            require(Counter(r["branch"] for r in rec) == {"local": 1024, "global": 1024},
                    "Training mixture weights differ")
            training_metadata = rec

    old_lock = read(ATTR / "configs/PG_CONFIRMATION_LOCK.json")
    split_file = ATTR / "audit/PG_STRUCTURE_SPLIT.csv"
    queried = ATTR / "results/PG_TEST_CLEAN.npz"
    verified(split_file, old_lock["split_sha256"])
    verified(queried, old_lock["archive_sha256"])
    sealed = load_arrays(queried, "x", "structure_sha256", "sample_id")
    rec = rows(split_file)
    expected_ids = set(sealed["structure_sha256"].tolist())
    actual_clean = set()
    for r, clean, sid in zip(rec, sealed["x"].reshape(-1, N), sealed["sample_id"].ravel(), strict=True):
        parent = identity(*(json.loads(r[key]) for key in ("f_hz", "zeta", "Q")))
        require(parent == r["parent_sha256"] and parent in expected_ids
                and digest(clean) == r["clean_sha256"] and r["sample_id"] == sid,
                "Old P_G query identity mismatch")
        actual_clean.add(r["clean_sha256"])
    require(len(expected_ids) == 32 and len(actual_clean) == 128, "Old P_G query count mismatch")
    history.append(("P_G archived query", expected_ids, actual_clean))
    meta = PG / "audit/PG_REFERENCE_POOL_METADATA.csv"
    hashes[meta.relative_to(PROJECT).as_posix()] = sha(meta)
    previous = rows(meta)
    for size in (64, 128, 256):
        path = PG / f"results/PG_REFERENCE_POOL_{size}.npz"
        hashes[path.relative_to(PROJECT).as_posix()] = sha(path)
        old_arrays = load_arrays(path, "x", "parent_sha256")
        rec = [r for r in previous if int(r["pool"]) == size]
        old_parents, old_waves = set(), set()
        for r, key, wave in zip(rec, old_arrays["parent_sha256"], old_arrays["x"], strict=True):
            parent = identity(*(json.loads(r[k]) for k in ("f_hz", "zeta", "Q")))
            clean_ids = [digest(w) for w in wave]
            require(parent == key == r["parent_sha256"] and clean_ids == json.loads(r["clean_sha_json"]),
                    f"Old P_G reference pool identity mismatch: {size}")
            old_parents.add(parent)
            old_waves.update(clean_ids)
        require(len(old_parents) == size and len(old_waves) == 4 * size, "Invalid earlier P_G pool count")
        history.append((f"P_G reference {size}", old_parents, old_waves))

    for path in (
        PLAN, PT / "results/UNCONDITIONAL_BY_SCALE.csv",
        PG / "results/PG_REFERENCE_GATE.json", PG / "reports/TRAINING_INTERVENTION_GATE.md",
        PG / "src/mechanical_metrics_confirmatory.py", ATTR / "src/mechanical_attribution.py",
        ATTR / "configs/ANALYSIS_LOCK.json", ATTR / "src/pg_design.py",
        PT / "src/frozen_t0.py", PT / "src/matched_io.py",
        *HERE.glob("*.py"),
    ):
        hashes[path.relative_to(PROJECT).as_posix()] = sha(path)
    require(hashes[CK.relative_to(PROJECT).as_posix()] == CK_SHA, "Wrong T0 file")
    previous_gate = read(PG / "results/PG_REFERENCE_GATE.json")
    require(previous_gate["state"] == "PG_REFERENCE_INCONCLUSIVE" and not previous_gate["all_scales_pass"],
            "Check the prior absolute reference decision before running this experiment")
    return training, training_metadata, history, hashes


def fit_linear(x):
    x = x.astype(np.float64)
    mean = x.mean(axis=0)
    xc = x - mean
    covariance = xc.T @ xc / len(x)
    values, vectors = eigh(covariance)
    require(np.isfinite(values).all() and values[0] >= -128 * np.finfo(float).eps * values[-1],
            "Covariance eigenvalues outside spectral roundoff allowance")
    require(np.array_equal(x[:, 0], np.zeros(len(x))) and covariance[0, 0] == 0.0,
            "Training library first coordinate differs from the audited prior")
    return dict(mean=mean, covariance=covariance, spectrum=values, eigenvectors=vectors)


def linear_scores(u, sigma, lin):
    vectors = lin["eigenvectors"]
    coefficients = (u.astype(np.float64) - lin["mean"]) @ vectors
    return (-sigma * coefficients / (np.maximum(lin["spectrum"], 0) + sigma**2)) @ vectors.T


def linear_residual(q, u, sigma, lin):
    right = u.astype(np.float64) - lin["mean"]
    z = -q / sigma
    residual = z @ lin["covariance"] + sigma**2 * z - right
    return float(np.max(np.linalg.norm(residual, axis=-1) / np.linalg.norm(right, axis=-1)))


def pt_controls(training, train_meta, lin):
    path = PT / "results"
    q0 = load_arrays(path / "QUERIES.npz", "clean", "epsilon", "u", "sigma", "sample_id",
                     "structure_sha256", "support_index")
    ref = load_arrays(path / "TRAINING_PRIOR_REFERENCE_CACHE.npz", "q", "mean", "max_mass")
    network = load_arrays(path / "FROZEN_T0_UNCONDITIONAL_ARRAYS.npz", "q", "error")
    u, clean, eps, sigmas = (q0[k] for k in ("u", "clean", "epsilon", "sigma"))
    support_index = q0["support_index"]
    require(u.shape == (11, 64, N) and u.dtype == np.float32, "Unexpected historical query dimensions")
    require(len(set(q0["structure_sha256"])) == 32
            and np.array_equal(q0["structure_sha256"], [train_meta[i]["structure_sha256"] for i in support_index])
            and np.array_equal(q0["sample_id"], training["sample_id"][support_index])
            and np.array_equal(clean, training["x"][support_index]),
            "Support identities of cached P_T queries differ")
    ideal_u = clean[None] + sigmas[:, None, None] * eps[None]
    require(np.array_equal(ideal_u.astype(np.float32), u), "P_T cached query white-noise contract differs")
    require(np.array_equal(network["q"] - ref["q"], network["error"]), "Stored P_T score error differs")
    published = {float(r["sigma"]): r for r in rows(path / "UNCONDITIONAL_BY_SCALE.csv")}
    scale_rows, conditional_rows, sampled_diff_rows = [], [], []
    for j, s in enumerate(sigmas):
        a, r = network["q"][j], ref["q"][j]
        ea = np.mean((a - r)**2, axis=-1)
        ez = np.mean(r**2, axis=-1)
        cosine = np.sum(a * r, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(r, axis=-1))
        actual = dict(mse=float(ea.mean()), rms=float(np.sqrt(ea.mean())),
                      zero_relative_mse=float(ea.sum() / ez.sum()), cosine=float(cosine.mean()))
        risk_diff = max(abs(actual[k] - float(published[s][k])) for k in actual)
        # Cached reference used the binary32 coordinate promoted to float64.
        ref_closure = float(np.max(np.abs(u[j].astype(float) + s * r - ref["mean"][j])))
        dsm_closure = float(np.max(np.abs((ideal_u[j] + s * a) - clean - s * (a + eps))))
        require(max(risk_diff, ref_closure, dsm_closure) <= PT_TOLERANCE,
                f"P_T score or Tweedie closure failed at {s}")
        scale_rows.append(dict(sigma=float(s), **actual, cached_risk_max_abs_diff=risk_diff,
                               cached_tweedie_linf=ref_closure, ideal_u_dsm_linf=dsm_closure))
        if s not in SIGMAS:
            continue
        b = linear_scores(u[j], s, lin)
        solve = linear_residual(b, u[j], s, lin)
        require(solve < SOLVE_TOLERANCE, f"LMMSE residual outside allowance at {s}: {solve}")
        sampled = np.mean((a + eps)**2 - (b + eps)**2, axis=-1)
        exact = ea - np.mean((b - r)**2, axis=-1)
        for i, parent in enumerate(q0["structure_sha256"]):
            sampled_diff_rows.append(dict(sigma=float(s), parent_sha256=str(parent),
                dsm_risk=float(sampled[i]), pt_exact_risk_delta=float(exact[i]),
                realization_difference=float(sampled[i] - exact[i])))

        # Sum over the full training support at the least-concentrated cached query
        # plus three fixed rows. The conditional target is (x_i-u)/sigma.
        ids = sorted({0, 31, 63, int(np.argmin(ref["max_mass"][j]))})
        for i in ids:
            ui = u[j, i].astype(np.float64)
            y = (training["x"].astype(np.float64) - ui) / s
            logs = -cdist(ui[None, :], training["x"], "sqeuclidean")[0] / (2 * s**2)
            w = np.exp(logs - logs.max())
            w /= w.sum()
            weighted_dsm = float(w @ (np.mean((a[i] - y)**2, axis=1) - np.mean((b[i] - y)**2, axis=1)))
            exact_delta = float(exact[i])
            require(abs(weighted_dsm - exact_delta) <= PT_TOLERANCE * (1 + abs(exact_delta)),
                    f"Conditional identity using all training atoms failed at {s}, row {i}")
            conditional_rows.append(dict(sigma=float(s), row=i, support_atoms=len(w),
                largest_posterior_mass=float(w.max()), conditional_dsm_delta=weighted_dsm,
                exact_risk_delta=exact_delta, residual=abs(weighted_dsm - exact_delta),
                lmmse_solve_relative_residual=solve))
    return scale_rows, conditional_rows, sampled_diff_rows


def make_panel(history, train_meta):
    if str(PILOT) not in sys.path:
        sys.path.append(str(PILOT))
    import build_data

    gen = build_data.SOURCE
    require(float(build_data.SCALE) == SCALE and (gen.N, gen.FS) == (N, FS),
            "Source generator coordinates differ")
    parents = 2 * PARENTS_PER_BRANCH
    r = np.random.default_rng(SEEDS["structure"])
    law = gen.Law()
    theta = law.theta(r, parents)
    h, details = law.h(theta, r)
    J = gen.drawJ(np.random.default_rng(SEEDS["impulse"]), parents * CLEAN_PER_PARENT)
    J = J.reshape(parents, CLEAN_PER_PARENT)
    g = np.random.default_rng(SEEDS["gain"])
    boosted = g.random(J.shape) < .25
    gain = np.where(boosted, np.exp(g.uniform(np.log(.125), np.log(8.0), J.shape)), 1.0)
    x = (h[:, None, :] * (J * gain)[..., None] / SCALE).astype(np.float32)
    parent_keys = [identity(t["f"], t["zeta"], t["Q"]) for t in details]
    branch = [r["source"] for r in theta]
    require(branch == ["local"] * PARENTS_PER_BRANCH + ["global"] * PARENTS_PER_BRANCH,
            "New panel strata not as locked")
    available_families = {r["template_id"] for r in train_meta if r["branch"] == "local"}
    ids, meta = [], []
    local_families = []
    for p, (t, source) in enumerate(zip(details, theta, strict=True)):
        family = int(source["latent"]["anchor_template_id"])
        if branch[p] == "local":
            local_families.append(family)
        for k in range(CLEAN_PER_PARENT):
            sid = f"t0-lmmse:{p:03d}:{k}"
            ids.append(sid)
            meta.append(dict(parent_id=f"parent:{p:03d}", parent_sha256=parent_keys[p], sample_id=sid,
                branch=branch[p], template_id=family, shares_train_template=family in available_families,
                m=len(t["f"]), f_hz=t["f"].tolist(), zeta=t["zeta"].tolist(), Q=t["Q"].tolist(),
                beta=t["beta"].tolist(), gamma=t["gamma"].tolist(), J=float(J[p, k]),
                overall_gain=float(gain[p, k]), boosted=bool(boosted[p, k]), clean_sha256=digest(x[p, k])))
    x = x.reshape(-1, N)
    clean_ids = {r["clean_sha256"] for r in meta}
    require(len(set(parent_keys)) == parents and len(clean_ids) == len(ids)
            and np.isfinite(x).all() and np.all(x[:, 0] == 0) and np.all(np.any(x != 0, axis=1)),
            "New panel identities or clean waveform contract failed")
    overlaps = []
    for name, phys, waveforms in history:
        overlap = dict(archive=name, parent_keys_checked=len(phys), clean_sha_checked=len(waveforms),
                       exact_parent_overlap=len(phys.intersection(parent_keys)),
                       exact_clean_overlap=len(waveforms & clean_ids))
        require(overlap["exact_parent_overlap"] == overlap["exact_clean_overlap"] == 0, overlap)
        overlaps.append(overlap)
    epsilon = np.random.default_rng(SEEDS["noise"]).standard_normal((SAMPLES_PER_SCALE, N))
    clean_index = np.repeat(np.arange(len(ids)), NOISE_PER_CLEAN)
    parent_index = clean_index // CLEAN_PER_PARENT
    u64 = x[clean_index][None] + np.array(SIGMAS)[:, None, None] * epsilon[None]
    u32 = u64.astype(np.float32)
    require(np.isfinite(u32).all(), "Nonfinite query coordinates")
    records = dict(clean=x, epsilon=epsilon, input_fp32=u32, clean_index=clean_index,
                   parent_index=parent_index, parent_sha256=np.array(parent_keys), branch=np.array(branch),
                   sample_id=np.array(ids), sigma=np.array(SIGMAS),
                   query_id=np.array([f"{ids[i]}:noise:{j % NOISE_PER_CLEAN}" for j, i in enumerate(clean_index)]))
    design = dict(parent_count=parents, clean_count=len(ids), case_count_per_scale=len(clean_index),
        local_families_seen=sorted(set(local_families)), local_parents_sharing_train_template=sum(
            k in available_families for k in local_families), boosts=int(boosted.sum()), overlaps=overlaps)
    return records, meta, design
