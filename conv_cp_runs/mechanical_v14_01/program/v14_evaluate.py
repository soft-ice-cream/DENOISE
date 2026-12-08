"""Evaluate candidates against v13 on the original plate and known development grids."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256

from v14_grid_common import (
    ANCHOR, COMMON_BAND, DEV_GRIDS, RUN, SCALE, SEEDS, V13, check, development_data, hot_name, np,
    write_csv, write_json,
)
from v14_acquisition import acquisition
from v14_data import DEVELOPMENT_NOISE, physical_wave
from v14_model import predict
from v14_score import modal_job
from v13_common import dev_baseline_paths
from v6_analysis import Bootstrap, engineering_points, paired
from v7_evaluate import Ledger
from v11_evaluate import by_id
from v3_common import key_seed
import v7_evaluate

OUTPUT = RUN / "comparison"


@contextmanager
def scoring_folder():
    old = v7_evaluate.RUN
    v7_evaluate.RUN = RUN
    try:
        yield
    finally:
        v7_evaluate.RUN = old


def anchor_archive_paths():
    values = dev_baseline_paths()
    for seed in SEEDS:
        for name in (hot_name(seed), f"U_{seed}"):
            values[name] = [V13/"score/dev"/name]
    return values


def anchor_score(models, pool, destination):
    entry, obs, data, meta = development_data()
    files = anchor_archive_paths()
    with scoring_folder():
        for key, (model, spec) in models.items():
            wave = predict(model, obs["raw"], obs["sigma"], ANCHOR[0])
            receipt = v7_evaluate.score_one("dev", key, data, meta, wave,
                      dict(checkpoint=spec, observed=entry["observed"], truth=entry["truth"]), pool)
            check(not receipt["failed"], f"Unresolved anchor, {key}")
            files[key] = [RUN/"score/dev"/key]
    ledger = Ledger("dev", files)
    boot = Bootstrap(ledger)
    table, outcomes, comparisons = [], {}, []
    for key, (_, spec) in models.items():
        seed = spec["seed"]
        point = engineering_points(ledger, key)
        hot, direct = hot_name(seed), f"U_{seed}"
        check(point["near_records"] == 384 and point["near_scored"] == 384, "Original plate denominator changed")
        against_hot = paired(ledger, boot, key, hot)
        against_direct = paired(ledger, boot, key, direct)
        outcomes[key] = dict(seed=seed, **point, versus_hot=against_hot, versus_u=against_direct)
        table.append(dict(method=key, seed=seed, complete=point["near_complete"], total=384,
                          gates=sum(point["gates"].values()), off_frf=point["off_frf"],
                          zero_poles=point["zero_stable_poles"], for_hot=against_hot["mean"],
                          hot_ci_lo=against_hot["decision_lo"], hot_ci_hi=against_hot["decision_hi"],
                          for_u=against_direct["mean"], u_ci_lo=against_direct["decision_lo"],
                          u_ci_hi=against_direct["decision_hi"]))
        for ref in (hot, direct):
            comparisons.extend(by_id(seed, ledger, key, ref))
    write_csv(destination/"anchor_summary.csv", table)
    write_csv(destination/"anchor_by_id.csv", comparisons)
    write_json(destination/"anchor_decision.json", outcomes)
    return outcomes


def development_parents():
    rng = np.random.default_rng(DEVELOPMENT_NOISE)
    parents = []
    # Same structural cases in all seen and development-only grids.
    for i in range(192):
        gap = float(rng.uniform(1., 4.))
        low = float(rng.uniform(14., 94.-gap))
        decay = np.exp(rng.uniform(np.log(.6), np.log(13.), 2))
        strength = float(rng.uniform(.1, .95))
        # Set an RMS scale once on the 4-second acquisition.
        modes = [low, low+gap]
        residues = np.array([1., float(rng.choice([-1., 1.]))*strength])
        onset = 0. if i % 2 == 0 else float(rng.uniform(.04, .25))
        reference = residues@acquisition(*ANCHOR).modal_waveforms(modes, decay, onset=onset)
        impulse = float(np.exp(rng.uniform(np.log(.08), np.log(.65))) *
                        SCALE*np.sqrt(len(reference))/np.linalg.norm(reference))
        key = sha256(np.asarray([*modes, *decay, *residues, onset], dtype="<f8").tobytes()).hexdigest()
        parents.append(dict(parent=key, group="near", branch="local" if i % 2 == 0 else "global",
                            fd=modes, alpha=decay.tolist(), residues=residues.tolist(), onset=onset,
                            impulse=impulse, gap_hz=gap))
    return parents


def cross_observations(parents, fs, n, *, root, level=10, lock_trajectory=False):
    clean_parents = np.stack([physical_wave(row, fs, n) for row in parents])
    clean = np.repeat(clean_parents, 2, axis=0)
    rng = np.random.default_rng(key_seed(root, fs, n, level))
    if lock_trajectory and fs == ANCHOR[0]:
        long_wave = np.stack([physical_wave(row, fs, 4096) for row in parents])
        sigma = np.repeat(np.sqrt(np.mean(long_wave.astype(float)**2, axis=1))*10**(-level/20.), 2)
        rng = np.random.default_rng(key_seed(root, fs, "shared_prefix", level))
        noise = rng.standard_normal((len(clean), 4096), dtype=np.float32)[:, :n]
    else:
        sigma = np.sqrt(np.mean(clean.astype(float)**2, axis=1))*10**(-level/20.)
        noise = rng.standard_normal(clean.shape, dtype=np.float32)
    sigma = sigma.astype(np.float32)
    ids = np.asarray([f"v14/{r['parent']}/{fs}/{n}/{level}/{rep}" for r in parents for rep in (0, 1)])
    observations = dict(id=ids, raw=clean+sigma[:, None]*noise, sigma=sigma)
    return observations, clean


@lru_cache(maxsize=4096)
def force_readout(fs, n, onset):
    native = acquisition(fs, n)
    force = native.nominal_force if onset == 0. else native.force_spectrum(onset)
    mask = native.usable_bins(COMMON_BAND, force)
    return mask, 1. / (fs*force[mask])


def score_native_panel(wave, obs, clean, parents, fs, n, pool):
    native = acquisition(fs, n)
    repeated = [p for p in parents for _ in range(2)]
    jobs = []
    spectra = {}
    for i, row in enumerate(repeated):
        onset = row["onset"]
        key = (row["parent"], onset, row["impulse"])
        mask, inverse = force_readout(fs, n, onset)
        factor = inverse*(SCALE/row["impulse"])
        if key not in spectra:
            spectra[key] = np.fft.rfft(clean[i].astype(float))[mask]*factor
        h = np.fft.rfft(wave[i].astype(float))[mask]*factor
        jobs.append((fs, n, COMMON_BAND, None, onset, mask, h, {**row, "id": str(obs["id"][i])}))
    outcome = list(pool.map(modal_job, jobs, chunksize=12))
    n_prefix = round(38/512*fs)
    results = []
    for i, (score, row) in enumerate(zip(outcome, repeated, strict=True)):
        y, ref, raw = (x[i].astype(float) for x in (wave, clean, obs["raw"]))
        residual, raw_error = (y-ref)**2, (raw-ref)**2
        onset = min(n-n_prefix, round(row["onset"]*fs))
        front = slice(onset, onset+n_prefix)
        tail = slice(n-n_prefix, n)
        mask, h = jobs[i][5:7]
        href = spectra[(row["parent"], row["onset"], row["impulse"])]
        distance = np.min(abs(native.freq[mask, None]-row["fd"]), axis=1)
        off = .5-.5*np.cos(np.pi*np.clip(distance-1.5, 0., 1.))
        frf_den = np.dot(off, abs(href)**2)
        tiny = np.finfo(float).tiny
        gain = lambda cut: 10*np.log10((raw_error[cut].sum()+tiny)/(residual[cut].sum()+tiny))
        actual_snr = 10*np.log10(np.dot(ref, ref)/raw_error.sum())
        results.append(dict(**score, parent=row["parent"], branch=row["branch"], fs=fs, n=n, rep=i%2,
                            gap_hz=row["gap_hz"], effective_seconds=n/fs-row["onset"],
                            actual_snr_db=float(actual_snr), gain_db=float(gain(slice(None))),
                            front_gain_db=float(gain(front)), tail_gain_db=float(gain(tail)),
                            off_relative=float(np.sqrt(np.dot(off, abs(h-href)**2)/frf_den))))
    return results


def cross_development(models, pool, destination):
    parents = development_parents()
    write_json(destination/"development_parents.json", parents)
    table, detail = [], []
    for fs, n in DEV_GRIDS:
        if (fs, n) == ANCHOR:
            continue
        obs, clean = cross_observations(parents, fs, n, root=DEVELOPMENT_NOISE)
        raw = score_native_panel(obs["raw"], obs, clean, parents, fs, n, pool)
        zero_raw = np.mean([r["zero_poles"] for r in raw])
        for name, (model, _) in models.items():
            wave = predict(model, obs["raw"], obs["sigma"], fs, batch=16)
            readings = score_native_panel(wave, obs, clean, parents, fs, n, pool)
            detail.extend(dict(method=name, **r) for r in readings)
            point = {key: float(np.mean([r[key] for r in readings])) for key in
                     ("gain_db", "front_gain_db", "tail_gain_db", "off_relative", "complete", "zero_poles")}
            protected = min(point["front_gain_db"], point["tail_gain_db"]) >= -1. and (
                point["zero_poles"]-zero_raw <= .03)
            table.append(dict(method=name, fs=fs, n=n, records=len(readings), zero_raw=float(zero_raw),
                              protections=bool(protected), **point))
    write_csv(destination/"native_dev.csv", table)
    write_csv(destination/"native_dev_by_id.csv", detail)
    return table
