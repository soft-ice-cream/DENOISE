"""Score the paired development panels without opening the final grids."""

from time import perf_counter

from v14b_common import (
    ANCHOR, COMMON_BAND, COMPARISON, DATA, DEV_GRIDS, RUN, SEEDS, V14, check, frozen_json,
    grid_name, hot_name, module_options, np, read_json, sha_file, status, support, write_csv, write_json,
)
from v14_grid_common import SCALE, development_data
from v14_evaluate import (
    DEVELOPMENT_NOISE, cross_observations, development_parents, force_readout,
)
from v14_acquisition import acquisition
from v14_preflight import replay
import v14_preflight
from v14_model import predict
from v14_resume import archived_control_paths
from v14_score import modal_job
from v11_evaluate import by_id
from v2_score import load_csv
from v2_support import source_hashes
from v3_stats import Bootstrap as StratifiedBootstrap
from v4_train import state_digest
from v6_analysis import Bootstrap, engineering_points, paired
from v7_evaluate import Ledger
import v7_evaluate


def anchor_replay(hot, pool):
    destination = COMPARISON / "zero_shot"
    with module_options(v14_preflight, PREFLIGHT=destination):
        results, sources, force_error = replay(hot, pool)
    ledger = Ledger("dev", archived_control_paths())
    original = {hot_name(seed): engineering_points(ledger, hot_name(seed)) for seed in SEEDS}
    check(all(row["engineering"] for row in original.values()), "Hot lost an original engineering gate")
    product = dict(replay=results, engineering=original, force_inverse_error=force_error,
                   archive=source_hashes(sources))
    write_json(destination / "anchor_replay.json", product)
    return product


class NativePanel:
    """Keep the observation order, shared force references, and parent pairing explicit."""

    def __init__(self, parents, obs, clean, grid, level=10, trajectory="independent"):
        self.grid = grid
        self.level = level
        self.trajectory = trajectory
        self.parents = parents
        self.obs = obs
        self.clean = clean
        self.raw = obs["raw"]
        self.support = support(obs["sigma"])
        self.references = []
        fs, n = grid
        native = acquisition(fs, n)
        check(clean.shape == self.raw.shape == (2*len(parents), n)
              and len(set(obs["id"])) == len(clean), "Unpaired native scoring inputs")
        width = round(38/512*fs)
        for row in parents:
            onset = row["onset"]
            mask, inverse = force_readout(fs, n, onset)
            factor = inverse*(SCALE/row["impulse"])
            distance = np.min(abs(native.freq[mask, None]-row["fd"]), axis=1)
            off = .5-.5*np.cos(np.pi*np.clip(distance-1.5, 0., 1.))
            front_start = min(n-width, round(onset*fs))
            self.references.append((mask, factor, off, slice(front_start, front_start+width)))
        self.front_width = width

    def score(self, method, wave, pool):
        fs, n = self.grid
        check(wave.shape == self.clean.shape and np.isfinite(wave).all(),
              f"Invalid {method} waveforms at {self.grid}")
        estimate = np.fft.rfft(wave.astype(float), axis=1)
        clean = np.fft.rfft(self.clean[::2].astype(float), axis=1)
        squared_error = np.square(wave.astype(float)-self.clean)
        raw_error = np.square(self.raw.astype(float)-self.clean)
        signal = np.square(self.clean.astype(float)).sum(1)
        jobs, payload = [], []
        for i, id_ in enumerate(self.obs["id"]):
            row = self.parents[i//2]
            mask, factor, off, front = self.references[i//2]
            h, x = estimate[i, mask]*factor, clean[i//2, mask]*factor
            denom = float(np.dot(off, abs(x)**2))
            check(denom > 0. and np.isfinite(denom), f"Unscorable reference FRF: {id_}")
            jobs.append((fs, n, COMMON_BAND, None, row["onset"], mask, h, {**row, "id": str(id_)}))
            gains = {}
            for label, cut in (("gain_db", slice(None)), ("front_gain_db", front),
                               ("tail_gain_db", slice(-self.front_width, None))):
                a, b = float(raw_error[i, cut].sum()), float(squared_error[i, cut].sum())
                # A clean reference can have zero noise power. Leave its exact SNR gain undefined.
                gains[label] = 10*(np.log10(a)-np.log10(b)) if a > 0. and b > 0. else None
            payload.append(dict(method=method, parent=row["parent"], group="near", branch=row["branch"],
                                fs=fs, n=n, rep=i%2, snr_db=self.level, trajectory=self.trajectory,
                                sigma=float(self.obs["sigma"][i]), support=bool(self.support[i]),
                                identity_fallback=bool(method.startswith(("Hot_", "v14b_"))
                                                       and not self.support[i]),
                                gap_hz=row["gap_hz"], effective_seconds=n/fs-row["onset"],
                                actual_snr_db=float(10*np.log10(signal[i]/raw_error[i].sum())),
                                off_relative=float(np.sqrt(np.dot(off, abs(h-x)**2)/denom)), **gains))
        readings = list(pool.map(modal_job, jobs, chunksize=12))
        check([r["id"] for r in readings] == self.obs["id"].tolist(), "Native score IDs changed")
        return [dict(**result, **extras) for result, extras in zip(readings, payload, strict=True)]


def parent_bootstrap(parents, random_seed):
    rng = np.random.default_rng(random_seed)
    boot = object.__new__(StratifiedBootstrap)
    boot.blocks = {}
    branch = np.asarray([p["branch"] for p in parents])
    for key in sorted(set(branch)):
        pos = np.flatnonzero(branch == key)
        boot.blocks["near", key] = pos, rng.integers(len(pos), size=(10000, len(pos)), dtype=np.int32)
    return boot


def parent_metric(rows, key):
    return np.asarray([r[key] for r in rows], dtype=float).reshape(-1, 2).mean(1)


def gain_mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def summarize_native(panel, methods, boot):
    raw = methods["raw"]
    base = parent_metric(raw, "complete")
    raw_zero = parent_metric(raw, "zero_poles").mean()
    sd = panel.obs["sigma"]
    quantiles = np.quantile(sd, (0, .05, .5, .95, 1)).tolist()
    output = []
    for name, rows in methods.items():
        check([r["id"] for r in raw] == [r["id"] for r in rows], "Native method ID mismatch")
        contrast = boot.interval(parent_metric(rows, "complete")-base, "near", zero_bound=1.)
        complete = sum(row["complete"] for row in rows)
        front, tail = (gain_mean(rows, f"{key}_gain_db") for key in ("front", "tail"))
        zero = sum(row["zero_poles"] for row in rows)
        overlap = [r for r in rows if r["support"]]
        output.append(dict(method=name, fs=panel.grid[0], n=panel.grid[1], snr_db=panel.level,
                           records=len(rows), parents=len(panel.parents), complete=complete,
                           complete_rate=complete/len(rows), zero_poles=zero, zero_rate=zero/len(rows),
                           zero_delta_raw=zero/len(rows)-raw_zero,
                           off_relative=gain_mean(rows, "off_relative"), gain_db=gain_mean(rows, "gain_db"),
                           front_gain_db=front, tail_gain_db=tail,
                           delta_raw=contrast["mean"], delta_raw_lo=contrast["decision_lo"],
                           delta_raw_hi=contrast["decision_hi"], supported=len(overlap),
                           complete_supported=sum(r["complete"] for r in overlap),
                           fallback=sum(r["identity_fallback"] for r in rows),
                           sigma_min=quantiles[0], sigma_q05=quantiles[1], sigma_median=quantiles[2],
                           sigma_q95=quantiles[3], sigma_max=quantiles[4]))
    return output


def development_panel(parents, grid, level=10):
    obs, clean = cross_observations(parents, *grid, level=level, root=DEVELOPMENT_NOISE)
    panel = NativePanel(parents, obs, clean, grid, level)
    check(panel.support.any(), f"All development data would use identity at {grid_name(grid)}")
    return panel


def zero_shot(hot, pool):
    destination = COMPARISON / "zero_shot"
    baseline = destination / "zero_shot_receipt.json"
    if baseline.exists():
        product = read_json(baseline)
        for file, digest in product["files"].items():
            check(sha_file(file) == digest, f"Zero-shot output changed: {file}")
        return product
    replay_product = anchor_replay(hot, pool)
    parents = development_parents()
    mixture = read_json(V14 / "data/mixture7030/fingerprints.json")
    check(len(parents) == len({p["parent"] for p in parents}) == 192
          and not set(mixture["parent"]).intersection(p["parent"] for p in parents),
          "Development parent identity overlaps the training bank")
    frozen_json(DATA / "development_parents.json", parents)
    boot = parent_bootstrap(parents, DEVELOPMENT_NOISE)
    points, details, measures = [], [], []
    for grid in DEV_GRIDS:
        status("native_zero_shot", grid=grid_name(grid))
        panel = development_panel(parents, grid)
        methods = {}
        for name, wave in (("raw", panel.raw), ("clean", panel.clean)):
            started = perf_counter()
            methods[name] = panel.score(name, wave, pool)
            measures.append(dict(grid=grid_name(grid), method=name, inference_seconds=0.,
                                 score_seconds=perf_counter()-started, records=len(wave)))
        for seed, model in hot.items():
            name = hot_name(seed)
            started = perf_counter()
            wave = predict(model, panel.raw, panel.obs["sigma"], grid[0], batch=16)
            check(np.array_equal(wave[~panel.support], panel.raw[~panel.support]),
                  "Zero-shot identity fallback changed")
            inferred = perf_counter()
            methods[name] = panel.score(name, wave, pool)
            measures.append(dict(grid=grid_name(grid), method=name, inference_seconds=inferred-started,
                                 score_seconds=perf_counter()-inferred, records=len(wave)))
        points.extend(summarize_native(panel, methods, boot))
        details.extend(row for rows in methods.values() for row in rows)
        print(f"Zero-shot {grid_name(grid)}, support {panel.support.sum()}/{len(panel.raw)}: " +
              ", ".join(f"{name} {sum(r['complete'] for r in rows)}" for name, rows in methods.items()),
              flush=True)
    files = [destination / name for name in ("zero_shot_native_dev_summary.csv",
                                              "zero_shot_native_dev_by_id.csv", "timing.csv")]
    for path, rows in zip(files, (points, details, measures), strict=True):
        write_csv(path, rows)
    product = dict(replay=replay_product, grids=len(DEV_GRIDS), records=len(details),
                   files=source_hashes([*files, DATA / "development_parents.json",
                                        destination / "anchor_replay.json",
                                        destination / "anchor_waveforms.csv", destination / "anchor_modal.csv"]))
    write_json(baseline, product)
    return product


def anchors(models, destination, pool, teacher_pairs=(), archives=None):
    entry, obs, data, meta = development_data()
    paths = archived_control_paths()
    if archives:
        paths.update(archives)
    with module_options(v7_evaluate, RUN=RUN):
        for name, (model, spec) in models.items():
            wave = predict(model, obs["raw"], obs["sigma"], ANCHOR[0])
            receipt = v7_evaluate.score_one("dev", name, data, meta, wave,
                                           dict(model=spec, truth=entry["truth"], observed=entry["observed"]), pool)
            check(not receipt["failed"], f"Unresolved development scores: {name}")
            paths[name] = [RUN / "score" / "dev" / name]
    ledger = Ledger("dev", paths)
    boot = Bootstrap(ledger)
    outcomes, rows, ids = {}, [], []
    pairs = list(teacher_pairs)
    methods = {name: spec["seed"] for name, (_, spec) in models.items()}
    if archives:
        methods.update({name: int(name.split("_")[-2]) for name in archives})
    for name, seed in methods.items():
        point = engineering_points(ledger, name)
        check(point["near_scored"] == point["near_records"] == 384, "Changed anchor panel denominator")
        hot, direct = hot_name(seed), f"U_{seed}"
        outcomes[name] = dict(seed=seed, **point, versus_hot=paired(ledger, boot, name, hot),
                              versus_u=paired(ledger, boot, name, direct))
        pairs.extend(((seed, name, hot), (seed, name, direct)))
    for seed, a, b in pairs:
        for key in ("complete", "zero_poles", "peak_frf_relative_2hz", "off_frf_relative_2hz"):
            rows.append(dict(seed=seed, method=a, reference=b, metric=key, **paired(ledger, boot, a, b, key)))
        ids.extend(by_id(seed, ledger, a, b))
    write_json(destination / "anchor_decision.json", outcomes)
    write_csv(destination / "anchor_summary.csv", [
        dict(method=name, seed=p["seed"], complete=p["near_complete"], total=384,
             gates=sum(p["gates"].values()), zero_poles=p["zero_stable_poles"], off_frf=p["off_frf"],
             delta_hot=p["versus_hot"]["mean"], hot_lo=p["versus_hot"]["decision_lo"],
             hot_hi=p["versus_hot"]["decision_hi"], delta_u=p["versus_u"]["mean"])
        for name, p in outcomes.items()
    ])
    write_csv(destination / "anchor_paired.csv", rows)
    write_csv(destination / "anchor_by_id.csv", ids)
    return {"points": outcomes, "pairs": rows}


def cross_development(models, destination, pool):
    parents = read_json(DATA / "development_parents.json")
    raw_table = load_csv(COMPARISON / "zero_shot" / "zero_shot_native_dev_summary.csv")
    table = {(r["method"], int(r["fs"]), int(r["n"])): r for r in raw_table}
    details, summaries = [], []
    for grid in DEV_GRIDS:
        if grid == ANCHOR:
            continue
        panel = development_panel(parents, grid)
        status("scoring_cross_development", grid=grid_name(grid), methods=list(models))
        for name, (model, spec) in models.items():
            before = state_digest(model.state_dict())
            wave = predict(model, panel.raw, panel.obs["sigma"], grid[0], batch=16)
            check(before == state_digest(model.state_dict()), "Predictions mutated a frozen state")
            rows = panel.score(name, wave, pool)
            details.extend(rows)
            got = parent_metric(rows, "complete").mean()
            hot = table[(hot_name(spec["seed"]), *grid)]
            raw = table[("raw", *grid)]
            front, tail = (gain_mean(rows, f"{key}_gain_db") for key in ("front", "tail"))
            zero = float(parent_metric(rows, "zero_poles").mean())
            delta_zero = zero-float(raw["zero_rate"])
            summaries.append(dict(method=name, seed=spec["seed"], fs=grid[0], n=grid[1],
                                  records=len(rows), complete=int(got*len(rows)+.5), rate=float(got),
                                  raw_delta=got-float(raw["complete_rate"]), delta_hot=got-float(hot["complete_rate"]),
                                  front_gain_db=front, tail_gain_db=tail, zero_rate=zero, zero_delta_raw=delta_zero,
                                  off_relative=gain_mean(rows, "off_relative"),
                                  protection=min(front, tail) >= -1. and delta_zero <= .03))
    write_csv(destination / "cross_dev.csv", summaries)
    write_csv(destination / "cross_dev_by_id.csv", details)
    return summaries


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    from v14b_common import configure, hot_models
    from v14_model import NativePotential
    from v5_train import exclusive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    with exclusive(RUN), ProcessPoolExecutor(max_workers=options.workers) as pool:
        legacy, _ = hot_models(configure())
        hot = {seed: NativePotential(model).eval().requires_grad_(False) for seed, model in legacy.items()}
        zero_shot(hot, pool)
