"""Run the frozen Route 3 FRF reader on ID-aligned prediction archives."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

from v2_support import ACC, ARCHIVE, CUT, DATA, FS, HIST, N, PORTABLE, ROUTE3, RUN, SCALE
from v2_support import np, read_json, read_npz, sha_file, write_json, write_npz


GRID = np.arange(10.0, 220.25, .25)
HISTORICAL = ("q1", "dense", "latest", "noise")
OUT = RUN / "score"


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


@lru_cache(maxsize=1)
def acquisition():
    with np.load(PORTABLE / "run01/ACQUISITION.npz", allow_pickle=False) as source:
        mask = source["fri"]
        force_inv = 1 / (FS * source["unit_force_spectrum"][mask])
    require(np.array_equal(np.fft.rfftfreq(N, 1 / FS)[mask], GRID), "Force grid mismatch")
    return mask, force_inv


@lru_cache(maxsize=1)
def solver():
    sys.path.insert(0, str(PORTABLE / "direct_frf_modal"))
    from solver import fit_frf
    from run_fits import emit_scores
    return fit_frf, emit_scores


class Ledger:
    def __init__(self):
        self.rows = []

    def writerow(self, row):
        self.rows.append(row)


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_panel(name):
    path = (HIST if name in HISTORICAL else DATA) / f"{name}.npz"
    raw = read_npz(path)
    ids = raw["id"].tolist()
    require(len(ids) == len(set(ids)), f"Duplicate IDs for {name}")
    if name == "noise":
        return raw, []
    if name in HISTORICAL:
        recipe = read_json(ROUTE3 / "recipes/frozen_inputs.json")
        rows = recipe["records"][name]
        require(ids == [r["id"] for r in rows], f"Recipe identity differs for {name}")
        if name == "latest":
            for row in rows:
                item = recipe["parents"][row["parent"]]
                selection = item.get("target")
                row["target_frequency"] = None if selection is None else float(
                    item["f"][selection] * np.sqrt(1 - item["z"][selection]**2)
                )
        return raw, rows
    if name.startswith("blind"):
        frozen = read_json(RUN / "freeze.json")
        require(frozen["data_seal_sha256"] == sha_file(RUN / "data_seal.json"), "Blind split seal mismatch")
        truth_path = DATA / f"{name}_truth.npz"
        manifest = read_json(RUN / "data_seal.json")["data"]
        require(all(sha_file(p) == manifest[str(p.resolve())] for p in (path, truth_path)),
                f"Blind split mismatch: {name}")
        meta = read_npz(truth_path)
        require(np.array_equal(meta["id"], raw["id"]) and np.array_equal(meta["sigma"], raw["sigma"]),
                "Blind truth is not paired")
        raw.update(meta)
    rows = []
    for i, n in enumerate(raw["n_modes"]):
        rows.append(dict(
            id=ids[i], panel=name, parent=str(raw["parent"][i]), rep=int(raw["rep"][i]),
            snr=int(raw["snr"][i]), group=str(raw["group"][i]), branch=str(raw["branch"][i]),
            state="on", model="", impulse=float(raw["impulse"][i]),
            fd=raw["fd"][i, :n], alpha=raw["alpha"][i, :n], residues=raw["residues"][i, :n],
        ))
    return raw, rows


def align(data, ids, output, allow_subset=False):
    keys = set(data["id"].tolist())
    require(len(ids) == len(set(ids.tolist())) and set(ids.tolist()).issubset(keys), "Unpaired prediction IDs")
    if not allow_subset:
        require(len(ids) == len(keys), "Incomplete prediction panel")
    require(output.shape == (len(ids), N) and np.isfinite(output).all(), "Invalid prediction arrays")
    index = {record: i for i, record in enumerate(ids.tolist())}
    return np.array([output[index[k]] for k in data["id"] if k in index])


def baseline_archive(name, method, data):
    if method == "raw":
        return data["raw"]
    if method == "clean":
        return data["clean"]
    if method == "lse" and name in HISTORICAL:
        saved = read_npz(ARCHIVE / name / "predictions.npz")
        if name == "noise":
            require(np.array_equal(saved["noisy"], data["raw"]), "Raw noise does not match archive")
            return align(data, saved["id"], saved["prediction"])
        require(np.array_equal(saved["id"], data["id"]) and np.array_equal(saved["sigma"], data["sigma"]),
                "LSE archive does not match inputs")
        return align(data, saved["id"], saved["prediction_normalized"])
    if method == "b0" and name == "q1":
        source = ACC / "run01/Q1/observations/B0.npz"
        require(sha_file(source) == read_json(source.with_suffix(".json"))["prediction_sha256"],
                "B0 archive changed")
        with np.load(source, allow_pickle=False) as saved:
            index = {k: i for i, k in enumerate(saved["query_id"])}
            idx = [index[k] for k in data["id"]]
            require(saved["valid"][idx, 1].all(), "An archival Q1 B0 query is invalid")
            return saved["denoised"][idx, 1]
    if method == "b0" and name == "dense":
        saved = read_npz(ACC / "dense_modal_pilot/predictions/confirm.npz")
        require(np.array_equal(saved["raw"], data["raw"]), "Dense B0 observations differ")
        return align(data, saved["parent"], saved["frozen"])
    saved = read_npz(RUN / "predictions" / name / f"{method}.npz")
    sigma = {key: float(sd) for key, sd in zip(data["id"], data["sigma"], strict=True)}
    require(all(sigma[key] == sd for key, sd in zip(saved["id"], saved["sigma"], strict=True)),
            "Prediction noise scales are not aligned")
    return align(data, saved["id"], saved["prediction_normalized"])


def frf(signals, impulses, replay_scale_order=False):
    mask, inverse_force = acquisition()
    return np.fft.rfft(np.asarray(signals, dtype=float), axis=-1)[..., mask] * (
        SCALE * inverse_force[None, :] / impulses[:, None] if replay_scale_order
        else inverse_force[None, :] * (SCALE / impulses[:, None])
    )


def modal_job(item):
    row, method, h, ref = item
    fit_frf, emit_scores = solver()
    start = perf_counter()
    ledgers = [Ledger(), Ledger(), Ledger()]
    try:
        result = fit_frf(GRID, h)
        emit_scores(dict(row, frfs={method: h, "clean": ref}), method, result, ledgers)
        measures = ledgers[0].rows[0]
        measures["modal_seconds"] = perf_counter() - start
        target = row.get("target_frequency")
        if target is not None:
            measures["target_band_pole"] = int(np.any(abs(result["fd_hz"] - target) <= 1))
        return row["id"], measures, ledgers[1].rows, ledgers[2].rows
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
        return row["id"], {"modal_failure": f"{type(error).__name__}: {error}"}, [], []


def snr(energy, error):
    return float(10*np.log10(energy/error)) if energy > 0 and error > 0 else None


def wave_rows(meta, method, data, output, h, ref):
    clean = data["clean"].astype(float)
    raw = data["raw"].astype(float)
    error = (output.astype(float) - clean)**2
    rawerror = (raw - clean)**2
    energy = clean**2
    for i, r in enumerate(meta):
        row = {k: r[k] for k in ("id", "panel", "parent", "rep", "snr", "group", "branch", "state")}
        row.update(method=method, modes=len(r["fd"]), min_gap_hz=(
            float(np.min(np.diff(np.sort(r["fd"])))) if len(r["fd"]) > 1 else None
        ), sigma=float(data["sigma"][i]))
        for name, sl in (("full", slice(None)), ("prefix", slice(CUT)), ("suffix", slice(CUT, None))):
            mse = float(error[i, sl].mean())
            row[f"mse_{name}"] = mse
            row[f"snr_{name}"] = snr(energy[i, sl].mean(), mse)
            row[f"worse_{name}"] = int(mse > rawerror[i, sl].mean() * (1+1e-13))
        norm = np.linalg.norm(ref[i])
        row["signal_frf_rel"] = float(np.linalg.norm(h[i] - ref[i]) / norm) if norm else None
        yield row


def parent_mean(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        if row.get(key) not in (None, ""):
            grouped[row["parent"]].append(float(row[key]))
    return np.mean([np.mean(v) for v in grouped.values()]).item() if grouped else None


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["group"], row["snr"], row["state"])].append(row)
    for (method, group, snr_db, state), section in sorted(grouped.items()):
        modal = [r for r in section if "complete" in r]
        result = dict(method=method, group=group, snr=snr_db, state=state, observations=len(section),
                      parents=len({r["parent"] for r in section}), modal_rows=len(modal),
                      modal_failures=sum("modal_failure" in r for r in section))
        for k in ("snr_full", "snr_prefix", "snr_suffix", "mse_full", "mse_prefix", "worse_prefix",
                  "signal_frf_rel", "complete", "hit", "extra", "any_extra", "target_band_pole"):
            result[k] = parent_mean(section, k)
        for k in ("n_truth", "hit", "complete", "extra"):
            result[f"{k}_count"] = sum(r[k] for r in modal)
        yield result


def hist_scores(name, method):
    label = {"raw": "raw", "b0": "learned", "lse": "route3"}.get(method)
    if label is None or name not in ("q1", "dense", "latest"):
        return None
    rows = load_csv(ARCHIVE / name / "records.csv")
    return {row["id"]: row for row in rows if row["arm"] == label}


def score(name, method, modal_indices=None, workers=8, out=None, historical_cache=False,
          loaded=None, pool=None, output=None):
    begin = perf_counter()
    raw, meta = load_panel(name) if loaded is None else loaded
    pred = baseline_archive(name, method, raw) if output is None else align(raw, raw["id"], output)
    out = out or OUT / name / method
    if name == "noise":
        rng = {}
        for key, cut in (("full", 0), ("suffix", CUT)):
            a = pred[:, cut:].astype(float)
            b = raw["raw"][:, cut:].astype(float)
            rng[key] = np.sum(a*a, axis=1) / np.sum(b*b, axis=1)
        rows = [dict(id=key, full=float(a), suffix=float(b)) for key, a, b
                in zip(raw["id"], rng["full"], rng["suffix"], strict=True)]
        write_csv(out / "records.csv", rows)
        summary = {key: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95)),
                         "mean": float(v.mean())} for key, v in rng.items()}
        write_json(out / "summary.json", {"count": len(rows), **summary})
        return rows
    impulses = np.array([r["impulse"] for r in meta])
    ref = frf(raw["clean"], impulses, name == "dense")
    h = frf(pred, impulses, name == "dense")
    rows = list(wave_rows(meta, method, raw, pred, h, ref))
    indices = list(range(len(rows))) if modal_indices is None else list(modal_indices)
    lut = {row["id"]: row for row in rows}
    modes, poles = [], []
    archive = hist_scores(name, method) if historical_cache else None
    if archive:
        archive_poles = defaultdict(list)
        if name == "latest":
            label = {"raw": "raw", "lse": "route3"}[method]
            for pole in load_csv(ARCHIVE / name / "poles.csv"):
                if pole["arm"] == label:
                    archive_poles[pole["id"]].append(float(pole["fd_hz"]))
        for i in indices:
            row = rows[i]
            if row["id"] in archive:
                refrow = archive[row["id"]]
                row.update({k: int(refrow[k]) for k in ("complete", "n_truth", "hit", "miss", "extra", "any_extra")
                            if refrow.get(k) not in ("", None)})
                row["modal_source"] = "frozen_archive"
                target = meta[i].get("target_frequency")
                if target is not None:
                    row["target_band_pole"] = int(any(abs(f-target) <= 1 for f in archive_poles[row["id"]]))
    elif indices:
        jobs = ((meta[i], method, h[i], ref[i]) for i in indices)

        def aggregate(results):
            for j, (key, measures, hits, locations) in enumerate(results, 1):
                lut[key].update(measures)
                modes.extend(dict(id=key, **item) for item in hits)
                poles.extend(dict(id=key, **item) for item in locations)
                if j % 256 == 0:
                    print(name, method, "modal", j, "/", len(indices), flush=True)

        if pool is not None:
            aggregate(pool.map(modal_job, jobs, chunksize=4))
        elif workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                aggregate(executor.map(modal_job, jobs, chunksize=4))
        else:
            aggregate(map(modal_job, jobs))
    write_csv(out / "records.csv", rows)
    write_csv(out / "summary.csv", list(summarize(rows)))
    write_csv(out / "modes.csv", modes)
    write_csv(out / "poles.csv", poles)
    complete = sum("complete" in row for row in rows)
    failure = sum("modal_failure" in row for row in rows)
    write_json(out / "audit.json", {"observations": len(rows), "modal_requested": len(indices),
                                   "modal_completed": complete, "modal_failure": failure,
                                   "archival_scores": bool(archive), "seconds": perf_counter() - begin})
    return rows


def preflight():
    raw, meta = load_panel("q1")
    reference = {m: hist_scores("q1", m) for m in ("raw", "lse", "b0")}
    near = [i for i, r in enumerate(meta) if r["snr"] == 10 and r["group"] == "near"]
    early = [i for i, r in enumerate(meta) if r["snr"] == 20]
    require(len(near) == 310 and len(early) == 1230, "Original Q1 denominators changed")
    idx = near[::39] + early[::155]
    report = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for method in ("raw", "lse", "b0"):
            begin = perf_counter()
            rows = score("q1", method, idx, out=RUN/"preflight"/method, pool=pool, loaded=(raw, meta))
            old = reference[method]
            for i in idx:
                for key in ("complete", "n_truth", "hit", "extra"):
                    require(rows[i].get(key) == int(old[rows[i]["id"]][key]),
                            f"Historical reader mismatch {method}/{rows[i]['id']}/{key}")
                archive_rel = float(old[rows[i]["id"]]["signal_frf_rel"])
                require(np.isclose(rows[i]["signal_frf_rel"], archive_rel, rtol=1e-7, atol=1e-9),
                        f"Historical FRF mismatch {method}/{rows[i]['id']}")
            report[method] = dict(refit_rows=len(idx), seconds=perf_counter()-begin,
                q1_20_prefix=parent_mean([rows[i] for i in early], "snr_prefix"),
                q1_near_complete=sum(int(old[rows[i]["id"]]["complete"]) for i in near),
                q1_near_hit=sum(int(old[rows[i]["id"]]["hit"]) for i in near))
    require(round(report["raw"]["q1_20_prefix"],2)==31.24 and round(report["lse"]["q1_20_prefix"],2)==25.39,
            "Historical front SNR did not reproduce")
    require(report["b0"]["q1_near_complete"]==72 and report["b0"]["q1_near_hit"]==199
            and report["lse"]["q1_near_complete"]==0, "Historical modal counts changed")
    score("noise", "lse", out=RUN/"preflight"/"noise")
    control = read_json(RUN/"preflight"/"noise"/"summary.json")
    require(round(control["suffix"]["median"]*100,3)==1.279 and round(control["suffix"]["p95"]*100,3)==2.849,
            "Historical LSE noise ratio did not reproduce")
    write_json(RUN / "preflight" / "passed.json", {"q1": report, "noise": control, "modal_refits": len(idx)*3})
    print("reference preflight passed", report, flush=True)


if __name__ == "__main__":
    preflight()
