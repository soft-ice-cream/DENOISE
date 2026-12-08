"""Predict and score v7 arms on the v6 development data with the same Route 3 reader."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from v7_common import (
    ARMS, DICTIONARIES, PROTOCOL, RUN, SCREEN_COUNT, SEEDS, SNAPSHOTS, STEPS, V6,
    check, configure, entries, folder, frozen_json, np, read_json, setup, sha_file,
    source_hashes, support, verify_file, verify_sources, write_csv, write_json,
)
from v7_model import DictionaryStudent, SpectralHead, read_banks
from v7_train import origin
from v6_common import BASELINES, LEVELS, read_npz, write_npz
from v6_evaluate import data_for
from v6_analysis import Bootstrap, Ledger as V6Ledger, engineering_points, paired, success_pairs
from v5_analysis import support_tables
from v5_model import make_model, student_prediction
from v5_train import exclusive
from v4_train import state_digest
from v3_data import metadata
from v3_scoring import _matched_rows
from v3_stats import IDENTITY, METRICS, gap_table, modal_summary, numeric
from v2_score import load_csv
import torch


def method_name(arm, seed, step=STEPS):
    if step == 0:
        return f"origin_{seed}"
    suffix = "" if step == STEPS else f"_s{step:05d}"
    return f"{arm}_{seed}{suffix}"


def leaf(seed, arm, step):
    run = folder(seed)
    path = run / arm / f"step_{step:05d}.pt"
    receipt = read_json(run / "result.json")
    digest = receipt["snapshots"][str(path.relative_to(run))]
    verify_file(path, digest)
    result = torch.load(path, map_location="cpu", weights_only=True)
    check((result["format"], result["phase"], result["seed"], result["arm"], result["step"]) ==
          ("v7", "continuation", seed, arm, step) and result["protocol_sha256"] == sha_file(PROTOCOL),
          "Incorrect inference endpoint")
    return result["state"], dict(leaf_sha256=digest, file=str(path), seed=seed, arm=arm,
                                 continuation_step=step, origin_sha256=receipt["config"]["origin_sha256"])


class DevelopmentModels:
    def __init__(self, seed, device):
        self.seed = seed
        self.device = device
        start = origin(seed)
        self.base = make_model("U", seed, device=device).eval().requires_grad_(False)
        self.base.load_state_dict(start["state"])
        receipt = read_json(folder(seed) / "result.json")
        check(state_digest(self.base.state_dict()) == receipt["config"]["frozen_backbone"],
              "The inference backbone differs from the training backbone")
        self.banks, _ = read_banks(device)

    def load(self, arm, step):
        state, spec = leaf(self.seed, arm, step)
        if arm in DICTIONARIES:
            head = SpectralHead(self.banks[arm], self.seed)
            head.load_state_dict(state)
            model = DictionaryStudent(self.base, head)
        else:
            model = make_model("U", self.seed, device=self.device)
            model.load_state_dict(state)
        return model.eval().requires_grad_(False), spec


def forecast(split, name, model, observations, provenance):
    path = RUN / "predictions" / split / f"{name}.npz"
    sidecar = path.with_suffix(".json")
    source = {**provenance, "readout": sha_file(PROTOCOL), "forecast_code": sha_file(Path(__file__))}
    if sidecar.is_file():
        info = read_json(sidecar)
        check(info["provenance"] == source, f"Prediction provenance drift: {split}/{name}")
        verify_file(path, info["sha256"])
        archive = read_npz(path)
        check(all(np.array_equal(archive[key], observations[key]) for key in ("id", "sigma")),
              f"{split}/{name} observation alignment")
        return archive["prediction"], info
    wave = student_prediction(model, observations)
    fallback = ~support(observations["sigma"])
    check(wave.shape == observations["raw"].shape and wave.dtype == np.float32 and
          np.isfinite(wave).all() and np.array_equal(wave[fallback], observations["raw"][fallback]),
          f"Invalid deployment waveform: {split}/{name}")
    write_npz(path, id=observations["id"], sigma=observations["sigma"], prediction=wave)
    info = dict(provenance=source, sha256=sha_file(path), records=len(wave), fallback=int(fallback.sum()))
    write_json(sidecar, info)
    return wave, info


def score_one(split, name, data, meta, wave, provenance, pool, trace=False):
    run = RUN / "score" / split / name
    path = run / "audit.json"
    if path.is_file():
        audit = read_json(path)
        check(audit["provenance"] == provenance and trace == audit["trace"],
              f"Score provenance drift: {split}/{name}")
        if not audit["failed"]:
            verify_sources(audit["files"])
            return audit
    start = perf_counter()
    records, modes, poles, stability, retries, failures, total = _matched_rows(meta, data, name, wave, pool, trace)
    completed = sum("complete" in row for row in records)
    check(len(records) == len(wave) and total == completed+len(failures), "Incomplete score accounting")
    files = []
    for key, rows in (("records", records), ("modes", modes), ("poles", poles),
                      ("stable_trace", stability), ("retries", retries)):
        if rows:
            file = run / f"{key}.csv"
            write_csv(file, rows)
            files.append(file)
    result = dict(provenance=provenance, observations=len(records), modal_requested=total,
                  modal_completed=completed, failed=failures, retries=retries, trace=trace,
                  files=source_hashes(files), seconds=perf_counter()-start)
    write_json(path, result)
    print(f"Scored {split}/{name}: {completed}/{total}, {result['seconds']:.1f}s", flush=True)
    return result


class Ledger(V6Ledger):
    """Use verified rows from v6 and v7 in the original paired parent analysis."""

    def __init__(self, split, locations):
        self.methods, self.values, self.audit = tuple(locations), {}, []
        for name, paths in locations.items():
            index = {}
            for path in paths:
                audit_path = path / "audit.json"
                receipt = read_json(audit_path)
                file = path / "records.csv"
                verify_file(file, receipt["files"][str(file)])
                scores = load_csv(file)
                scored = sum(bool(row.get("complete")) for row in scores)
                expected = sum(row["snr"] == "10" for row in scores)
                check(len(scores) == receipt["observations"] and scored == receipt["modal_completed"] and
                      expected == receipt["modal_requested"] == scored+len(receipt["failed"]),
                      f"Route 3 accounting failed for {name}")
                self.audit.append(dict(split=split, method=name, panel=path.parent.name,
                                       observations=len(scores), requested=expected, completed=scored,
                                       failed=len(receipt["failed"]), audit_sha256=sha_file(audit_path)))
                for row in scores:
                    check(row["id"] not in index, f"Duplicate score ID for {name}")
                    index[row["id"]] = row
            if not self.values:
                self.ids = sorted(index)
                self.meta = {key: np.asarray([index[record][key] for record in self.ids]) for key in IDENTITY}
            check(set(self.ids) == set(index), f"Observation sets differ for {name}")
            aligned = [index[record] for record in self.ids]
            check(all(np.array_equal(self.meta[key], [row[key] for row in aligned]) for key in IDENTITY),
                  "Score metadata changed")
            self.values[name] = {key: numeric(aligned, key) for key in (*METRICS, "snr_suffix")}
        self.positions = {}
        for level in LEVELS:
            rows = np.flatnonzero(self.meta["snr"] == str(level))
            rows = rows[np.lexsort((self.meta["rep"][rows], self.meta["parent"][rows]))].reshape(-1, 2)
            check((self.meta["rep"][rows] == ("0", "1")).all() and
                  np.array_equal(self.meta["parent"][rows[:, 0]], self.meta["parent"][rows[:, 1]]),
                  "Noise replicates are misaligned")
            self.positions[level] = rows
        first = self.positions[10][:, 0]
        self.parents = self.meta["parent"][first]
        self.family = self.meta["group"][first]
        self.branch = self.meta["branch"][first]
        self.gap = numeric([{"gap": value} for value in self.meta["min_gap_hz"][first]], "gap")
        self.support = support(self.meta["sigma"])
        check(len(self.parents) == len(set(self.parents)) and all(
            np.array_equal(self.parents, self.meta["parent"][rows[:, 0]]) for rows in self.positions.values()),
            "Physical parents differ across noise levels")


def score_development(seed, device, workers):
    models = DevelopmentModels(seed, device)
    entry = entries("dev")["dev"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("dev", "trajectory"):
            data = data_for(split, entry, truth=True)
            meta = metadata(split, data)
            if split == "dev":
                requests = [("continue", 0), *((arm, STEPS) for arm in ARMS)]
            else:
                requests = [("continue", 0), *((arm, step) for arm in ARMS for step in SNAPSHOTS[1:])]
            for arm, step in requests:
                name = method_name(arm, seed, step)
                model, spec = models.load(arm, step)
                wave, receipt = forecast(split, name, model, data, {**spec, "entry": entry["observed"]})
                provenance = dict(prediction=receipt, truth=entry["truth"])
                score_one(split, name, data, meta, wave, provenance, pool, trace=split=="dev")


def decisions(seed):
    output = RUN / "comparison" / f"seed_{seed}"
    start = method_name("continue", seed, 0)
    names = {arm: method_name(arm, seed) for arm in ARMS}
    archive = {name: [V6 / "score/dev" / name] for name in (*BASELINES, "U_F_17")}
    ledger = Ledger("dev", {**archive, **{name: [RUN / "score/dev" / name] for name in (start, *names.values())}})
    boot = Bootstrap(ledger)
    flags = {name: engineering_points(ledger, name) for name in ledger.methods}
    check(len(ledger.parents) == 512 and flags["P"]["near_complete"] == 189 and
          flags["U_F_17"]["near_complete"] == 35 and flags["b0"]["near_complete"] == 80 and
          flags["T0"]["near_complete"] == 92, "Published baseline totals changed")
    failures = sum(row["failed"] for row in ledger.audit)
    check(failures == 0, f"Unresolved Route 3 failures: {failures}")
    if seed == 17:
        check(all(np.array_equal(ledger.values[start][key], ledger.values["U_F_17"][key], equal_nan=True)
                  for key in ledger.values[start]), "Seed 17 starting metrics changed")

    comparisons = [(name, ref) for name in names.values() for ref in (start, "P", "b0", "T0")]
    comparisons.extend((names[a], names[b]) for a, b in
                       (("physical", "continue"), ("rotated", "continue"), ("physical", "rotated")))
    contrasts = [dict(method=name, reference=ref, metric=metric, **paired(ledger, boot, name, ref, metric))
                 for name, ref in comparisons for metric in
                 ("complete", "zero_poles", "off_frf_relative_2hz", "peak_frf_relative_2hz")]
    near_intervals = {(row["method"], row["reference"]): row for row in contrasts if row["metric"] == "complete"}
    pairs = list(success_pairs(ledger))
    all_pairs = {row["method"]: row for row in pairs if row["subset"] == "all"}
    qualified = [arm for arm, name in names.items() if flags[name]["engineering"] and
                 flags[name]["near_complete"] >= SCREEN_COUNT]
    selected = None
    if qualified:
        if "continue" in qualified:
            superior = [arm for arm in qualified if arm != "continue" and
                        near_intervals[names[arm], names["continue"]]["decision_lo"] > 0.]
            eligible = superior or ["continue"]
        else:
            eligible = qualified
        selected = max(eligible, key=lambda arm: flags[names[arm]]["near_complete"])
    start_point = flags[start]
    shape_trigger = not qualified and all(
        flags[name]["off_frf"] < start_point["off_frf"] and
        flags[name]["near_complete"]-start_point["near_complete"] < 12 and
        all_pairs[name]["both"]-all_pairs[start]["both"] < 12 and
        start_point["zero_stable_poles"]-flags[name]["zero_stable_poles"] < 12
        for name in names.values())
    physical_evidence = all(
        near_intervals[names["physical"], names[ref]]["decision_lo"] > 0.
        for ref in ("continue", "rotated"))
    repeated = None
    if seed != 17:
        previous = read_json(RUN / "comparison/seed_17/decision.json")
        repeated = previous["selected"] if previous["selected"] in qualified else None
        physical_evidence &= previous["physical_advantage"]
    decision = dict(
        seed=seed, qualified=qualified, selected=selected, fixed_seed_17_selection_repeated=repeated,
        physical_advantage=physical_evidence, shape_objective_trigger=shape_trigger,
        screen_count=SCREEN_COUNT, flags=flags, teacher_pairs=all_pairs,
        primary_contrasts=list(near_intervals.values()), score_failures=failures,
        records=384, physical_parents=192, protocol_sha256=sha_file(PROTOCOL),
    )
    coverage, domains, fronts = support_tables(ledger)
    for label, rows in (("summary", modal_summary(ledger)), ("near_gap", gap_table(ledger)),
                        ("prefix20", fronts), ("score_audit", ledger.audit), ("domain_coverage", coverage),
                        ("domain_comparison", domains), ("paired", contrasts), ("teacher_pairing", pairs)):
        write_csv(output / f"{label}.csv", rows)
    traj_names = [start, *(method_name(arm, seed, step) for arm in ARMS for step in SNAPSHOTS[1:])]
    trajectory = Ledger("trajectory", {name: [RUN / "score/trajectory" / name] for name in traj_names})
    check(len(trajectory.parents) == 112 and not any(item["failed"] for item in trajectory.audit),
          "Trajectory ledger incomplete")
    write_csv(output / "trajectory.csv", modal_summary(trajectory))
    write_csv(output / "trajectory_audit.csv", trajectory.audit)

    frozen_json(output / "decision.json", decision)
    print(f"Seed {seed} arm counts: {[(arm, flags[name]['near_complete']) for arm, name in names.items()]}; "
          f"qualified={qualified}, selected={selected}, repeated={repeated}", flush=True)
    return decision


def evaluate(seed, device, workers):
    with exclusive(RUN / "comparison" / f"seed_{seed}"):
        score_development(seed, device, workers)
        return decisions(seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    setup()
    evaluate(args.seed, configure(), args.workers)
