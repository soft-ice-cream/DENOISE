"""Paired parent-level inference, development selection and final decisions."""

import argparse
from pathlib import Path

from v3_common import (
    ARMS, BOOT_SAMPLES, BOOT_SEED, DATA_SEAL, FAMILIES, FREEZE, MARGINS, PLAN, PROGRAM, RUN,
    SEEDS, V2, V2_EXPECTED, check, checkpoint_file, np, read_json, sha_file, source_hashes,
    verify_sources, write_csv, write_json,
)
from v3_data import panel_names
from v3_eval import BARRIER, arm_names, frozen_manifest
from v3_scoring import archived_score_rows


MODAL = ("n_truth", "n_est", "hit", "miss", "extra", "complete", "any_extra", "zero_poles")
WAVE = ("snr_full", "snr_prefix", "mse_full", "signal_frf_rel")
REGIONAL = tuple(f"{band}_{value}_{width}hz" for band in ("peak", "off") for width in (2, 5)
                 for value in ("frf_relative", "frf_rms", "clean_energy", "amplitude_rms", "phase_rms"))
METRICS = (*MODAL, *WAVE, *REGIONAL)
IDENTITY = ("id", "parent", "group", "branch", "rep", "snr", "sigma", "min_gap_hz")
GROUP_LEVELS = [(group, 10) for group in FAMILIES]
GROUP_LEVELS.extend((group, level) for group in FAMILIES for level in (5, 20))


def numeric(rows, key):
    return np.fromiter((float(r[key]) if r.get(key) not in (None, "") else np.nan for r in rows),
                       dtype=np.float64, count=len(rows))


class Ledger:
    def __init__(self, split, methods):
        self.split = split
        self.methods = methods
        panels = panel_names(split)
        self.ids, self.meta, self.values, self.audit = [], {}, {}, []
        for method in methods:
            all_rows = []
            for panel in panels:
                audit_path = RUN/"score"/panel/method/"audit.json"
                audit = read_json(audit_path)
                verify_sources(audit["outputs"])
                self.audit.append({
                    "panel": panel, "method": method, "observations": audit["observations"],
                    "modal_requested": audit["modal_requested"], "modal_completed": audit["modal_completed"],
                    "modal_failed": len(audit["modal_failed"]), "audit_sha256": sha_file(audit_path),
                })
                all_rows.extend(archived_score_rows(panel, method))
            index = {r["id"]: r for r in all_rows}
            check(len(index) == len(all_rows), f"Duplicate observation: {split}/{method}")
            if len(self.ids) == 0:
                self.ids = sorted(index)
                self.meta = {key: np.array([index[i][key] for i in self.ids]) for key in IDENTITY}
            check(len(index) == len(self.ids) and set(index) == set(self.ids), "Score IDs do not align")
            aligned = [index[i] for i in self.ids]
            check(all(np.array_equal(self.meta[key], np.array([r[key] for r in aligned]))
                      for key in IDENTITY), f"Identity, sigma or metadata changed for {method}")
            self.values[method] = {key: numeric(aligned, key) for key in METRICS}
        self.positions = {}
        for level in (5, 10, 20):
            idx = np.flatnonzero(self.meta["snr"] == str(level))
            idx = idx[np.lexsort((self.meta["rep"][idx], self.meta["parent"][idx]))].reshape(-1, 2)
            check(np.array_equal(self.meta["parent"][idx[:, 0]], self.meta["parent"][idx[:, 1]])
                  and (self.meta["rep"][idx] == np.array(["0", "1"])).all(),
                  "Missing or misaligned parent noise replicates")
            self.positions[level] = idx
        self.parents = self.meta["parent"][self.positions[10][:, 0]]
        self.family = self.meta["group"][self.positions[10][:, 0]]
        self.branch = self.meta["branch"][self.positions[10][:, 0]]
        self.gap = numeric([{"gap": v} for v in self.meta["min_gap_hz"][self.positions[10][:, 0]]], "gap")
        check(len(set(self.parents.tolist())) == len(self.parents)
              and all(np.array_equal(self.parents, self.meta["parent"][idx[:, 0]])
                      for idx in self.positions.values()), "Repeated or missing parents across SNR")

    def parent_values(self, method, key, level=10):
        return self.values[method][key][self.positions[level]].mean(1)


class Bootstrap:
    def __init__(self, ledger):
        rng = np.random.default_rng(BOOT_SEED)
        self.blocks = {}
        for group in FAMILIES:
            for branch in sorted(set(ledger.branch[ledger.family == group])):
                selected = np.flatnonzero((ledger.family == group) & (ledger.branch == branch))
                idx = rng.integers(0, len(selected), size=(BOOT_SAMPLES, len(selected)), dtype=np.int32)
                self.blocks[group, branch] = (selected, idx)

    def interval(self, values, group=None, tail=.025, zero_bound=0.):
        blocks = [(selected, idx) for (family, _), (selected, idx) in self.blocks.items()
                  if group is None or family == group]
        n = sum(len(rows) for rows, _ in blocks)
        if any(not np.isfinite(values[rows]).all() for rows, _ in blocks):
            return dict(parents=n, paired_records=2*n, mean=None, lo=None, hi=None,
                        decision_lo=None, decision_hi=None, rare_zero_bound=None)
        family_count = {family: sum(len(rows) for (key, _), (rows, _) in self.blocks.items() if key == family)
                        for family in FAMILIES}
        strata = [(rows, idx, len(rows)/n if group else
                   len(rows)/(len(FAMILIES)*family_count[family]))
                  for (family, _), (rows, idx) in self.blocks.items() if group is None or family == group]
        draws = np.zeros(BOOT_SAMPLES)
        mean = 0.
        for rows, idx, weight in strata:
            observed = values[rows]
            mean += weight*float(observed.mean())
            if np.all(observed == observed[0]):
                draws += weight*observed[0]
            else:
                draws += weight*observed[idx].mean(axis=1)
        lo, hi = np.quantile(draws, [tail, 1-tail])
        bound = None
        if zero_bound and all(np.all(values[rows] == 0) for rows, _, _ in strata):
            bound = float(zero_bound*sum(weight*(1-(tail/len(strata))**(1/len(rows)))
                                         for rows, _, weight in strata))
        return dict(parents=n, paired_records=2*n, mean=mean, lo=float(lo), hi=float(hi),
                    decision_lo=-bound if bound is not None else float(lo),
                    decision_hi=bound if bound is not None else float(hi), rare_zero_bound=bound)


def endpoint_vectors(ledger, method):
    return {
        "near": (ledger.parent_values(method, "complete")-ledger.parent_values("b0", "complete"), "near", "b0"),
        "singleton": (ledger.parent_values(method, "any_extra")-ledger.parent_values("raw", "any_extra"),
                      "singleton", "raw"),
        "separated": (ledger.parent_values(method, "any_extra")-ledger.parent_values("raw", "any_extra"),
                       "separated", "raw"),
        "prefix": (ledger.parent_values(method, "snr_prefix", 20)-ledger.parent_values("raw", "snr_prefix", 20),
                   None, "raw"),
    }


def family_mean(ledger, vec, group=None):
    families = (group,) if group else FAMILIES
    values = [vec[ledger.family == family] for family in families]
    return float(np.mean([v.mean() for v in values])) if all(np.isfinite(v).all() for v in values) else None


def modal_summary(ledger):
    result = []
    for method in ledger.methods:
        for family, level in GROUP_LEVELS:
            idx = ledger.positions[level][ledger.family == family]
            n = len(idx)
            row = dict(method=method, family=family, snr=level, parents=n, records=2*n)
            for key in METRICS:
                values = ledger.values[method][key][idx].reshape(-1)
                finite = np.isfinite(values)
                row[f"mean_{key}"] = float(values[finite].mean()) if finite.any() else None
                if key in MODAL:
                    row[f"sum_{key}"] = int(values[finite].sum()) if finite.any() else None
            row["modal_scored"] = int(np.count_nonzero(np.isfinite(ledger.values[method]["complete"][idx])))
            result.append(row)
    return result


def factorial(ledger, bootstrap, seeds):
    effects = {
        "B-A": dict(B=1, A=-1), "D-C": dict(D=1, C=-1),
        "C-A": dict(C=1, A=-1), "D-B": dict(D=1, B=-1),
        "mean_loss": dict(B=.5, A=-.5, D=.5, C=-.5),
        "mean_long": dict(C=.5, A=-.5, D=.5, B=-.5),
        "interaction": dict(D=1, C=-1, B=-1, A=1),
    }
    result = []
    for metric in ("complete", "zero_poles", "off_frf_relative_2hz", "peak_frf_relative_2hz"):
        values = {f"{arm}_{seed}": ledger.parent_values(f"{arm}_{seed}", metric)
                  for arm in ARMS for seed in seeds}
        for name, coeff in effects.items():
            per_seed = [sum(sign*values[f"{arm}_{seed}"] for arm, sign in coeff.items()) for seed in seeds]
            average = np.mean(per_seed, axis=0)
            simple = [family_mean(ledger, p, "near") for p in per_seed]
            result.append(dict(metric=metric, contrast=name, seed_means=",".join(map(str, simple)),
                               **bootstrap.interval(average, "near")))
    return result


def gap_table(ledger):
    result = []
    for start, stop in zip((1, 2, 3), (2, 3, 4), strict=True):
        group = (ledger.family == "near") & (ledger.gap >= start)
        group &= (ledger.gap <= stop) if stop == 4 else (ledger.gap < stop)
        idx = ledger.positions[10][group]
        for method in ledger.methods:
            result.append(dict(method=method, gap_lower=start, gap_upper=stop, parents=len(idx),
                               records=2*len(idx), **{
                                   k: float(v.sum()) if k in MODAL else float(v.mean())
                                   for k in ("complete", "hit", "extra", "zero_poles", "off_frf_relative_2hz")
                                   for v in (ledger.values[method][k][idx],)
                                   if v.size and np.isfinite(v).all()}))
    return result


def parent_table(ledger):
    metrics = ("complete", "zero_poles", "hit", "any_extra", "snr_full", "signal_frf_rel",
               "off_frf_relative_2hz", "peak_frf_relative_2hz")
    for method in ledger.methods:
        values = {key: ledger.parent_values(method, key, 10) for key in metrics}
        values["prefix20"] = ledger.parent_values(method, "snr_prefix", 20)
        for i, parent in enumerate(ledger.parents):
            yield dict(method=method, parent=parent, family=ledger.family[i], branch=ledger.branch[i],
                       **{k: float(v[i]) if np.isfinite(v[i]) else None for k, v in values.items()})


def write_comparison(ledger, boot, seeds):
    out = RUN/"comparison"/ledger.split
    write_csv(out/"summary.csv", modal_summary(ledger))
    write_csv(out/"factorial.csv", factorial(ledger, boot, seeds))
    write_csv(out/"near_gap.csv", gap_table(ledger))
    write_csv(out/"parent_metrics.csv", list(parent_table(ledger)))
    write_csv(out/"score_audit.csv", ledger.audit)
    diagnostics = []
    for method in ledger.methods:
        if method in ("b0", "raw", "clean", "A_17"):
            continue
        for metric in ("zero_poles", "hit", "off_frf_relative_2hz", "peak_frf_relative_2hz", "snr_full"):
            values = ledger.parent_values(method, metric) - ledger.parent_values("A_17", metric)
            diagnostics.append(dict(method=method, metric=metric, reference="A_17",
                                    **boot.interval(values, "near", zero_bound=1. if metric=="zero_poles" else 0.)))
    write_csv(out/"near_diagnostic_pairs.csv", diagnostics)


def training_audit():
    result = {}
    from v3_common import verify_file
    for seed in SEEDS:
        initializations = []
        for arm in ARMS:
            key = f"{arm}_{seed}"
            path = RUN/"training"/key/"result.json"
            receipt = read_json(path)
            check(receipt["complete"] and receipt["step"] == 12000 and receipt["observations"] == 7584
                  and receipt["parents"] == 2528 and receipt["parameter_count"] == 3169,
                  f"Training incomplete: {key}")
            step = checkpoint_file(arm, seed)
            verify_file(step, receipt["snapshots"][step.name])
            initializations.append(receipt["initial_parameters"])
            result[key] = dict(step=12000, seconds=receipt["seconds"], checkpoint_sha256=sha_file(step),
                               peak_gpu_bytes=receipt["peak_gpu_bytes"], receipt_sha256=sha_file(path))
        check(all(value == initializations[0] for value in initializations), f"Initial tensors differ: {seed}")
    import torch
    old = V2/"release"/"checkpoint.pt"
    verify_file(old, V2_EXPECTED)
    state, reference = [torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
                        for path in (checkpoint_file("A", 17), old)]
    check(state.keys() == reference.keys() and all(torch.equal(v, reference[k]) for k, v in state.items()),
          "A seed 17 training did not reproduce the original weights")
    return result


def freeze():
    if FREEZE.is_file():
        frozen_manifest()
        print("Candidate already frozen", read_json(FREEZE)["candidate"], flush=True)
        return
    seal = read_json(DATA_SEAL)
    check(sha_file(PLAN) == seal["protocol_sha256"], "Protocol changed since data seal")
    verify_sources(seal["sources"])
    records = training_audit()
    ledger = Ledger("dev", arm_names("dev"))
    boot = Bootstrap(ledger)
    write_comparison(ledger, boot, SEEDS)
    details, accepted = [], []
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}_{seed}"
            metrics = {name: family_mean(ledger, values, group)
                       for name, (values, group, _) in endpoint_vectors(ledger, key).items()}
            near = family_mean(ledger, ledger.parent_values(key, "complete"), "near")
            zero = family_mean(ledger, ledger.parent_values(key, "zero_poles"), "near")
            passes = (all(v is not None for v in metrics.values()) and metrics["near"] >= MARGINS["near"]
                      and metrics["prefix"] >= MARGINS["prefix"] and metrics["singleton"] <= MARGINS["singleton"]
                      and metrics["separated"] <= MARGINS["separated"])
            details.append(dict(arm=arm, seed=seed, complete=near, zero_poles=zero, **metrics, passed=passes))
        members = details[-len(SEEDS):]
        if members[0]["passed"] and sum(r["passed"] for r in members) >= 2 and arm != "A":
            accepted.append(arm)
    pool = accepted or ["B", "C", "D"]
    rankings = {}
    for arm in pool:
        subset = [r for r in details if r["arm"] == arm]
        check(all(r["complete"] is not None and r["zero_poles"] is not None for r in subset),
              f"Missing selection score for {arm}")
        rankings[arm] = (float(np.mean([r["complete"] for r in subset])),
                         float(np.mean([r["zero_poles"] for r in subset])))
    best = max(rate for rate, _ in rankings.values())
    tied = [arm for arm, (rate, _) in rankings.items() if best-rate < .01]
    chosen = min(tied, key=lambda arm: (rankings[arm][1], arm in ("C", "D"), arm))
    decision_path = RUN/"comparison"/"dev"/"selection.csv"
    write_csv(decision_path, details)
    lock = {
        "candidate": f"{chosen}_17", "development_passed": bool(accepted), "development_eligible_arms": accepted,
        "development_rankings": rankings, "selection_sha256": sha_file(decision_path),
        "data_seal_sha256": sha_file(DATA_SEAL), "seed": 17, "steps": 12000,
        "sources": source_hashes([PLAN, *(Path(p) for p in seal["sources"]),
                                  *(PROGRAM / f for f in ("v3_data.py", "v3_common.py", "v3_model.py",
                                                        "v3_eval.py", "v3_scoring.py", "v3_stats.py"))]),
        "checkpoints": {f"{arm}_17": {"file": str(checkpoint_file(arm, 17).relative_to(RUN)),
                                     "sha256": records[f"{arm}_17"]["checkpoint_sha256"]} for arm in ARMS},
        "training": records, "baseline_A_v2_weight_bitwise_equal": True,
        "panels": panel_names("confirm"), "b0_checkpoint_sha256": seal["b0_checkpoint_sha256"],
        "bootstrap": {"replicates": BOOT_SAMPLES, "seed": BOOT_SEED}, "margins": MARGINS,
    }
    write_json(FREEZE, lock)
    print("Frozen candidate", lock["candidate"], "eligible", accepted, "selection", rankings, flush=True)


def endpoint_status(reading, margin, direction):
    if reading["mean"] is None:
        return "incomplete"
    lo, hi = reading["decision_lo"], reading["decision_hi"]
    if direction == "lower":
        return "pass" if lo >= margin else ("clear_fail" if hi < margin else "inconclusive")
    return "pass" if hi <= margin else ("clear_fail" if lo > margin else "inconclusive")


def trajectory():
    methods = tuple(f"{arm}_17_s{step}" for arm in ARMS for step in (3000, 7000, 9000))
    ledger = Ledger("dev", methods)
    write_csv(RUN/"comparison"/"dev"/"trajectory.csv", modal_summary(ledger))


def confirm():
    lock = frozen_manifest()
    check(read_json(BARRIER)["freeze_sha256"] == sha_file(FREEZE), "Confirmation barrier mismatch")
    ledger = Ledger("confirm", arm_names("confirm"))
    boot = Bootstrap(ledger)
    write_comparison(ledger, boot, (17,))
    candidate = lock["candidate"]
    endpoints, stopping = [], []
    for arm in ARMS:
        method = f"{arm}_17"
        vectors = endpoint_vectors(ledger, method)
        for metric, (values, group, ref) in vectors.items():
            interval = boot.interval(values, group, zero_bound=float(group is not None))
            direction = "lower" if metric in ("near", "prefix") else "upper"
            endpoints.append(dict(method=method, metric=metric, reference=ref, margin=MARGINS[metric],
                                  status=endpoint_status(interval, MARGINS[metric], direction), **interval))
        values = ledger.parent_values(method, "complete")-ledger.parent_values("A_17", "complete")
        interval = boot.interval(values, "near", zero_bound=1.)
        passes = (interval["mean"] is not None and interval["mean"] >= MARGINS["gain"]
                  and interval["decision_lo"] > 0)
        endpoints.append(dict(method=method, metric="gain", reference="A_17", margin=MARGINS["gain"],
                              status="pass" if passes else ("incomplete" if interval["mean"] is None else
                                                           "gain_not_demonstrated"), **interval))
        near_values = vectors["near"][0]
        adjusted = boot.interval(near_values, "near", tail=.05/(2*4), zero_bound=1.)
        stopping.append(dict(method=method, level=.9875, reference="b0",
                             status=endpoint_status(adjusted, MARGINS["near"], "lower"), **adjusted))
    primary = [r for r in endpoints if r["method"] == candidate]
    write_csv(RUN/"comparison"/"confirm"/"endpoints.csv", endpoints)
    write_csv(RUN/"comparison"/"confirm"/"stop_rule.csv", stopping)
    result = {
        "candidate": candidate, "development_passed": lock["development_passed"],
        "primary_endpoints": primary, "passed_endpoints": sum(r["status"] == "pass" for r in primary),
        "release": lock["development_passed"] and all(r["status"] == "pass" for r in primary),
        "stop_four_configurations": all(r["status"] == "clear_fail" for r in stopping),
        "stopping_intervals": stopping, "freeze_sha256": sha_file(FREEZE),
        "prediction_barrier_sha256": sha_file(BARRIER),
        "scoring_observations_per_method": len(ledger.ids),
        "scoring_modal_records_per_method": 2*len(ledger.parents),
        "any_scoring_failure": any(r["modal_failed"] for r in ledger.audit),
    }
    write_json(RUN/"verdict.json", result)
    print("Confirmation verdict", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "trajectory", "confirm"))
    action = parser.parse_args().action
    {"freeze": freeze, "trajectory": trajectory, "confirm": confirm}[action]()
