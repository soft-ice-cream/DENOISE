"""Score the registered checkpoints and apply development decision rules."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

from v13_common import (
    COMPARISON, DIAGNOSTICS, HORIZONS, LIMITS, MIN_COUNT_GAIN, PROTECTION_GATES, PROTOCOL, RUN, SEEDS,
    anchor_name, archived_forecast, check, control_locations, development_data, frozen_json, label, np,
    score_destination, sha_file, status, write_csv,
)
from v13_diagnostics import error_columns, error_summary
from v12_evaluate import METRICS
from v11_evaluate import by_id
from v8_analysis import within_pair
from v8_train import check_geometry, geometry_inputs
from v7_evaluate import Ledger
from v6_analysis import Bootstrap, engineering_points, paired
from v4_diagnostics import ritz_values
from v3_stats import gap_table
import v7_evaluate
import torch

MIN_COMPLETE = 92


def geometry(model, name):
    device = torch.device("cpu")
    rows = check_geometry(model, device)
    exact = deepcopy(model).to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    for k, (row, sample) in enumerate(zip(rows, geometry_inputs(), strict=True)):
        y = torch.as_tensor(sample["raw"][None], dtype=torch.float64)
        sigma = torch.as_tensor([sample["sigma"]], dtype=torch.float64)
        curvature = ritz_values(exact, y, sigma, 7901+k, iterations=24)
        check(curvature["projected_asymmetry"] < 1e-7, f"Input Jacobian is asymmetric for {name}")
        row.update(**curvature, method=name)
    write_csv(DIAGNOSTICS / f"geometry_{name}.csv", rows)
    return rows


def forecast(panel, name, model, obs, provenance):
    check(set(obs) == {"id", "raw", "sigma"}, "Only observations may enter the prediction path")
    with score_destination():
        return v7_evaluate.forecast(panel, name, model, obs, {**provenance, "v13_protocol": sha_file(PROTOCOL)})


def score(panel, name, data, meta, waveform, provenance, pool):
    with score_destination():
        audit = v7_evaluate.score_one(panel, name, data, meta, waveform, provenance, pool)
    check(not audit["failed"], f"Unresolved Route 3 failures in {panel}/{name}")
    return audit


def score_development(phase, seed, step, models, workers):
    entry, obs, data, meta = development_data()
    path = COMPARISON / phase / f"step_{step:05d}"
    teacher, _ = archived_forecast("P", obs)
    near = (data["snr"] == 10) & (data["group"] == "near")
    subset = {key: field[near] for key, field in data.items()}
    paths = {}
    if not models:
        return paths
    status("development_scoring", phase=phase, seed=seed, step=step, arms=list(models))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arm, (model, provenance) in models.items():
            name = label(arm, seed, step)
            wave, receipt = forecast("dev", name, model, obs, dict(model=provenance, observed=entry["observed"]))
            score("dev", name, data, meta, wave, dict(prediction=receipt, truth=entry["truth"]), pool)
            if step == HORIZONS[phase][-1]:
                geometry(model, name)
                residual = error_columns("dev_near", subset, teacher[near], wave[near], seed, name)
                write_csv(path / f"residual_{name}.csv", list(error_summary(residual)))
            paths[name] = [RUN / "score" / "dev" / name]
    return paths


def gain(readings, difference):
    return difference >= MIN_COUNT_GAIN and readings["decision_lo"] > 0.


def assess(phase, step, arms, candidates, reference_arm=None):
    """Use the archived J/U references and compare both editable arms on the same parent draws."""
    preferred, alternate = arms if len(arms) == 2 else (None, arms[0])
    locations = {**control_locations(), **candidates}
    if reference_arm:
        for seed in SEEDS:
            name = label(reference_arm, seed, HORIZONS["continuation"][-1])
            locations[name] = [RUN / "score/dev" / name]
    ledger = Ledger("dev", locations)
    check(not any(a["failed"] for a in ledger.audit), "Missing formal development scores")
    boot = Bootstrap(ledger)
    points = {name: engineering_points(ledger, name) for name in locations}
    table = dict(paired=[], by_id=[], success_pairing=[], engineering=[], endpoints=[])
    outcomes, paired_gain = {}, []
    for seed in SEEDS:
        j, u = anchor_name(seed), f"U_{seed}"
        names = {arm: label(arm, seed, step) for arm in arms}
        reference = (label(reference_arm, seed, HORIZONS["continuation"][-1]) if reference_arm
                     else names.get(preferred))
        current = {}
        for arm, name in names.items():
            if name not in candidates:
                current[arm] = dict(method=name, qualified=False, protections=False, available=False)
                continue
            p = points[name]
            table["endpoints"].append(dict(seed=seed, arm=arm, step=step, method=name, **{
                key: p[key] for key in ("near_complete", "near_records", "zero_stable_poles",
                                       "off_frf", "peak_frf", "engineering")}))
            table["engineering"].extend(dict(seed=seed, method=name, endpoint=key, value=value,
                                              passed=p["gates"][key], limit=LIMITS[key])
                                         for key, value in p["estimates"].items())
            contrasts = {}
            refs = (j, u, "P") + ((reference,) if arm == alternate and reference in locations else ())
            for ref in refs:
                for metric in METRICS:
                    value = paired(ledger, boot, name, ref, metric)
                    table["paired"].append(dict(seed=seed, method=name, reference=ref, metric=metric, **value))
                    if metric == "complete":
                        contrasts[ref] = value
                table["by_id"].extend(by_id(seed, ledger, name, ref))
                table["success_pairing"].extend(dict(seed=seed, **row) for row in within_pair(ledger, name, ref))
            eligible = p["near_complete"] >= MIN_COMPLETE and p["engineering"] and (
                contrasts[u]["decision_lo"] >= LIMITS["cost"])
            current[arm] = dict(method=name, qualified=eligible, available=True,
                                protections=all(p["gates"][gate] for gate in PROTECTION_GATES),
                                from_J=contrasts[j], from_U=contrasts[u], from_P=contrasts["P"],
                                gain_over_J=gain(contrasts[j], p["near_complete"]-points[j]["near_complete"]))
            if arm == alternate and reference in contrasts:
                relative = contrasts[reference]
                current[arm]["from_control"] = relative
                paired_gain.append(gain(relative, p["near_complete"]-points[reference]["near_complete"]))
        outcomes[str(seed)] = current
    preferred_effective = len(paired_gain) == len(SEEDS) and all(paired_gain)
    qualifying = [arm for arm in arms if all(r[arm]["qualified"] for r in outcomes.values())]
    protected = [arm for arm in arms if all(r[arm]["protections"] for r in outcomes.values())]
    def choose(choices):
        return (alternate if alternate in choices and (preferred not in choices or preferred_effective)
                else preferred if preferred in choices else None)

    final = step == HORIZONS[phase][-1]
    result = dict(phase=phase, step=step, final=final, points=points, outcomes=outcomes,
                  qualified=qualifying, selected=choose(qualifying) if final else None,
                  protected=protected, weighting_control=choose(protected) if phase == "continuation" else None,
                  reproducible_pair_gain=preferred_effective,
                  reproducible_gain_over_J={arm: all(r[arm].get("gain_over_J", False) for r in outcomes.values())
                                            for arm in arms})
    path = COMPARISON / phase / f"step_{step:05d}"
    for name, rows in table.items():
        write_csv(path / f"{name}.csv", rows)
    write_csv(path / "near_gap.csv", gap_table(ledger))
    frozen_json(path / "decision.json", result)
    for seed in SEEDS:
        print(f"{phase} step {step}, seed {seed}: " + ", ".join(
            f"{arm}={points[outcome['method']]['near_complete']}/384" if outcome["available"] else f"{arm} failed"
            for arm, outcome in outcomes[str(seed)].items()), flush=True)
    return result
