"""Freeze the qualifying recipe, predict independent panels, then reveal the scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from v14b_common import (
    ANCHOR, BOOTSTRAP_SEED, COMPARISON, CONFIRM_SEED, DATA, DEV_GRIDS, PROGRAM, PROTOCOL, RUN,
    SEEDS, V13_FREEZE, check, configure, frozen_json, grid_name, hot_models, hot_name, module_options,
    np, read_json, read_npz, sha_file, source_hashes, status, verify_sources, write_csv, write_json,
)
from v14b_baselines import CLASSICAL, CONTROLS, classical, fixed_grid, resampling
from v14b_confirm_data import EQUAL, cross_panel, original_panel, reserved_training, seal_equal
from v14b_evaluate import (
    NativePanel, development_panel, parent_bootstrap, parent_metric, summarize_native,
)
from v14b_geometry import verify_endpoint
from v14b_ood import GRIDS as OOD_GRIDS, enroll_ood, impulse_detect, noise_only, score_ood
from v14b_train import ready_models, train
from v14_acquisition import acquisition
from v14_model import NativePotential, predict
from v14b_run import historical_models
from v13_confirm import ConfirmBootstrap
from v2_score import load_csv
from v2_support import write_npz
from v3_data import metadata
from v5_model import student_prediction
from v5_train import exclusive
from v6_analysis import engineering_points, exact_endpoints, paired
from v6_evaluate import infer, method_spec
from v7_evaluate import Ledger
from v8_evaluate import Students
import v7_evaluate
import torch

OUT = COMPARISON / "confirmation"


def native(model, obs, fs):
    n = obs["raw"].shape[1]
    size = 32 if (fs, n) == ANCHOR else min(16, max(2, 32768//n))
    return predict(model, obs["raw"], obs["sigma"], fs, batch=size)


def fixed(model, obs, fs):
    return fixed_grid(obs["raw"], obs["sigma"], fs, model)


def traditional(name, weight, obs, fs):
    return classical(name, obs["raw"], obs["sigma"], fs, weight)


def scope_candidates(decision, legacy, specs, protocol, device):
    check(decision["action"] in ("confirmation_required", "residual_required"),
          "Development rules did not open confirmation")
    if decision["action"] == "residual_required":
        from v14b_residual import GatedResidual, fit_models
        selected = read_json(COMPARISON / "residual" / "decision.json")
        check(selected["qualifies"], "Residual candidate did not qualify")
        seal_equal()
        models = {}
        for name, spec in selected["models"].items():
            seed = spec["seed"]
            model = GatedResidual(legacy[seed], seed).eval().requires_grad_(False)
            path = Path(spec["path"])
            check(sha_file(path) == spec["sha256"], "Residual file changed since selection")
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["models"]["residual"])
            models[name] = model, spec
        equal = fit_models(legacy, specs, protocol, device, "residual_equal", EQUAL)
        return models, equal, GatedResidual
    seal_equal()
    selection = decision["selections"][-1]
    arm, phase = selection["selected"], selection["phase"]
    all_models = historical_models(legacy, phase, decision["reused_clean"])
    models = {name: all_models[name] for name in selection["arms"][arm]["names"]}
    for seed in SEEDS:
        train(legacy[seed], specs[seed], seed, "equal", 8000, (arm,), protocol, device,
              mixture=EQUAL, scheduled=phase == "retry")
    return models, ready_models(legacy, "equal", 8000), None


def tune_baselines():
    parents = read_json(DATA / "development_parents.json")[:32]
    losses = {method: {str(value): [] for value in CONTROLS[method]} for method in CLASSICAL}
    for grid in DEV_GRIDS:
        panel = development_panel(parents, grid)
        for method in CLASSICAL:
            for value in CONTROLS[method]:
                wave = traditional(method, value, panel.obs, grid[0])
                numerator = np.square(wave-panel.clean).mean(1)
                denominator = np.square(panel.raw-panel.clean).mean(1)
                losses[method][str(value)].append(float(np.mean(numerator/denominator)))
    scores = {name: {key: float(np.mean(values)) for key, values in rows.items()} for name, rows in losses.items()}
    weights = {name: float(min(rows, key=rows.get)) for name, rows in scores.items()}
    return weights, dict(trials=scores, chosen=weights, development_parents=[p["parent"] for p in parents])


def development_precision(selected):
    """Project the fixed confirmation quota's precision from paired development parents."""
    zero_shot = load_csv(COMPARISON/"zero_shot"/"zero_shot_native_dev_by_id.csv")
    estimate = []
    for method, (_, spec) in selected.items():
        phase = spec["phase"]
        source = COMPARISON/phase
        if phase != "residual":
            source = source/f"step_{spec['step']:05d}"
        rows = [r for r in load_csv(source/"cross_dev_by_id.csv") if r["method"] == method]
        ref = {r["id"]: r for r in zero_shot if r["method"] == hot_name(spec["seed"])}
        for fs, n in dict.fromkeys((r["fs"], r["n"]) for r in rows):
            part = [dict(r, complete=int(r["complete"])-int(ref[r["id"]]["complete"]))
                    for r in rows if (r["fs"], r["n"]) == (fs, n)]
            values = parent_metric(part, "complete")
            sd = float(np.std(values, ddof=1))
            estimate.append(dict(method=method, fs=int(fs), n=int(n), paired_parents=len(values),
                                 point=float(np.mean(values)), parent_sd=sd,
                                 projected_95_half_width=1.96*sd/32,
                                 parents_for_two_pp_precision=int(np.ceil((1.96*sd/.02)**2))))
    check(len(estimate) == 6*len(SEEDS), "Missing development precision inputs")
    return estimate


def save_forecast(panel, method, function, observed, fs, freeze):
    path = RUN / "predictions" / "confirmation" / panel / f"{method}.npz"
    sidecar = path.with_suffix(".json")
    source = dict(freeze_sha256=freeze, observed_sha256=sha_file(observed), fs=fs)
    if sidecar.exists():
        record = read_json(sidecar)
        check(source == record["provenance"] and sha_file(path) == record["sha256"],
              f"Stale confirmation forecast {panel}/{method}")
        return record
    obs = read_npz(observed)
    check(set(obs) == {"id", "raw", "sigma"}, "Forecast was given a truth field")
    y = function(obs, fs)
    check(np.isfinite(y).all() and y.shape == obs["raw"].shape, "Invalid sealed forecast")
    write_npz(path, id=obs["id"], sigma=obs["sigma"], prediction=y.astype(np.float32))
    record = dict(provenance=source, observations=len(y), file=str(path), sha256=sha_file(path))
    frozen_json(sidecar, record)
    return record


def read_wave(record, obs):
    check(sha_file(record["file"]) == record["sha256"], "Confirmation prediction changed")
    archive = read_npz(record["file"])
    check(all(np.array_equal(archive[k], obs[k]) for k in ("id", "sigma")), "Prediction IDs or sigma changed")
    return archive["prediction"]


def aligned_truth(path, obs):
    truth = read_npz(path)
    check(all(np.array_equal(truth[k], obs[k]) for k in ("id", "sigma")), "Confirmation IDs or sigma no longer match")
    return truth


def score_original(seal, sources, freeze_barrier, candidate, equal, pool):
    locations = {}
    for part, paths in seal["panels"].items():
        status("scoring_independent_original", panel=part)
        obs = read_npz(paths["observed"]["file"])
        truth = aligned_truth(paths["truth"]["file"], obs)
        data = {**obs, **truth}
        meta = metadata(part, data)
        methods = dict(raw=None, clean=None, **sources[part])
        with module_options(v7_evaluate, RUN=RUN):
            for method, record in methods.items():
                wave = read_wave(record, obs) if record else data[method]
                digest = record["sha256"] if record else paths["observed" if method == "raw"
                                                               else "truth"]["sha256"]
                receipt = v7_evaluate.score_one(
                    part, method, data, meta, wave,
                    dict(prediction_sha256=digest, truth=paths["truth"], freeze_barrier=freeze_barrier), pool)
                check(not receipt["failed"], f"Unresolved original confirmation score {part}/{method}")
                locations.setdefault(method, []).append(RUN / "score" / part / method)
    ledger = Ledger("confirm", locations)
    check(len(ledger.parents) == 5888 and len(ledger.ids) == 35328, "Original confirm denominators changed")
    boot = ConfirmBootstrap(ledger)
    points = {name: engineering_points(ledger, name) for name in locations}
    results, engineering = [], []
    for method, (_, spec) in candidate.items():
        seed = spec["seed"]
        equal_name = next(name for name, (_, item) in equal.items() if item["seed"] == seed)
        hot = paired(ledger, boot, method, hot_name(seed))
        u = paired(ledger, boot, method, f"U_{seed}")
        gates = exact_endpoints(ledger, boot, method)
        check(points[method]["near_scored"] == 2048, "Original near-panel record count changed")
        engineering.extend(dict(seed=seed, **row) for row in gates)
        results.append(dict(seed=seed, method=method, count=points[method]["near_complete"],
                            count_hot=points[hot_name(seed)]["near_complete"],
                            count_u=points[f"U_{seed}"]["near_complete"],
                            versus_hot=hot, versus_u=u, versus_equal=paired(ledger, boot, method, equal_name),
                            confirmed=hot["decision_lo"] >= -.02 and u["decision_lo"] > 0.
                            and all(row["status"] == "pass" for row in gates)))
    write_csv(OUT / "original_engineering.csv", engineering)
    write_csv(OUT / "original_scoring_audit.csv", ledger.audit)
    return results


def simultaneous(vectors, bootstrap):
    """Joint two-sided bootstrap intervals with a shared parent draw across all contrasts."""
    observed = np.asarray([values.mean() for _, values in vectors])
    draws = np.zeros((10000, len(vectors)))
    n = sum(len(ix) for ix, _ in bootstrap.blocks.values())
    for j, (_, values) in enumerate(vectors):
        check(len(values) == n and np.isfinite(values).all(), "Incomplete simultaneous contrast")
        for ix, repl in bootstrap.blocks.values():
            draws[:, j] += len(ix)/n*values[ix][repl].mean(1)
    scales = draws.std(axis=0, ddof=1)
    active = scales > 1e-12
    maximum = np.max(abs(draws[:, active]-observed[active])/scales[active], axis=1) if active.any() else [0.]
    multiplier = float(np.quantile(maximum, .95))
    results = []
    for j, (meta, values) in enumerate(vectors):
        if active[j]:
            half = multiplier*scales[j]
        elif meta["metric"] in ("complete", "zero_poles"):
            # Guard a constant binary contrast using a simultaneous rare-event bound.
            half = sum(len(ix)/n*min(1., 2*(1-(.05/(len(vectors)*len(bootstrap.blocks)))**(1/len(ix))))
                       for ix, _ in bootstrap.blocks.values())
        else:
            half = 0.
        lo, hi = float(observed[j]-half), float(observed[j]+half)
        limit = meta["threshold"]
        test = lo > limit if meta["sense"] == "greater" else lo >= limit if meta["sense"] == "lower" else hi <= limit
        results.append(dict(**meta, point=float(observed[j]), lo=lo, hi=hi, passed=bool(test)))
    return multiplier, results


def score_native(seal, sources, candidate, equal, pool):
    parents = read_json(seal["parents_path"])
    boot = parent_bootstrap(parents, BOOTSTRAP_SEED)
    point_table, contrasts, across, mixture = [], [], {}, []
    for item in seal["panels"]:
        name = item["name"]
        status("scoring_independent_native", panel=name)
        obs = read_npz(item["observed"])
        clean = aligned_truth(item["truth"], obs)["clean"]
        grid = item["fs"], item["n"]
        panel = NativePanel(parents, obs, clean, grid, item["level"], item["trajectory"])
        methods = dict(raw=panel.score("raw", obs["raw"], pool), clean=panel.score("clean", clean, pool))
        for model, entry in sources[name].items():
            wave = read_wave(entry, obs)
            methods[model] = panel.score(model, wave, pool)
        details = [row for rows in methods.values() for row in rows]
        contact = .004+acquisition(*grid).calibration.half
        for row in details:
            row["gap_times_free_s"] = row["gap_hz"]*max(0., row["effective_seconds"]-contact)
        write_csv(OUT / "native_by_id" / f"{name}.csv", details)
        point_table.extend(dict(panel=name, trajectory=item["trajectory"], **row)
                           for row in summarize_native(panel, methods, boot))
        if item["level"] != 10 or grid == ANCHOR or item["trajectory"] != "independent":
            continue
        for method, (_, spec) in candidate.items():
            seed = spec["seed"]
            hot = hot_name(seed)
            candidate_parent = parent_metric(methods[method], "complete")
            refs = (hot, f"fixed_Hot_{seed}", "raw", *CLASSICAL)
            for ref in refs:
                delta = candidate_parent-parent_metric(methods[ref], "complete")
                meta = dict(method=method, seed=seed, fs=grid[0], n=grid[1], reference=ref,
                            metric="complete", threshold=0., sense="greater")
                contrasts.append((meta, delta))
                if ref == hot:
                    across.setdefault(seed, []).append(delta)
            for metric, limit, sense in (("front_gain_db", -1., "lower"), ("tail_gain_db", -1., "lower"),
                                         ("zero_poles", .03, "upper")):
                delta = parent_metric(methods[method], metric)-parent_metric(methods["raw"], metric)
                contrasts.append((dict(method=method, seed=seed, fs=grid[0], n=grid[1], reference="raw",
                                       metric=metric, threshold=limit, sense=sense), delta))
            control = next(key for key, (_, value) in equal.items() if value["seed"] == seed)
            paired_mix = boot.interval(candidate_parent-parent_metric(methods[control], "complete"), "near",
                                       zero_bound=1.)
            mixture.append(dict(seed=seed, method=method, reference=control, fs=grid[0], n=grid[1], **paired_mix))
    z, adjusted = simultaneous(contrasts, boot)
    average = {int(seed): boot.interval(np.mean(values, axis=0), "near", zero_bound=1.)
               for seed, values in across.items()}
    write_csv(OUT / "native_summary.csv", point_table)
    write_csv(OUT / "native_simultaneous.csv", adjusted)
    write_csv(OUT / "mixture_paired.csv", mixture)
    return dict(simultaneous_multiplier=z, simultaneous=adjusted, average=average,
                confirmed_average=all(a["decision_lo"] > 0 for a in average.values()),
                full_matrix=all(row["passed"] for row in adjusted))


def ood_thresholds(methods):
    obs = noise_only(ANCHOR, "calibration")
    result = {}
    for name, fn in dict(raw=lambda o, fs: o["raw"], **methods).items():
        wave = fn(obs, ANCHOR[0])
        levels = [impulse_detect(y, ANCHOR[0])[1]/s for y, s in zip(wave, obs["sigma"], strict=True)]
        result[name] = float(np.quantile(levels, .95, method="higher"))
    return result


def score_independent_ood(seal, sources, candidate, thresholds):
    detail, claims = [], []
    for panel in seal["panels"]:
        name, family = panel["name"], panel["family"]
        status("scoring_independent_ood", panel=name)
        obs = read_npz(panel["observed"])
        wave = aligned_truth(panel["truth"], obs)["clean"]
        parents = read_json(panel["parent_file"])
        grid = panel["fs"], panel["n"]
        records = dict(raw=score_ood("raw", obs["raw"], obs, wave, parents, grid, thresholds["raw"]))
        for method, entry in sources[name].items():
            y = read_wave(entry, obs)
            records[method] = score_ood(method, y, obs, wave, parents, grid, thresholds[method])
        detail.extend(row for items in records.values() for row in items)
        boot = parent_bootstrap(parents, BOOTSTRAP_SEED)
        for name in candidate:
            gain = boot.interval(parent_metric(records[name], "gain_db"), "near")
            direction = 1. if family == "impulse" else -1.
            feature = direction*(parent_metric(records[name], "feature")-parent_metric(records["raw"], "feature"))
            fit = boot.interval(feature, "near")
            claims.append(dict(method=name, family=family, fs=grid[0], n=grid[1],
                               gain_db=gain["mean"], gain_lo=gain["decision_lo"],
                               gain_hi=gain["decision_hi"], feature_delta=fit["mean"],
                               feature_lo=fit["decision_lo"], feature_hi=fit["decision_hi"],
                               passed=gain["decision_lo"] > 0. and fit["decision_lo"] >= 0.))
    write_csv(OUT / "ood_by_id.csv", detail)
    write_csv(OUT / "ood_summary.csv", claims)
    return claims


def confirm(workers):
    device = configure()
    legacy, specs = hot_models(device)
    protocol = read_json(PROTOCOL)
    verify_sources(protocol["files"])
    development = read_json(RUN / "development_decision.json")
    selected, equal, factory = scope_candidates(development, legacy, specs, protocol, device)
    for _, spec in (*selected.values(), *equal.values()):
        path = Path(spec["path"])
        if RUN in path.parents:
            verify_endpoint(path, legacy, factory)
    methods = dict(selected=selected, equal=equal)
    hot = {hot_name(seed): NativePotential(m).requires_grad_(False).eval() for seed, m in legacy.items()}
    candidate_fns = {name: partial(native, model) for bank in methods.values() for name, (model, _) in bank.items()}
    broad = {**candidate_fns, **{k: partial(native, model) for k, model in hot.items()}}
    for seed in SEEDS:
        broad[f"fixed_Hot_{seed}"] = partial(fixed, hot[hot_name(seed)])
    broad["raw_roundtrip"] = partial(fixed, None)
    weights, tuning = tune_baselines()
    broad.update({name: partial(traditional, name, weight) for name, weight in weights.items()})
    thresholds = ood_thresholds(broad)
    original = {k: fn for k, fn in broad.items() if k in candidate_fns or k in hot}
    baseline_specs = {name: method_spec(name) for name in ("A_17", "b0", "P")}
    for name, spec in baseline_specs.items():
        original[name] = lambda obs, fs, name=name, spec=spec: infer(name, spec, obs)
    direct = Students(device)
    u_specs = {}
    for seed in SEEDS:
        model, spec = direct.student("U", "physical", seed)
        name = f"U_{seed}"
        check(spec == read_json(V13_FREEZE)["models"][name], f"Original {name} version changed")
        u_specs[name] = spec
        original[name] = lambda obs, fs, model=model: student_prediction(model, obs)
    freeze = OUT / "freeze.json"
    frozen_json(freeze, dict(
        primary=source_hashes([RUN/"development_decision.json", PROTOCOL, *PROGRAM.glob("*.py")]),
        models={name: spec for bank in methods.values() for name, (_, spec) in bank.items()},
        hot=protocol["hot"], controls={**baseline_specs, **u_specs}, baseline_tuning=tuning,
        projected_precision=development_precision(selected),
        noise_gain={str(fs): resampling(fs)[-1] for fs in (256, 512, 1024, 2048)},
        OOD_impulse_threshold=thresholds, seed=CONFIRM_SEED, cross_count=1024,
        gates=dict(anchor_hot=-.02, first_confirm_probability=.95, cross_gain=0., boundary=-1., zero=.03),
    ))
    key = sha_file(freeze)
    reserved = reserved_training()
    old = original_panel(key, reserved)
    field = cross_panel(key, old, reserved, 1024)
    forbidden = list(reserved.values())
    old_fingerprints = read_json(old["fingerprints"])
    forbidden.append((set(old_fingerprints["parent"]), set(old_fingerprints["wave"])))
    forbidden.append(({row["parent"] for row in read_json(field["parents_path"])}, set()))
    third = enroll_ood(key, forbidden)
    predictions = {}
    for part, paths in old["panels"].items():
        status("forecast_independent_original", panel=part)
        predictions[part] = {name: save_forecast(part, name, function, paths["observed"]["file"], ANCHOR[0], key)
                             for name, function in original.items()}
    for panel in (*field["panels"], *third["panels"]):
        part, fs = panel["name"], panel["fs"]
        status("forecast_independent_native", panel=part)
        predictions[part] = {name: save_forecast(part, name, function, panel["observed"], fs, key)
                             for name, function in broad.items()}
    barrier = OUT / "prediction_barrier.json"
    frozen_json(barrier, dict(freeze_sha256=key, forecasts=predictions))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        original_result = score_original(old, predictions, sha_file(barrier), selected, equal, pool)
        native_result = score_native(field, predictions, selected, equal, pool)
        ood_result = score_independent_ood(third, predictions, selected, thresholds)
    false_alarms = []
    for grid in OOD_GRIDS:
        controls = noise_only(grid, "independent")
        for name, model in dict(raw=lambda obs, fs: obs["raw"], **broad).items():
            output = model(controls, grid[0])
            levels = np.asarray([impulse_detect(y, grid[0])[1]/s
                                 for y, s in zip(output, controls["sigma"], strict=True)])
            false_alarms.append(dict(method=name, fs=grid[0], n=grid[1], threshold=thresholds[name],
                                     alarms=int(np.count_nonzero(levels > thresholds[name])), total=len(levels)))
    write_csv(OUT/"ood_impulse_false_alarm.csv", false_alarms)
    result = dict(original=original_result, native=native_result, ood=ood_result,
                  preserve_original=all(row["confirmed"] for row in original_result),
                  freeze_sha256=key, prediction_barrier_sha256=sha_file(barrier))
    write_json(OUT/"decision.json", result)
    status("confirmation_complete", preserve_original=result["preserve_original"],
           confirmed_native_mean=native_result["confirmed_average"], full_matrix=native_result["full_matrix"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with exclusive(RUN):
        confirm(args.workers)
