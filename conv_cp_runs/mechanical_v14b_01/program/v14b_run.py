"""Execute the v14b experiment in order, following its registered gates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from traceback import format_exc

from v14b_common import (
    COMPARISON, RUN, SEEDS, TRAIN_GRIDS, V14, check, configure, freeze_inputs, hot_models,
    np, read_json, status, write_json,
)
from v14b_evaluate import anchors, cross_development, zero_shot
from v14b_train import (
    ARMS, MILESTONES, checkpoint, label, ready_models, reuse_clean, train, verify_teacher,
)
from v14_model import NativePotential
from v5_train import exclusive
import torch


def audit_historical(legacy, specs, protocol, device):
    path = RUN / "historical_reuse_error.json"
    if path.exists():
        return False
    try:
        return reuse_clean(legacy, specs, protocol, device)["reusable"]
    except (OSError, RuntimeError) as error:
        write_json(path, dict(reusable=False, detail=str(error), traceback=format_exc()))
        print(f"Historical arm needs a paired rerun: {error}", flush=True)
        torch.cuda.empty_cache()
        return False


def train_phase(legacy, specs, protocol, device, pool, phase, reused, *, scheduled=False):
    result = {}
    old_clean = phase == "mixed" and reused
    arms = ("P",) if old_clean else ARMS
    for step in MILESTONES[phase]:
        for seed in SEEDS:
            train(legacy[seed], specs[seed], seed, phase, step, arms, protocol, device,
                  scheduled=scheduled, historical=reused and phase in ("mixed", "retry"))
        models = ready_models(legacy, phase, step)
        archived = {f"warmup_retry_warm_{seed}_{step:05d}":
                    [V14 / "score" / "dev" / f"warmup_retry_warm_{seed}_{step:05d}"] for seed in SEEDS
                    } if old_clean else None
        pairs = [(seed, label(phase, "P", seed, step),
                  f"warmup_retry_warm_{seed}_{step:05d}" if old_clean else label(phase, "clean", seed, step))
                 for seed in SEEDS]
        destination = COMPARISON / phase / f"step_{step:05d}"
        status("scoring_original_development", phase=phase, steps=step)
        result[step] = anchors(models, destination, pool, pairs, archived)
        print(f"{phase} s{step}: " +
              ", ".join(f"{name} {row['near_complete']}/384" for name, row in result[step]["points"].items()),
              flush=True)
    return result


def historical_models(legacy, phase, reused):
    models = ready_models(legacy, phase, 8000)
    if phase == "mixed" and reused:
        from v14b_train import old_path
        for seed in SEEDS:
            path = old_path(seed, 8000)
            state = torch.load(path, weights_only=True, map_location="cpu")
            model = NativePotential(legacy[seed]).eval().requires_grad_(False)
            model.load_state_dict(state["models"]["warm"], strict=True)
            key = f"warmup_retry_warm_{seed}_08000"
            receipt = read_json(path.with_suffix(".json"))
            models[key] = model, dict(seed=seed, arm="clean", phase="mixed", step=8000,
                                      path=str(path), sha256=receipt["files"][str(path)])
    return models


def screen(phase, endpoint, legacy, reused, pool):
    prefix = COMPARISON / phase / "step_08000"
    models = historical_models(legacy, phase, reused)
    numbers = endpoint["points"]
    readouts = {}
    for arm in ARMS:
        names = [name for name, (_, spec) in models.items() if spec["arm"] == arm]
        check(len(names) == len(SEEDS), "A development recipe does not have both seeds")
        rows = [numbers[name] for name in names]
        minimum = {17: 125, 29: 113}
        screen_minimum = {17: 129, 29: 117}
        entry = dict(names=names, warm=all(row["near_complete"] >= minimum[row["seed"]] for row in rows),
                     anchor=all(row["near_complete"] >= screen_minimum[row["seed"]]
                                and row["versus_u"]["mean"] > 0. and row["engineering"] for row in rows),
                     boundary=None, net_gain=None, selected=False)
        readouts[arm] = entry
    qualified = {name: models[name] for v in readouts.values() if v["anchor"] for name in v["names"]}
    cross = cross_development(qualified, prefix, pool) if qualified else []
    eligible = []
    for arm, row in readouts.items():
        if not row["anchor"]:
            continue
        results = [p for p in cross if p["method"] in row["names"]]
        check(len(results) == 6*len(SEEDS), "Missing native development grid")
        row["boundary"] = all(r["protection"] for r in results)
        rates = [r for r in results if (r["fs"], r["n"]) in TRAIN_GRIDS]
        seed_deltas = {seed: float(np.mean([r["delta_hot"] for r in rates if r["seed"] == seed]))
                       for seed in SEEDS}
        row["mean_delta_hot"] = seed_deltas
        row["mean_complete"] = float(np.mean([r["rate"] for r in rates]))
        row["net_gain"] = all(v > 0 for v in seed_deltas.values())
        if row["boundary"] and row["net_gain"]:
            eligible.append(arm)
    choice = max(eligible, key=lambda arm: (readouts[arm]["mean_complete"], arm == "clean")) if eligible else None
    if choice:
        readouts[choice]["selected"] = True
    decision = dict(phase=phase, selected=choice, arms=readouts,
                    protected=any(r["anchor"] and r["boundary"] for r in readouts.values()),
                    any_anchor=any(r["anchor"] for r in readouts.values()))
    write_json(prefix / "selection.json", decision)
    return decision


def run(workers, stage):
    status("loading_frozen_inputs")
    device = configure()
    check(torch.cuda.is_available(), "This frozen teacher requires CUDA")
    legacy, specs = hot_models(device)
    protocol = freeze_inputs(specs)
    hot = {seed: NativePotential(model).eval().requires_grad_(False) for seed, model in legacy.items()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        zero_shot(hot, pool)
        if stage == "baseline":
            status("baseline_complete")
            return
        status("checking_frozen_teacher")
        verify_teacher(protocol)
        reused = audit_historical(legacy, specs, protocol, device)
        primary = train_phase(legacy, specs, protocol, device, pool, "mixed", reused)
        indomain = train_phase(legacy, specs, protocol, device, pool, "indomain", reused)
        selection = screen("mixed", primary[8000], legacy, reused, pool)
        receipt = dict(reused_clean=reused, primary=primary, indomain=indomain,
                       selections=[selection], remedies=0)
        write_json(RUN / "initial_decision.json", receipt)
        if stage == "initial":
            status("initial_complete", selected=selection["selected"], protected=selection["protected"])
            return
        if not selection["selected"] and not selection["protected"]:
            retry = train_phase(legacy, specs, protocol, device, pool, "retry", reused, scheduled=True)
            selection = screen("retry", retry[8000], legacy, reused, pool)
            receipt.update(remedies=1, retry=retry)
            receipt["selections"].append(selection)
        if selection["selected"]:
            action = "confirmation_required"
        elif not selection["any_anchor"]:
            action = "residual_required"
        elif not selection["protected"]:
            action = "inspect_boundaries"
        else:
            action = "retain_frozen_hot"
        receipt["action"] = action
        write_json(RUN / "development_decision.json", receipt)
        status("development_complete", action=action, selected=selection["selected"])
        print(f"Development completed: {action}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("baseline", "initial", "development"), default="development")
    args = parser.parse_args()
    with exclusive(RUN):
        try:
            run(args.workers, args.stage)
        except Exception as error:
            write_json(RUN / "failure.json", dict(error=str(error), traceback=format_exc()))
            status("failed", error=str(error))
            raise
