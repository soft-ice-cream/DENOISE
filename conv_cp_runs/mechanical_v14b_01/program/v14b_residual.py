"""Train a gated, low-rank change to the scalar potential on non-anchor grids."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from v14b_common import (
    ANCHOR, COMPARISON, DATA, MIXTURE, PROTOCOL, RUN, SEEDS, TRAIN_GRIDS, check, configure,
    frozen_json, grid_name, hot_models, np, read_json, sha_file, status, write_json,
)
from v14b_evaluate import cross_development
from v14b_geometry import verify_endpoint
from v14b_inference import GatedPotential, RANK
from v14b_train import input_digest, save_milestone, stream_for, tensor_batch
from v14_model import NativePotential
from v14_train import arm_update
from v12_common import CALIBRATION
from v4_train import state_digest
from v5_train import exclusive
from train import save_state
import torch
HORIZON = 8000
MILESTONES = (2400, 4800)
LR = 1e-4


def GatedResidual(legacy, seed):
    return GatedPotential(NativePotential(legacy), seed)


def fit_seed(legacy, spec, seed, phase, mixture, protocol, device):
    directory = RUN / "training" / phase / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    milestones = [directory / f"step_{step:05d}.pt" for step in MILESTONES]
    rolling = directory / "last.pt"
    config = dict(seed=seed, phase=phase, mixture=mixture, source_sha256=spec["checkpoint_sha256"],
                  training_protocol=sha_file(PROTOCOL), residual_protocol=sha_file(RUN/"residual_protocol.json"))
    model = GatedResidual(legacy, seed).eval()
    original = state_digest(model.hot.state_dict())
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    frozen = state_digest({k: v for k, v in model.state_dict().items() if k not in trainable})
    optimizer = torch.optim.Adam(trainable.values(), lr=LR, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    samples = stream_for("mixed", seed, mixture)
    constants = read_json(CALIBRATION)
    step0, cursor, history = 0, 0, []
    input_hashes = torch.empty((MILESTONES[-1], 32), dtype=torch.uint8)
    grid_audit = torch.empty((MILESTONES[-1], 2), dtype=torch.int32)
    previous = [torch.load(p, map_location="cpu", weights_only=True)
                for p in (*milestones, rolling) if p.is_file()]
    if previous:
        state = max(previous, key=lambda item: item["step"])
        check(state["config"] == config and state["step"] == len(state["audit"]["input_sha"]),
              "Residual checkpoint does not match this phase")
        step0, cursor, history = state["step"], state["cursor"], state["history"]
        input_hashes[:step0] = state["audit"]["input_sha"]
        grid_audit[:step0] = state["audit"]["grid"]
        model.load_state_dict(state["models"]["residual"], strict=True)
        optimizer.load_state_dict(state["optimizers"]["residual"])
        changed = state_digest({k: v for k, v in model.state_dict().items() if k not in trainable})
        check(changed == frozen and state_digest(model.hot.state_dict()) == original,
              "Residual checkpoint changed frozen parameters")
        if step0 == MILESTONES[-1] and cursor == HORIZON:
            if not milestones[-1].with_suffix(".json").exists():
                save_milestone(milestones[-1], state)
            return milestones[-1]
    measured = prior_time = 0.
    if history:
        prior_time = history[-1]["seconds"]
    total = step0
    started = perf_counter()
    for i in range(cursor, HORIZON):
        batch = samples.batch(i)
        grid = batch["fs"], batch["n"]
        if grid == ANCHOR:
            continue
        check(total < MILESTONES[-1] and not batch["teacher"].any(), "Unexpected residual training batch")
        raw, sigma, targets, region, weights = tensor_batch(batch, None, device)
        readings = arm_update(model, optimizer, raw, targets["clean"], sigma, grid[0], region, weights,
                              protocol["microbatches"][grid_name(grid)], constants)
        input_hashes[total] = torch.tensor(list(input_digest(batch)), dtype=torch.uint8)
        grid_audit[total] = torch.as_tensor(grid)
        total += 1
        if total % 500 and total not in MILESTONES:
            continue
        torch.cuda.synchronize(device)
        measured = prior_time+perf_counter()-started
        readings = readings.tolist()
        check(np.isfinite(readings).all() and {int(x["step"]) for x in optimizer.state.values()} == {total},
              "Residual update diverged or skipped")
        history.append(dict(step=total, seconds=measured, loss=readings[2]))
        checkpoint = dict(config=config, cursor=HORIZON if total == MILESTONES[-1] else i+1,
                          step=total, history=history, models=dict(residual=model.state_dict()),
                          optimizers=dict(residual=optimizer.state_dict()),
                          audit=dict(input_sha=input_hashes[:total].clone(), grid=grid_audit[:total].clone()))
        if total in MILESTONES:
            save_milestone(directory / f"step_{total:05d}.pt", checkpoint)
        else:
            save_state(rolling, checkpoint)
        status("training_gated_residual", phase=phase, seed=seed, steps=total, target=MILESTONES[-1],
               seconds=measured)
        print(f"Residual seed {seed}: {total}/{MILESTONES[-1]} updates, {measured:.1f}s", flush=True)
    check(total == MILESTONES[-1], "Residual budget fell short")
    changed = state_digest({k: v for k, v in model.state_dict().items() if k not in trainable})
    check(changed == frozen and state_digest(model.hot.state_dict()) == original, "A frozen residual branch changed")
    return milestones[-1]


def fit_models(legacy, specs, protocol, device, phase="residual", mixture=MIXTURE):
    output = {}
    for seed in SEEDS:
        path = fit_seed(legacy[seed], specs[seed], seed, phase, mixture, protocol, device)
        fitted = torch.load(path, map_location="cpu", weights_only=True)
        model = GatedResidual(legacy[seed], seed).eval().requires_grad_(False)
        model.load_state_dict(fitted["models"]["residual"], strict=True)
        output[f"v14b_{phase}_{seed}"] = (model, dict(seed=seed, arm="residual", phase=phase,
                                                     step=fitted["step"], path=str(path), sha256=sha_file(path)))
    return output


def run_residual(legacy, specs, protocol, device, pool):
    destination = COMPARISON / "residual"
    manifest = RUN / "residual_protocol.json"
    planned = dict(rank=RANK, modified_convolutions=[0, 2, 4], lr=LR, anchor=list(ANCHOR),
                   input_steps=HORIZON, active_steps=MILESTONES[-1], milestones=list(MILESTONES),
                   source_sha256=sha_file(__file__), inference_source=sha_file(Path(__file__).with_name("v14b_inference.py")),
                   original=sha_file(PROTOCOL))
    if manifest.exists():
        registered = read_json(manifest)
        if registered["source_sha256"] != planned["source_sha256"]:
            correction = read_json(RUN / "residual_scoring_correction.json")
            check(correction["registered_sha256"] == registered["source_sha256"]
                  and correction["corrected_sha256"] == planned["source_sha256"]
                  and correction["other_code_identical"], "Changed residual training source")
            for relative, digest in correction["completed_checkpoints"].items():
                check(sha_file(RUN / relative) == digest, f"Scoring recovery changed {relative}")
            planned["source_sha256"] = registered["source_sha256"]
    frozen_json(manifest, planned)
    models = fit_models(legacy, specs, protocol, device)
    anchor = {spec["seed"]: model for model, spec in models.values()}
    # Rerun the original full-band scoring and require exact waveform equality.
    import v14_preflight
    from v14b_common import module_options
    with module_options(v14_preflight, PREFLIGHT=destination):
        replay, _, _ = v14_preflight.replay(anchor, pool)
    expected = {f"Hot_{seed}_s24000" for seed in SEEDS}
    check(expected.issubset(replay) and all(replay[name]["bitwise_equal"] for name in expected)
          and all(row["classification_mismatches"] == 0 for row in replay.values()),
          "Gated residual changed original anchor outputs")
    prototype = {key: spec for key, (_, spec) in models.items()}
    for spec in prototype.values():
        verify_endpoint(Path(spec["path"]), legacy, GatedResidual)
    cross = cross_development(models, destination, pool)
    averages = {seed: float(np.mean([r["delta_hot"] for r in cross if r["seed"] == seed and
                                    (r["fs"], r["n"]) in TRAIN_GRIDS])) for seed in SEEDS}
    protection = all(r["protection"] for r in cross)
    qualifies = protection and all(v > 0 for v in averages.values())
    result = dict(protections=protection, qualifies=qualifies, anchor=replay, net_gain=averages, models=prototype)
    write_json(destination / "decision.json", result)
    status("residual_development_complete", qualifies=qualifies, mean_dev_delta=averages)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with exclusive(RUN), ProcessPoolExecutor(max_workers=args.workers) as pool:
        development = read_json(RUN / "development_decision.json")
        check(development["action"] == "residual_required", "The registered residual branch was not triggered")
        device = configure()
        legacy, specs = hot_models(device)
        run_residual(legacy, specs, read_json(PROTOCOL), device, pool)
