"""Pair the selected direct recipe with the same guide inside an exact scalar potential."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from v7_common import (
    BATCH, DICTIONARIES, PROTOCOL, REPORT_EVERY, RUN, SEEDS, SNAPSHOTS, STEPS, V6,
    check, configure, entries, folder, frozen_json, np, read_json, setup, sha_file,
    source_hashes, verify_file, write_csv, write_json,
)
from v7_evaluate import Ledger, forecast, method_name, score_one
from v7_model import SpectralHead, features, read_banks
from v7_train import STAT_FIELDS, objective, prepared
from v6_analysis import Bootstrap, engineering_points, paired, success_pairs
from v6_common import BASELINES, SCREEN_COUNT, read_npz
from v6_evaluate import data_for
from v6_train import fit_monitor, fit_step, training_monitor
from v5_model import coefficients, make_model
from v5_train import FilteredStream, exclusive
from v4_train import optimizer_for, state_digest
from v3_data import metadata
from v3_stats import modal_summary
from train import save_state
import torch
from torch import nn


class DictionaryPotential(nn.Module):
    """Keep the guide from the first stage and add the dictionary term before differentiation."""

    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def psi(self, u, sigma, a, b, q):
        guide = self.base.features(u, sigma)
        raw = u*q
        denoised = a*raw+b*guide
        corrected = guide+self.head(features(raw, sigma, denoised), sigma)/b
        return (u*corrected-.5*corrected.square()).sum(1)

    def potential(self, y, sigma):
        u, a, b, q = coefficients(y, sigma)
        return .5*a[:, 0]*y.square().sum(1)+(b*q)[:, 0]*self.psi(u, sigma, a, b, q)

    def forward(self, y, sigma, *, create_graph=False):
        with torch.enable_grad():
            wave = y if y.requires_grad else y.detach().requires_grad_(True)
            u, a, b, q = coefficients(wave, sigma)
            grad, = torch.autograd.grad(self.psi(u, sigma, a, b, q).sum(), u, create_graph=create_graph)
            return a*wave+b*grad


def selected():
    first = RUN / "comparison/seed_17/decision.json"
    second = RUN / "comparison/seed_29/decision.json"
    direct = read_json(first)["selected"]
    check(direct is not None and read_json(second)["fixed_seed_17_selection_repeated"] == direct,
          "The direct arm must qualify for both seeds")
    lock = RUN / "conservative_protocol.json"
    frozen_json(lock, dict(
        selected=direct, decisions=source_hashes([first, second]), v7_protocol_sha256=sha_file(PROTOCOL),
        implementation_sha256=sha_file(Path(__file__)),
        reference="Same cold guide, initial head, data, loss, optimizer settings and 12000 + 12000 budget as direct comparison; use the scalar-potential gradient in both stages",
    ))
    return direct, sha_file(lock)


def target_schedule(seed, phase):
    if phase == "warmup":
        directory = V6 / "training/U/seed_17" if seed == 17 else folder(seed, "warmup")
        result = read_json(directory / "result.json")
        stored = result["schedule_sha256"] if seed == 17 else result["files"]["schedule.npz"]
        cursor = 0
    else:
        directory = folder(seed)
        result = read_json(directory / "result.json")
        stored = result["files"]["schedule.npz"]
        cursor = result["config"]["start_cursor"]
    path = directory / "schedule.npz"
    verify_file(path, stored)
    return read_npz(path), stored, cursor


def g_path(seed, phase):
    return RUN / "conservative" / f"seed_{seed}" / phase


def trained_state(seed, phase, lock):
    path = g_path(seed, phase) / "last.pt"
    receipt = read_json(path.with_name("result.json"))
    verify_file(path, receipt["checkpoint_sha256"])
    check(receipt["step"] == STEPS and receipt["config"]["protocol_sha256"] == lock,
          "The conservative checkpoint phase did not complete")
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state["step"] == STEPS and state["config"] == receipt["config"], "Incorrect conservative checkpoint")
    return state, receipt


def build(seed, phase, arm, lock, device):
    if phase == "warmup":
        model = make_model("G", seed, device=device)
        return model, optimizer_for(model), model, None
    previous, receipt = trained_state(seed, "warmup", lock)
    if arm == "continue":
        model = make_model("G", seed, device=device)
        model.load_state_dict(previous["state"])
        opt = optimizer_for(model)
        opt.load_state_dict(previous["optimizer"])
        return model, opt, model, receipt
    check(arm in DICTIONARIES, "Unrecognized conservative dictionary")
    base = make_model("U", seed, device=device).eval().requires_grad_(False)
    base.load_state_dict(previous["state"])
    head = SpectralHead(read_banks(device)[0][arm], seed)
    model = DictionaryPotential(base, head)
    return model, optimizer_for(head), head, receipt


def matched_batch(stream, other, index, spectral):
    batch, digest, values = prepared(stream, spectral)
    for key in ("source", "index", "sigma", "snr"):
        check(np.array_equal(batch[key], other[key][index]), f"Paired {key} changed at step {index+1}")
    check(np.array_equal(digest, other["wave_teacher_sha256"][index]),
          f"Paired observation or P target changed at step {index+1}")
    return values


def check_gradient(model, values):
    """Check both the analytic potential identity and Jacobian symmetry on one input."""
    raw, _, sigma, _ = values
    y = raw[:1].detach().requires_grad_(True)
    fixed = sigma[:1]
    output = model(y, fixed, create_graph=True)
    direct_grad, = torch.autograd.grad(model.potential(y, fixed).sum(), y)
    difference = float((output.detach()-direct_grad).abs().max())
    check(torch.allclose(output.detach(), direct_grad, rtol=2e-5, atol=2e-6), "Potential gradient mismatch")
    time = torch.arange(y.numel(), device=y.device, dtype=y.dtype).reshape(y.shape)
    u, v = ((time/period).sin() for period in (11.9, 17.3))
    u, v = u/u.norm(), v/v.norm()
    left, = torch.autograd.grad((u*output).sum(), y, retain_graph=True)
    right, = torch.autograd.grad((v*output).sum(), y)
    defect = float(((left*v).sum()-(right*u).sum()).abs())
    check(defect < 2e-5, "The fixed-sigma Jacobian is asymmetric")
    return dict(max_abs_potential_difference=difference, direction_pair_discrepancy=defect)


def short_test(seed, phase, arm, lock, cursor, device, reference, spectral, constants):
    model, opt, params, ancestor = build(seed, phase, arm, lock, device)
    values = matched_batch(FilteredStream(seed, cursor), reference, 0, spectral)
    start = state_digest(params.state_dict())
    geometry = check_gradient(model, values)
    if isinstance(model, DictionaryPotential):
        previous, _ = trained_state(seed, "warmup", lock)
        comparison = make_model("G", seed, device=device)
        comparison.load_state_dict(previous["state"])
        y, _, sigma, _ = values
        check(torch.equal(model(y, sigma), comparison(y, sigma)), "Zero dictionary head changed the G ancestor")
    first = fit_step(model, opt, values, spectral, constants, "G_F", BATCH)
    for _ in range(39):
        end = fit_step(model, opt, values, spectral, constants, "G_F", BATCH)
    check(float(end[2]) < float(first[2]) and state_digest(params.state_dict()) != start,
          "The conservative student did not learn on a fixed batch")
    step_time = []
    stream = FilteredStream(seed, cursor)
    for i in range(20):
        action = perf_counter()
        batch = matched_batch(stream, reference, i, spectral)
        fit_step(model, opt, batch, spectral, constants, "G_F", BATCH)
        torch.cuda.synchronize(device)
        if i >= 4:
            step_time.append(perf_counter()-action)
    return dict(gradient=geometry, fixed_first=first.tolist(), fixed_final=end.tolist(),
                parameters=sum(p.numel() for p in params.parameters()),
                seconds_per_update=float(np.mean(step_time)), protocol_sha256=lock,
                warmup_sha256=ancestor["checkpoint_sha256"] if ancestor is not None else None)


def train_phase(seed, phase, arm, lock, device):
    dest = g_path(seed, phase)
    with exclusive(dest):
        return train_locked(seed, phase, arm, lock, device, dest)


def train_locked(seed, phase, arm, lock, device, dest):
    reference, ref_sha, cursor = target_schedule(seed, phase)
    if (dest / "result.json").is_file():
        _, receipt = trained_state(seed, phase, lock)
        check(receipt["config"]["schedule_sha256"] == ref_sha, "The paired stream changed")
        verify_file(dest / "history.json", receipt["history_sha256"])
        return receipt
    spectral, constants = objective(device)
    test = dest / "preflight.json"
    if not test.is_file():
        receipt = short_test(seed, phase, arm, lock, cursor, device, reference, spectral, constants)
        write_json(test, receipt)
    info = read_json(test)
    check(info["protocol_sha256"] == lock, "The conservative short-test protocol changed")
    model, opt, params, ancestor = build(seed, phase, arm, lock, device)
    ancestor_sha = ancestor["checkpoint_sha256"] if ancestor is not None else None
    check(info["warmup_sha256"] == ancestor_sha, "The conservative guide changed")
    config = dict(seed=seed, phase=phase, arm=arm, protocol_sha256=lock, schedule_sha256=ref_sha,
                  start=state_digest(params.state_dict()), ancestor=ancestor_sha, batch=BATCH,
                  preflight_sha256=sha_file(test))
    monitor, teacher = training_monitor()
    stream = FilteredStream(seed, cursor)
    last = dest / "last.pt"
    step0, elapsed = 0, 0.
    history, snapshots = [], {}
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        check(saved["config"] == config, "Conservative resume configuration changed")
        step0, elapsed = saved["step"], saved["seconds"]
        history, snapshots = saved["history"], saved["snapshots"]
        stream = FilteredStream(seed, saved["cursor"])
        check(stream.cursor == int(reference["source"][step0-1, -1])+1, "Wrong conservative resume cursor")
        params.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        for name, digest in snapshots.items():
            verify_file(dest / name, digest)
    else:
        history.append(dict(step=0, seconds=0., monitor=fit_monitor(model, monitor, teacher, spectral, constants)))

    start = perf_counter()
    sums = torch.zeros(5, device=device, dtype=torch.float64)
    print(f"G seed {seed} {phase} from {step0}/{STEPS} "
          f"(short-test {info['seconds_per_update']:.4f}s/update)", flush=True)
    for step in range(step0+1, STEPS+1):
        values = matched_batch(stream, reference, step-1, spectral)
        sums += fit_step(model, opt, values, spectral, constants, "G_F", BATCH)
        if step % REPORT_EVERY:
            continue
        metrics = fit_monitor(model, monitor, teacher, spectral, constants)
        seconds = elapsed+perf_counter()-start
        history.append(dict(step=step, seconds=seconds, monitor=metrics,
                            training=dict(zip(STAT_FIELDS, (sums/REPORT_EVERY).tolist(), strict=True))))
        sums.zero_()
        if step in SNAPSHOTS:
            path = dest / f"step_{step:05d}.pt"
            save_state(path, dict(config=config, step=step, state=params.state_dict()))
            snapshots[path.name] = sha_file(path)
        save_state(last, dict(config=config, step=step, seconds=seconds, cursor=stream.cursor, history=history,
                              snapshots=snapshots, state=params.state_dict(), optimizer=opt.state_dict()))
        write_json(dest / "history.json", history)
        print(f"G seed {seed} {phase} {step}/{STEPS} off/P {metrics['all']['R_P_off']:.4f} "
              f"elapsed {seconds:.1f}s", flush=True)
    state = torch.load(last, map_location="cpu", weights_only=True)
    check(state["cursor"] == int(reference["source"][-1, -1])+1, "Conservative stream did not complete")
    result = dict(step=STEPS, config=config, seconds=history[-1]["seconds"], snapshots=snapshots,
                  checkpoint_sha256=sha_file(last), history_sha256=sha_file(dest / "history.json"))
    write_json(dest / "result.json", result)
    return result


def endpoint(seed, arm, lock, device):
    model, _, params, ancestor = build(seed, "continuation", arm, lock, device)
    saved, receipt = trained_state(seed, "continuation", lock)
    params.load_state_dict(saved["state"])
    return model.eval().requires_grad_(False), dict(
        seed=seed, arm=arm, checkpoint_sha256=receipt["checkpoint_sha256"],
        warmup_sha256=ancestor["checkpoint_sha256"], protocol_sha256=lock,
    )


def evaluate_conservative(arm, lock, device, workers):
    entry = entries("dev")["dev"]
    data = data_for("dev", entry, truth=True)
    tags = {seed: f"G_{arm}_{seed}" for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed, name in tags.items():
            model, inputs = endpoint(seed, arm, lock, device)
            wave, receipt = forecast("dev", name, model, data, {**inputs, "entry": entry["observed"]})
            score_one("dev", name, data, metadata("dev", data), wave,
                      dict(prediction=receipt, truth=entry["truth"]), pool, trace=True)
    locations = {name: [V6 / "score/dev" / name] for name in BASELINES}
    for name in (*tags.values(), *(method_name(arm, seed) for seed in SEEDS)):
        locations[name] = [RUN / "score/dev" / name]
    ledger = Ledger("conservative", locations)
    check(not any(row["failed"] for row in ledger.audit), "Conservative Route 3 scoring incomplete")
    bootstrap = Bootstrap(ledger)
    rows = []
    for seed, name in tags.items():
        for control in (method_name(arm, seed), "P"):
            for metric in ("complete", "zero_poles", "off_frf_relative_2hz"):
                rows.append(dict(seed=seed, method=name, reference=control, metric=metric,
                                 **paired(ledger, bootstrap, name, control, metric)))
    out = RUN / "comparison/conservative"
    write_csv(out / "paired.csv", rows)
    write_csv(out / "summary.csv", modal_summary(ledger))
    write_csv(out / "teacher_pairing.csv", list(success_pairs(ledger)))
    write_csv(out / "score_audit.csv", ledger.audit)
    flags = {name: engineering_points(ledger, name) for name in ledger.methods}
    gates = {str(seed): flags[name]["engineering"] and flags[name]["near_complete"] >= SCREEN_COUNT
             for seed, name in tags.items()}
    result = dict(arm=arm, flags=flags, qualified=gates, protocol_sha256=lock,
                  contrasts=[row for row in rows if row["metric"] == "complete"])
    frozen_json(out / "decision.json", result)
    return result


def run_potential(workers):
    setup()
    device = configure()
    with exclusive(RUN / "conservative"):
        arm, lock = selected()
        for seed in SEEDS:
            for phase in ("warmup", "continuation"):
                train_phase(seed, phase, arm, lock, device)
        return evaluate_conservative(arm, lock, device, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_potential(args.workers)
