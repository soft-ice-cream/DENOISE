"""Execute the locked T0 amplitude-coverage DSM pair and its sealed endpoint comparison."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import math
import msvcrt
import os
from pathlib import Path
import random
import sys
import time
import traceback

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from study_data import (CK, EMA_SHA, HERE, N, PILOT, PROJECT, PROTOCOL, SCALE, Draws,
                        append_jsonl, atomic_json, atomic_pt, file_lock_sources, panel_lock,
                        read, read_jsonl, require, sha, stamp, verified, verify_no_training_overlap)
from frozen_t0 import lineage_digest
from run_mix26 import state_digest
from source_bridge import load_verified_base_q


@contextmanager
def exclusive(out):
    with (out / "run.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def backend():
    require(torch.cuda.is_available(), "CUDA is required for both DSM arms")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    # Match the original trainable GPU path. No strict deterministic backward is requested.
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                gpu_free_bytes=torch.cuda.mem_get_info()[0], threads=torch.get_num_threads(),
                numpy=np.__version__, tf32_matmul=False, tf32_cudnn=False, autocast=False, sdpa="MATH",
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def cpu_state(net):
    return {name: t.detach().cpu().clone() for name, t in net.state_dict().items()}


def finite_state(state):
    if torch.is_tensor(state):
        return not (state.is_floating_point() or state.is_complex()) or bool(torch.isfinite(state).all())
    if isinstance(state, dict):
        return all(finite_state(v) for v in state.values())
    if isinstance(state, (tuple, list)):
        return all(finite_state(v) for v in state)
    if isinstance(state, float):
        return math.isfinite(state)
    return True


def same_state(left, right):
    if torch.is_tensor(left):
        return torch.is_tensor(right) and left.dtype == right.dtype and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_state(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same_state(x, y) for x, y in zip(left, right, strict=True))
    return left == right


def load_origin(c):
    verified(CK, c["source_checkpoint_sha256"])
    z = torch.load(CK, map_location="cpu", weights_only=False)
    require((z["arm"], z["seed"], z["global_step"], z["seen_global"]) ==
            ("T0", 7311, c["source_global_step"], 168000), "Unexpected T0 lineage")
    require(z["manifest_sha256"] == sha(PILOT / "DATA/manifest.json") and
            z["config_sha256"] == sha(PILOT / "config.json"), "T0 configuration or training manifest differs")
    require((read(PILOT / "DATA/manifest.json")["scale"], c["global_scale"]) == (SCALE, SCALE),
            "Normalization mismatch")
    require(state_digest(z["ema"]) == z["ema_sha256"] and
            lineage_digest(z["ema"]) == EMA_SHA == c["source_ema_sha256"] and finite_state(z["ema"]),
            "T0 EMA identity or finite check failed")
    return z["ema"]


def make_net(state, c, trainable=False):
    net = load_verified_base_q(device="cuda", trainable=trainable)
    net.load_state_dict(state, strict=True)
    require(net.sigma_data == c["sigma_data"] and all(p.dtype == torch.float32 for p in net.parameters()),
            "EDM parameterization or dtype differs")
    return net


def new_optimizer(net, c):
    cfg = c["train"]
    return torch.optim.AdamW(net.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                            weight_decay=cfg["weight_decay"])


def optimizer_step(state, step, net=None):
    slots = state["state"]
    require(set(slots) == (set() if step == 0 else set(state["param_groups"][0]["params"])),
            "Incomplete optimizer parameter states")
    require({int(s["step"]) for s in slots.values()} == (set() if step == 0 else {step}),
            "Optimizer and checkpoint steps disagree")
    if net is not None and step:
        for index, param in zip(state["param_groups"][0]["params"], net.parameters(), strict=True):
            for name in ("exp_avg", "exp_avg_sq"):
                tensor = slots[index][name]
                require(tensor.shape == param.shape and tensor.dtype == param.dtype,
                        f"Optimizer slot shape/dtype mismatch for {name}")


def training_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_snapshot():
    return dict(torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def gpu_batch(batch):
    u = torch.from_numpy(batch["u"]).cuda()[:, None]
    sigma = torch.from_numpy(batch["sigma"]).cuda()
    epsilon = torch.from_numpy(batch["epsilon"]).cuda()[:, None]
    weight = torch.from_numpy(batch["weight"]).cuda()
    return u, sigma, epsilon, weight


def backward(net, batch, micro):
    net.zero_grad(set_to_none=True)
    u, sigma, eps, weight = gpu_batch(batch)
    n = len(u)
    terms, unweighted = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for j in range(0, n, micro):
            sl = slice(j, j+micro)
            q = net(u[sl], sigma[sl])
            per_record = (q + eps[sl]).square().mean(dim=(1, 2))
            loss = (per_record * weight[sl]).sum()/n
            if not bool(torch.isfinite(q).all() and torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite q or weighted loss at micro batch {j}")
            loss.backward()
            terms.append(float(loss.detach()))
            unweighted.append(float(per_record.detach().sum()/n))
    return math.fsum(terms), math.fsum(unweighted)


def batch_identity(batch):
    return {key: batch[key] for key in ("input_hash", "shared_hash", "noise_hash", "sigma_hash", "permutation_hash")}


def lr_at(step, c):
    cfg = c["train"]
    return cfg["lr"]*min(step/cfg["warmup"], 1.)


def write_checkpoint(out, arm, step, total, seed, net, ema, optimizer, draws, lock_sha, latest):
    opt = optimizer.state_dict()
    raw, avg = cpu_state(net), cpu_state(ema)
    optimizer_step(opt, step, net)
    require(finite_state(raw) and finite_state(avg) and finite_state(opt), "Nonfinite candidate checkpoint")
    next_batch = draws.batch(arm, seed, step+1)
    payload = dict(version=1, arm=arm, scope="formal" if total == 1000 else "gpu_smoke",
                   step=step, total=total, seen=step*8, seed=seed, config_sha256=sha(PROTOCOL),
                   seal_sha256=lock_sha, source_checkpoint_sha256=sha(CK), source_ema_sha256=EMA_SHA,
                   scale=SCALE, sigma_data=net.sigma_data, model=raw, ema=avg, optimizer=opt,
                   raw_sha256=lineage_digest(raw), ema_sha256=lineage_digest(avg), rng=rng_snapshot(),
                   data_cursor=dict(next_step=step+1, **batch_identity(next_batch)),
                   next_lr=lr_at(step+1, draws.c), latest_train=latest)
    require(payload["source_checkpoint_sha256"] == draws.c["source_checkpoint_sha256"], "T0 file changed")
    atomic_pt(out / "last.pt", payload)
    if step in draws.c["train"]["snapshots"] or step == total:
        atomic_pt(out / f"step_{step:04d}.pt", payload)
    return payload


def checked_checkpoint(path, arm, total, seed, draws, lock_sha):
    z = torch.load(path, weights_only=False, map_location="cpu")
    require((z["arm"], z["total"], z["seed"], z["config_sha256"], z["seal_sha256"]) ==
            (arm, total, seed, sha(PROTOCOL), lock_sha) and z["scope"] == ("formal" if total == 1000 else "gpu_smoke"),
            "Checkpoint belongs to a different experiment")
    require((z["source_checkpoint_sha256"], z["source_ema_sha256"], z["scale"], z["sigma_data"]) ==
            (draws.c["source_checkpoint_sha256"], EMA_SHA, SCALE, draws.c["sigma_data"]),
            "Checkpoint origin or coordinates differ")
    step = z["step"]
    require(0 <= step <= total and z["seen"] == 8*step and z["next_lr"] == lr_at(step+1, draws.c),
            "Checkpoint counters or schedule differ")
    optimizer_step(z["optimizer"], step)
    require(finite_state([z["model"], z["ema"], z["optimizer"]]) and
            lineage_digest(z["model"]) == z["raw_sha256"] and lineage_digest(z["ema"]) == z["ema_sha256"],
            "Checkpoint tensor identity/finite verification failed")
    require(z["data_cursor"] == dict(next_step=step+1, **batch_identity(draws.batch(arm, seed, step+1))),
            "Counter-keyed next inputs changed")
    return z


def set_status(out, arm, total, step, state, latest=None, **extra):
    data = dict(state=state, arm=arm, step=step, total=total, seen=step*8,
                pid=os.getpid(), at=stamp(), latest_train=latest, **extra)
    atomic_json(out / "status.json", data)
    if state != "running":
        atomic_json(out / "summary.json", dict(data, completed_steps=state == "completed",
                                               quality_assessment="pending comparison"))


def record_interruption(out, exc, **context):
    diagnostic = dict(at=stamp(), pid=os.getpid(), error=repr(exc), traceback=traceback.format_exc(), **context)
    try:
        append_jsonl(out / "errors.jsonl", diagnostic)
        atomic_json(out / "error.json", diagnostic)
    except Exception as reporting_error:
        print(f"Error reporting also failed: {reporting_error!r}. Original: {diagnostic['traceback']}",
              file=sys.stderr, flush=True)
    return diagnostic


def train_arm(out, arm, draws, origin, *, total, seed, lock_sha, resume=False, until=None):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "last.pt"
    require(resume or not path.exists(), f"Output already contains a checkpoint at {out}")
    training_seed(seed)
    net = make_net(origin, draws.c, trainable=True)
    average = copy.deepcopy(net).eval().requires_grad_(False)
    cfg = draws.c["train"]
    opt = new_optimizer(net, draws.c)
    if path.exists():
        z = checked_checkpoint(path, arm, total, seed, draws, lock_sha)
        net.load_state_dict(z["model"], strict=True)
        average.load_state_dict(z["ema"], strict=True)
        opt.load_state_dict(z["optimizer"])
        optimizer_step(opt.state_dict(), z["step"], net)
        require(same_state(opt.state_dict(), z["optimizer"]), "AdamW did not restore exactly")
        restore_rng(z["rng"])
        step, latest = z["step"], z["latest_train"]
        require(lineage_digest(net.state_dict()) == z["raw_sha256"] and
                lineage_digest(average.state_dict()) == z["ema_sha256"], "Restored tensors differ")
        healthy = step
        del z
    else:
        step, latest, healthy = 0, None, None
    elapsed = time.perf_counter()
    try:
        if healthy is None:
            require(lineage_digest(net.state_dict()) == lineage_digest(average.state_dict()) == EMA_SHA,
                    "Step-0 parameters differ")
            write_checkpoint(out, arm, 0, total, seed, net, average, opt, draws, lock_sha, latest)
            healthy = 0
        set_status(out, arm, total, step, "running", latest, healthy_step=healthy, checkpoint=str(path))
        for step in range(step+1, (until or total)+1):
            batch = draws.batch(arm, seed, step)
            lr = lr_at(step, draws.c)
            opt.param_groups[0]["lr"] = lr
            loss, sampled_loss = backward(net, batch, cfg["micro_batch"])
            grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip_grad"], error_if_nonfinite=True))
            measure_delta = step == 1 or step % cfg["checkpoint_every"] == 0 or step == (until or total)
            if measure_delta:
                before = [p.detach().clone() for p in net.parameters()]
            append_jsonl(out / "updates.jsonl", dict(event="reserved", step=step, at=stamp(), pid=os.getpid()))
            opt.step()
            with torch.no_grad():
                for ep, p in zip(average.parameters(), net.parameters(), strict=True):
                    ep.lerp_(p, 1-cfg["ema_decay"])
                for eb, b in zip(average.buffers(), net.buffers(), strict=True):
                    eb.copy_(b)
                relative_update = (math.sqrt(math.fsum(float((p-b).double().square().sum())
                                                       for p, b in zip(net.parameters(), before, strict=True)) /
                                             math.fsum(float(b.double().square().sum()) for b in before))
                                   if measure_delta else None)
            records = batch["records"]
            latest = dict(step=step, seen=step*8, lr=lr, loss=loss, unweighted_sample_loss=sampled_loss,
                          grad_preclip=grad, clip_scale=min(1., cfg["clip_grad"]/(grad+1e-6)),
                          clipped=grad > cfg["clip_grad"], relative_parameter_update=relative_update,
                          cells=[r["cell"] for r in records], targeted=[r["targeted"] for r in records],
                          clean_rms=[r["clean_rms"] for r in records], weights=batch["weight"].tolist(),
                          sigma=batch["sigma"].tolist(), parents=[r["parent_sha256"] for r in records],
                          cleans=[r["clean_sha256"] for r in records], **batch_identity(batch), at=stamp())
            append_jsonl(out / "train.jsonl", latest)
            if step % cfg["checkpoint_every"] == 0 or step == (until or total):
                write_checkpoint(out, arm, step, total, seed, net, average, opt, draws, lock_sha, latest)
                healthy = step
            if step == 1 or step % 25 == 0 or step == (until or total):
                set_status(out, arm, total, step, "running", latest, healthy_step=healthy, checkpoint=str(path))
            if step % 250 == 0 or step == (until or total):
                print(f"{arm} step {step}/{total}, {time.perf_counter()-elapsed:.1f} s since launch", flush=True)
        final_step = until or total
        set_status(out, arm, total, final_step, "completed" if final_step == total else "paused",
                   latest, healthy_step=healthy, checkpoint=str(path), elapsed_s=time.perf_counter()-elapsed)
    except BaseException as exc:
        diagnostic = record_interruption(out, exc, arm=arm, attempted_step=step, last_known_healthy_step=healthy)
        try:
            if path.is_file():
                # Atomic save can finish before an auxiliary file fails.
                healthy = checked_checkpoint(path, arm, total, seed, draws, lock_sha)["step"]
            set_status(out, arm, total, step, "failed", latest, healthy_step=healthy, checkpoint=str(path),
                       error=diagnostic["error"])
        except Exception as reporting_error:
            print(f"Status write after failure: {reporting_error!r}", file=sys.stderr, flush=True)
        raise
    return time.perf_counter()-elapsed


def verified_rows(out, arm, total, seed, draws, lock_sha):
    z = checked_checkpoint(out / "last.pt", arm, total, seed, draws, lock_sha)
    end = checked_checkpoint(out / f"step_{total:04d}.pt", arm, total, seed, draws, lock_sha)
    require(z["step"] == end["step"] == total and z["raw_sha256"] == end["raw_sha256"] and
            z["ema_sha256"] == end["ema_sha256"] and same_state(z["optimizer"], end["optimizer"]),
            "Endpoint snapshot and last.pt disagree")
    status = read(out / "status.json")
    require((status["state"], status["step"], status["seen"], status["healthy_step"]) ==
            ("completed", total, 8*total, total), f"{arm} is incomplete")
    by_step = {r["step"]: r for r in read_jsonl(out/"train.jsonl") if r["step"] <= total}
    require(sorted(by_step) == list(range(1, total+1)) and by_step[total] == z["latest_train"],
            f"{arm} training log does not match the completed checkpoint")
    return [by_step[k] for k in range(1, total+1)]


def verify_pair(rows_a, rows_b):
    for a, b in zip(rows_a, rows_b, strict=True):
        require(a["step"] == b["step"] and all(a[k] == b[k] for k in
                ("shared_hash", "noise_hash", "sigma_hash", "permutation_hash", "lr")),
                f"A/B paired streams disagree at step {a['step']}")
        keep = [i for i, flag in enumerate(b["targeted"]) if not flag]
        require(sum(b["targeted"]) == 2 and not any(a["targeted"]) and
                all(a["cleans"][i] == b["cleans"][i] and a["parents"][i] == b["parents"][i] for i in keep),
                f"A/B clean sharing differs at step {a['step']}")


def smoke(out, c, draws, origin, environment):
    require(np.all(draws.alpha > 0) and abs(draws.alpha.sum()-1) < 1e-14 and
            abs(draws.beta.sum()-1) < 1e-14 and np.max(abs(draws.weights*draws.beta-draws.alpha)) < 3e-8,
            "Nine-cell weighting does not preserve the source law")
    small = (np.arange(9)+1.)**2
    restored = float((draws.beta.ravel()*draws.weights.ravel()) @ small)
    require(abs(restored-float(draws.alpha.ravel()@small)) < 2e-6, "Weighted moment fails")
    seed = c["smoke_seed"]
    starts, gradients, opening = [], {}, []
    for arm in ("A", "B"):
        batch = draws.batch(arm, seed, 1)
        b = gpu_batch(draws.batch("A", seed, 0))
        net = make_net(origin, c, trainable=True)
        net.eval()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            starts.append(net(b[0], torch.linspace(.003, 1., len(b[0]), device="cuda")).cpu())
        net.train()
        l1, _ = backward(net, batch, len(batch["u"]))
        g1 = torch.cat([p.grad.detach().cpu().ravel() for p in net.parameters()]).double()
        l2, _ = backward(net, batch, c["train"]["micro_batch"])
        g2 = torch.cat([p.grad.detach().cpu().ravel() for p in net.parameters()]).double()
        grad_diff = float((g1-g2).norm()/g1.norm())
        gradients[arm] = dict(full=l1, micro=l2, gradient_relative_l2=grad_diff,
                              closure_checks=2, gradient_tolerance=1e-4)
        require(math.isfinite(grad_diff) and grad_diff <= 1e-4 and abs(l1-l2) <= 1e-6*(1+l1),
                f"{arm} real-network gradient accumulation mismatch {grad_diff:g}")
        del net
        seconds = train_arm(out/arm, arm, draws, origin, total=2, seed=seed, lock_sha="gpu_smoke", until=1)
        seconds += train_arm(out/arm, arm, draws, origin, total=2, seed=seed, lock_sha="gpu_smoke", resume=True)
        opening.append(seconds)
    require(torch.equal(starts[0], starts[1]) and bool(torch.isfinite(starts[0]).all()), "Step-0 outputs differ")
    runs = [verified_rows(out/arm, arm, 2, seed, draws, "gpu_smoke") for arm in ("A", "B")]
    verify_pair(*runs)
    atomic_json(out/"SUMMARY.json", dict(state="passed", at=stamp(), updates_per_arm=2, restored_from_step=1,
        source_ema_sha256=EMA_SHA, protocol_sha256=sha(PROTOCOL), sources=file_lock_sources(include_evaluator=False),
        same_start_output=True, weighting_and_pairing_verified=True, gradient_checks=gradients,
        environment=environment, seconds_by_arm=dict(zip(("A", "B"), opening, strict=True))))
    print("GPU smoke passed. Both arms advanced 1 + restored 1, with paired input streams.", flush=True)


def formal(out, c, draws, origin, environment, resume):
    from evaluate_pair import evaluate

    seal_file = out / "SEAL.json"
    sources = file_lock_sources()
    short = read(HERE / "gpu_smoke/SUMMARY.json")
    require(short["state"] == "passed" and short["protocol_sha256"] == sha(PROTOCOL) and
            short["sources"] == file_lock_sources(include_evaluator=False),
            "Two-step GPU checks must match the formal training sources")
    if seal_file.exists():
        require(resume, "Use explicit --resume for an existing formal output")
        lock = read(seal_file)
        require(lock["sources"] == sources and lock["protocol_sha256"] == sha(PROTOCOL), "Formal lock changed")
    else:
        require(not any((out / a / "last.pt").exists() for a in ("A", "B")), "Checkpoints without sealed protocol")
        lock = panel_lock(out, c, draws, sources)
    lock_sha = sha(seal_file)
    total, seed = c["train"]["steps"], c["train_seed"]
    state = dict(pid=os.getpid(), protocol_sha256=sha(PROTOCOL), seal_sha256=lock_sha, environment=environment)
    def status(stage, **extra):
        atomic_json(out/"STATUS.json", dict(state, stage=stage, at=stamp(), **extra))
    status("sealed")
    print(f"Sealed evaluation panels: {[(k, v['parents']) for k, v in lock['panels'].items()]}", flush=True)
    completed = []
    for arm in ("A", "B"):
        status("training", arm=arm, completed_arms=completed.copy())
        arm_out = out / arm
        previous = read(arm_out/"status.json") if (arm_out/"status.json").exists() else {}
        if previous.get("state") != "completed":
            train_arm(arm_out, arm, draws, origin, total=total, seed=seed, lock_sha=lock_sha, resume=resume)
        verified_rows(arm_out, arm, total, seed, draws, lock_sha)
        completed.append(arm)
    runs = [verified_rows(out/a, a, total, seed, draws, lock_sha) for a in completed]
    verify_pair(*runs)
    verify_no_training_overlap(out, runs, lock)
    status("evaluating", completed_arms=completed)
    evaluate(out, c, draws, lock, origin, runs)
    require(file_lock_sources() == sources, "A protected input or experiment source changed during execution")
    status("completed", completed_arms=completed, decision=read(out/"DECISION.json")["state"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "run"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.mode != "run":
        parser.error("--resume is for the formal run")
    out = HERE / ("run01" if args.mode == "run" else "gpu_smoke")
    out.mkdir(parents=True, exist_ok=args.resume)
    with exclusive(out):
        try:
            environment = backend()
            c = read(PROTOCOL)
            draws = Draws(c)
            origin = load_origin(c)
            if args.mode == "smoke":
                smoke(out, c, draws, origin, environment)
            else:
                formal(out, c, draws, origin, environment, args.resume)
        except BaseException as exc:
            record_interruption(out, exc, mode=args.mode)
            try:
                previous = read(out/"STATUS.json") if (out/"STATUS.json").exists() else {}
                atomic_json(out/"STATUS.json", dict(previous, last_stage=previous.get("stage"),
                                                    stage="failed", at=stamp(), error=repr(exc)))
            except Exception as reporting_error:
                print(f"Run status error: {reporting_error!r}", file=sys.stderr, flush=True)
            raise


if __name__ == "__main__":
    main()
