"""Train the prescribed warm adaptation and shared-batch supervision branches."""

from copy import deepcopy
from hashlib import sha256
from math import cos, pi
from time import perf_counter

from v14_grid_common import RUN, check, np, read_json, sha_file, source_hashes, status, verify_sources, write_json
from v14_acquisition import acquisition, dictionary
from v14_data import MixtureStream
from v14_model import NativePotential
from v12_common import CALIBRATION
from v6_common import write_npz
from v6_evaluate import physical_prediction
from train import save_state
import torch

TRAINING = RUN / "training"
PROTOCOL = RUN / "training_protocol.json"
BATCH = 32
CHECKPOINT_EVERY = 500
WARM_STEPS = 8000
FORMAL_STEPS = 24000
BACKBONE_LR = 1e-4
HEAD_LR = 3e-4
MIN_LR = 1e-5


def loss_weights(parents, fs, n):
    native = acquisition(fs, n)
    region, _ = dictionary(fs, n)
    bins = native.freq[region]
    weights = np.full((len(parents), len(bins)), 1./len(bins), dtype=np.float64)
    inverse = 1. / (native.fs * native.nominal_force[region])
    for i, row in enumerate(parents):
        if row["group"].startswith("P4"):
            distance = np.min(abs(bins[:, None]-row["fd"]), axis=1)
            off = .5-.5*np.cos(np.pi*np.clip(distance-1.5, 0., 1.))
            weights[i] = off*abs(inverse)**2
            weights[i] /= weights[i].sum()
    check(np.isfinite(weights).all(), "A peak-exterior training band is empty")
    return region, weights.astype(np.float32)


def build_optimizer(model):
    return torch.optim.Adam([
        {"params": model.base.parameters(), "lr": BACKBONE_LR},
        {"params": model.head.parameters(), "lr": HEAD_LR},
    ], betas=(.9, .999), eps=1e-8, weight_decay=0.)


def arm_update(model, optimizer, raw, target, sigma, fs, region, weights, micro, constants):
    optimizer.zero_grad(set_to_none=True)
    stats = torch.zeros(3, dtype=raw.dtype, device=raw.device)
    for start in range(0, len(raw), micro):
        sl = slice(start, start+micro)
        residual = model(raw[sl], sigma[sl], fs, create_graph=True)-target[sl]
        s = torch.fft.rfft(residual, norm="ortho")[:, region]
        total_time = residual.square().mean(1).sum()/len(raw)
        total_off = (weights[sl]*(s.real.square()+s.imag.square())).sum()/len(raw)
        cost = constants["scale"]*(total_time+constants["weight"]*total_off)
        cost.backward()
        stats += torch.stack((total_time.detach(), total_off.detach(), cost.detach()))
    norms = torch.stack([torch.nn.utils.clip_grad_norm_(g["params"], 1., error_if_nonfinite=True)
                         for g in optimizer.param_groups]).detach()
    optimizer.step()
    return torch.cat((stats, norms, (norms > 1.).float()))


def prepare_batch(batch, device, need_teacher):
    y, clean, sigma = (torch.from_numpy(batch[key]).to(device=device) for key in ("raw", "clean", "sigma"))
    names = {"clean": clean}
    if need_teacher:
        seen = batch["teacher"]
        teacher = batch["clean"].copy()
        if seen.any():
            teacher[seen] = physical_prediction(batch["raw"][seen], batch["sigma"][seen])
        names["mixed"] = torch.from_numpy(teacher).to(device=device)
    region, weights = loss_weights(batch["parents"], batch["fs"], batch["n"])
    digest = sha256()
    for key in ("indices", "raw", "clean", "sigma", "teacher"):
        digest.update(batch[key].tobytes())
    if need_teacher:
        digest.update(teacher.tobytes())
    return y, sigma, names, region, torch.from_numpy(weights).to(device), digest.digest()


def file_for(phase, seed, step):
    return TRAINING / phase / f"seed_{seed}" / f"step_{step:05d}.pt"


def load_state(path):
    receipt = read_json(path.with_suffix(".json"))
    verify_sources(receipt["files"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state["step"] == receipt["step"] and state["config"] == receipt["config"],
          "Stored training state differs from its milestone receipt")
    return state


def to_milestone(directory, stored):
    step = stored["step"]
    path = directory/f"step_{step:05d}.pt"
    receipt_file = path.with_suffix(".json")
    schedule = path.with_name(f"schedule_{step:05d}.npz")
    history = path.with_name(f"history_{step:05d}.json")
    save_state(path, stored)
    write_npz(schedule, **{name: array.numpy() for name, array in stored["audit"].items()})
    write_json(history, stored["history"])
    result = dict(step=step, config=stored["config"], updates={arm: step for arm in stored["models"]},
                  seconds=stored["history"][-1]["seconds"], files=source_hashes([path, schedule, history]))
    write_json(receipt_file, result)
    return result


def train_until(legacy, spec, seed, phase, mixture, fraction, arms, target, device, microbatches, warm_phase=None):
    directory = file_for(phase, seed, target).parent
    directory.mkdir(parents=True, exist_ok=True)
    end = file_for(phase, seed, target)
    former = file_for(warm_phase, seed, WARM_STEPS) if warm_phase else None
    start_hash = sha_file(former) if former else spec["checkpoint_sha256"]
    config = dict(phase=phase, seed=seed, mixture=mixture, fraction=fraction, targets=arms,
                  start_sha256=start_hash, protocol_sha256=sha_file(PROTOCOL), micro=microbatches,
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(device))
    if end.with_suffix(".json").exists():
        row = read_json(end.with_suffix(".json"))
        check(row["config"] == config and row["step"] == target, "Incompatible completed milestone")
        verify_sources(row["files"])
        return row
    models = {arm: NativePotential(legacy).eval().requires_grad_(True) for arm in arms}
    optimizers = {arm: build_optimizer(model) for arm, model in models.items()}
    if former:
        warm = load_state(former)
        for arm, model in models.items():
            model.load_state_dict(warm["models"]["warm"], strict=True)
            optimizers[arm].load_state_dict(deepcopy(warm["optimizers"]["warm"]))
    constants = read_json(CALIBRATION)
    latest = directory/"last.pt"
    step0, history, elapsed = 0, [], 0.
    audit = {"grid": torch.empty((target, 2), dtype=torch.int32),
             "indices": torch.empty((target, BATCH), dtype=torch.int32),
             "sigma": torch.empty((target, BATCH), dtype=torch.float32),
             "teacher_mask": torch.empty((target, BATCH), dtype=torch.bool),
             "rejected": torch.empty(target, dtype=torch.int32),
             "digest": torch.empty((target, 32), dtype=torch.uint8)}
    if latest.exists():
        stored = torch.load(latest, map_location="cpu", weights_only=True)
        check(stored["config"] == config, "Attempted to resume with different v14 settings")
        step0, history = stored["step"], stored["history"]
        check(step0 <= target and history[-1]["step"] == step0 and
              all(len(x) == step0 for x in stored["audit"].values()), "Training audit is incomplete")
        if step0 == target:
            return to_milestone(directory, stored)
        elapsed = history[-1]["seconds"]
        for arm, model in models.items():
            model.load_state_dict(stored["models"][arm], strict=True)
            optimizers[arm].load_state_dict(stored["optimizers"][arm])
        for key in audit:
            audit[key][:step0] = stored["audit"][key]
        del stored
    previous_steps = WARM_STEPS if former else 0
    stream = MixtureStream(mixture, seed, fraction, "joint" if former else "warm")
    needs_teacher = "mixed" in arms.values()
    totals = {arm: torch.zeros(7, dtype=torch.float64, device=device) for arm in arms}
    recent_rejections, recent_labels = 0, 0
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    status("training", phase=phase, seed=seed, step=step0, target=target, arms=list(arms))
    for i in range(step0, target):
        batch = stream.batch(i)
        fs, n = batch["fs"], batch["n"]
        region_key = f"{fs}/{n}"
        raw, sigma, supervisors, region, weights, fingerprint = prepare_batch(batch, device, needs_teacher)
        for arm, mode in arms.items():
            optimizer = optimizers[arm]
            if former:
                e = .5*(1.+cos(pi*i/(FORMAL_STEPS-1)))
                for j, initial in enumerate((BACKBONE_LR, HEAD_LR)):
                    optimizer.param_groups[j]["lr"] = MIN_LR+(initial-MIN_LR)*e
            totals[arm] += arm_update(models[arm], optimizer, raw, supervisors[mode], sigma, fs, region,
                                      weights, microbatches[region_key], constants)
        audit["grid"][i] = torch.tensor((fs, n), dtype=torch.int32)
        for key, raw_key in (("indices", "indices"), ("sigma", "sigma"), ("teacher_mask", "teacher")):
            audit[key][i] = torch.as_tensor(batch[raw_key], dtype=audit[key].dtype)
        audit["rejected"][i] = batch["rejected"]
        audit["digest"][i] = torch.tensor(list(fingerprint), dtype=torch.uint8)
        recent_rejections += batch["rejected"]
        recent_labels += int(batch["teacher"].sum())
        step = i+1
        if step % CHECKPOINT_EVERY:
            continue
        for optimizer in optimizers.values():
            check({int(x["step"]) for x in optimizer.state.values()} == {previous_steps+step},
                  "Adam ages differ from the paired schedule")
        stats_fields = ("wave", "spectral", "objective", "backbone_norm", "head_norm", "backbone_clip", "head_clip")
        measures = {arm: dict(zip(stats_fields, (value/CHECKPOINT_EVERY).tolist(), strict=True))
                    for arm, value in totals.items()}
        check(all(np.isfinite(list(m.values())).all() for m in measures.values()), "Nonfinite objective")
        seconds = elapsed+perf_counter()-started
        history.append(dict(step=step, seconds=seconds, stats=measures,
                            teacher_eligible=recent_labels, rejected=recent_rejections,
                            peak_memory=torch.cuda.max_memory_allocated(device)))
        stored = dict(config=config, step=step, history=history, audit={k: v[:step].clone() for k, v in audit.items()},
                      models={arm: model.state_dict() for arm, model in models.items()},
                      optimizers={arm: optimizer.state_dict() for arm, optimizer in optimizers.items()})
        save_state(latest, stored)
        status("training", phase=phase, seed=seed, step=step, target=target, arms=list(arms),
               seconds=seconds, stats=measures)
        print(f"{phase} seed {seed}: {step}/{target} in {seconds:.1f} s, " +
              ", ".join(f"{a} loss {m['objective']:.6g}" for a, m in measures.items()), flush=True)
        for value in totals.values():
            value.zero_()
        recent_rejections, recent_labels = 0, 0
    return to_milestone(directory, stored)


def checkpoint_models(legacy, phase, step):
    models = {}
    for seed, old in legacy.items():
        path = file_for(phase, seed, step)
        state = load_state(path)
        for arm, weights in state["models"].items():
            model = NativePotential(old).eval().requires_grad_(False)
            model.load_state_dict(weights, strict=True)
            name = f"{phase}_{arm}_{seed}_{step:05d}"
            models[name] = (model, dict(seed=seed, arm=arm, phase=phase, step=step,
                                        checkpoint=str(path), checkpoint_sha256=sha_file(path)))
    return models
