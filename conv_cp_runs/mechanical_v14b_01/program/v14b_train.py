"""Run paired v14b updates and audit the historical clean arm before reusing it."""

from hashlib import sha256
from math import cos, pi
from time import perf_counter

from v14b_common import (
    ANCHOR, ANCHOR_FRACTION, DATA, HISTORY, MIXTURE, PROTOCOL, RUN, SEEDS, V14, check,
    frozen_json, grid_name, module_options, np, read_json, read_npz, sha_file, source_hashes, status, support,
    verify_sources, write_json,
)
from v14_data import MixtureStream, TRAIN_NOISE
import v14_data
from v14_model import NativePotential
from v14_train import (
    BACKBONE_LR, BATCH, CHECKPOINT_EVERY, HEAD_LR, arm_update, build_optimizer, loss_weights,
    prepare_batch as legacy_prepare_batch,
)
from v12_common import CALIBRATION
from v2_support import key_seed
from v4_train import state_digest
from v6_evaluate import physical_prediction, physical_teacher
from v6_common import write_npz
from train import save_state
import torch

ARMS = ("clean", "P")
MILESTONES = {"indomain": (4000,), "mixed": (4000, 8000), "retry": (4000, 8000), "equal": (8000,)}
INPUT_KEYS = ("indices", "raw", "clean", "sigma", "teacher")
STATS = ("wave", "spectral", "objective", "backbone_norm", "head_norm", "backbone_clip", "head_clip")


class IndomainStream(MixtureStream):
    """Reuse the v14 observation sampler with an independent all-anchor schedule."""

    def __init__(self, seed):
        super().__init__(MIXTURE, seed, ANCHOR_FRACTION, "v14b_indomain")
        check(len(self.groups["P4_anchor"]) == 1200, "The fixed original P4 bank changed")

    def schedule_block(self, index):
        return [ANCHOR]*100, [["P4_anchor"]*BATCH for _ in range(100)]


def stream_for(phase, seed, mixture=MIXTURE):
    if phase == "indomain":
        return IndomainStream(seed)
    data_dir = v14_data.DATA if mixture == MIXTURE else DATA
    with module_options(v14_data, DATA=data_dir):
        return MixtureStream(mixture, seed, ANCHOR_FRACTION, "warm")


def input_digest(batch):
    digest = sha256()
    for key in INPUT_KEYS:
        digest.update(batch[key].tobytes())
    return digest.digest()


def tensor_digest(record):
    return sha256(record.tobytes()).digest()


def check_teacher_mask(batch, phase):
    mask = batch["teacher"]
    grid = batch["fs"], batch["n"]
    labels = np.asarray([p["group"] == "P4_anchor" and p["onset"] == 0.
                         for p in batch["parents"]], dtype=bool)
    if grid != ANCHOR:
        labels[:] = False
    expected = BATCH if phase == "indomain" else 18 if grid == ANCHOR else 0
    check(np.array_equal(mask, labels) and int(mask.sum()) == expected and support(batch["sigma"]).all(),
          f"Invalid teacher mask or sigma support on {grid_name(grid)}; parent IDs " +
          ",".join(p["parent"] for p in batch["parents"]))


class TeacherTargets:
    """Reuse frozen P predictions on each original mixed batch in the retry."""

    def __init__(self, phase, seed, mixture):
        self.phase = phase
        self.folder = DATA / "teacher_cache" / mixture / f"seed_{seed}"
        self.archive = None
        self.pending = []
        self.cached = 0
        self.evaluated = 0
        self.seconds = 0.

    def for_step(self, step, batch, digest):
        mask = batch["teacher"]
        if not mask.any():
            return batch["clean"]
        started = perf_counter()
        if self.phase in ("mixed", "retry"):
            self._open_block(step)
        if self.archive is not None:
            check(step in self.archive, f"Missing cached P batch {step}")
            old_input, wave = self.archive[step]
            check(old_input == digest, f"Stale cached teacher target at step {step+1}")
            self.cached += 1
        else:
            try:
                wave = physical_prediction(batch["raw"][mask], batch["sigma"][mask])
                check(wave.shape == batch["clean"][mask].shape and wave.dtype == np.float32
                      and np.isfinite(wave).all(), "Expected finite float32 P targets")
            except Exception as error:
                ids = [p["parent"] for p, use in zip(batch["parents"], mask, strict=True) if use]
                raise RuntimeError(f"Teacher failed at step {step+1}, parents {ids}") from error
            if self.phase in ("mixed", "retry"):
                self.pending.append((step, np.frombuffer(digest, dtype=np.uint8), wave))
            self.evaluated += 1
        target = batch["clean"].copy()
        target[mask] = wave
        self.seconds += perf_counter()-started
        return target

    def _open_block(self, step):
        path = self.folder / f"block_{step//100:03d}.npz"
        if getattr(self, "path", None) == path:
            return
        self.flush()
        self.path, self.archive = path, None
        receipt = path.with_suffix(".json")
        if path.exists() and receipt.exists():
            info = read_json(receipt)
            check(sha_file(path) == info["sha256"] and info["teacher"] == read_json(PROTOCOL)["teacher"],
                  f"Teacher cache identity changed for {path}")
            archive = read_npz(path)
            check(len(archive["step"]) == len(set(archive["step"])) == 40
                  and archive["wave"].shape == (40, 18, ANCHOR[1]) and np.isfinite(archive["wave"]).all(),
                  f"Invalid cached teacher block: {path}")
            self.archive = {int(i): (digest.tobytes(), wave) for i, digest, wave in
                            zip(archive["step"], archive["input"], archive["wave"], strict=True)}

    def flush(self):
        if self.pending:
            check(len(self.pending) == 40, "A closed mixed block must contain 40 teacher batches")
            steps, inputs, waves = zip(*self.pending, strict=True)
            write_npz(self.path, step=np.asarray(steps), input=np.stack(inputs), wave=np.stack(waves))
            write_json(self.path.with_suffix(".json"),
                       dict(sha256=sha_file(self.path), teacher=read_json(PROTOCOL)["teacher"]))
            self.pending.clear()


def tensor_batch(batch, teacher_target, device):
    grid = batch["fs"], batch["n"]
    raw, sigma = (torch.from_numpy(batch[key]).to(device) for key in ("raw", "sigma"))
    region, weights = loss_weights(batch["parents"], *grid)
    targets = {"clean": torch.from_numpy(batch["clean"]).to(device)}
    if teacher_target is not None:
        targets["P"] = torch.from_numpy(teacher_target).to(device)
    return raw, sigma, targets, region, torch.from_numpy(weights).to(device)


def old_path(seed, step):
    return V14 / "training" / "warmup_retry" / f"seed_{seed}" / f"step_{step:05d}.pt"


def reuse_clean(legacy, specs, protocol, device):
    """Verify every original observation digest and compare independent short clean runs."""
    path = RUN / "historical_reuse.json"
    if path.exists():
        saved = read_json(path)
        check(saved["protocol_sha256"] == sha_file(PROTOCOL), "Historical audit protocol changed")
        verify_sources(saved["files"])
        return saved
    reference = read_json(V14 / "development_decision.json")
    files, outcomes = [], {}
    constants = read_json(CALIBRATION)
    for seed in SEEDS:
        status("auditing_historical_batches", seed=seed)
        stream = stream_for("mixed", seed)
        receipts = {}
        for step in MILESTONES["mixed"]:
            endpoint = old_path(seed, step)
            receipt_path = endpoint.with_suffix(".json")
            receipt = read_json(receipt_path)
            verify_sources(receipt["files"])
            state = torch.load(endpoint, weights_only=True, map_location="cpu")
            cfg = state["config"]
            name = f"warmup_retry_warm_{seed}_{step:05d}"
            score = V14 / "score" / "dev" / name / "audit.json"
            verify_sources(read_json(score)["files"])
            check(reference["development"]["warmup_retry"][str(step)][name]["near_scored"] == 384
                  and cfg == receipt["config"] and state["step"] == receipt["step"] == step
                  and cfg["phase"] == "warmup_retry" and cfg["targets"] == {"warm": "clean"}
                  and cfg["seed"] == seed and cfg["mixture"] == MIXTURE and cfg["fraction"] == ANCHOR_FRACTION
                  and cfg["start_sha256"] == specs[seed]["checkpoint_sha256"]
                  and cfg["protocol_sha256"] == sha_file(HISTORY) and cfg["micro"] == protocol["microbatches"]
                  and cfg["torch"] == str(torch.__version__) and cfg["device"] == torch.cuda.get_device_name(device),
                  f"Historical optimizer or protocol mismatch at {endpoint}")
            stored = state["optimizers"]["warm"]
            expected_opt = [(BACKBONE_LR, (.9, .999), 1e-8, 0.), (HEAD_LR, (.9, .999), 1e-8, 0.)]
            check([(g["lr"], g["betas"], g["eps"], g["weight_decay"]) for g in stored["param_groups"]]
                  == expected_opt and {int(v["step"]) for v in stored["state"].values()} == {step},
                  f"Historical Adam state mismatch at {endpoint}")
            receipts[step] = {k: v.numpy() for k, v in state["audit"].items()}
            files.extend([receipt_path, *receipt["files"], score, *read_json(score)["files"]])
        midpoint, endpoint = (receipts[step] for step in MILESTONES["mixed"])
        check(all(np.array_equal(small, endpoint[k][:len(small)]) for k, small in midpoint.items()),
              f"Historical 4,000-step audit differs from the 8,000-step prefix for seed {seed}")
        grids = set()
        experimental, canonical = new_models(legacy[seed], ARMS)
        optimizers = [build_optimizer(model) for model in (experimental, canonical)]
        comparison_rng = np.random.default_rng(key_seed(TRAIN_NOISE, "v14b_short_replay"))
        probe = set(comparison_rng.choice(100, size=12, replace=False))
        total_valid = 0
        for i, archived_hash in enumerate(endpoint["digest"]):
            batch = stream.batch(i)
            check_teacher_mask(batch, "mixed")
            digest = input_digest(batch)
            grid = batch["fs"], batch["n"]
            check(digest == archived_hash.tobytes() and np.array_equal(grid, endpoint["grid"][i])
                  and np.array_equal(batch["indices"], endpoint["indices"][i])
                  and np.array_equal(batch["sigma"], endpoint["sigma"][i])
                  and np.array_equal(batch["teacher"], endpoint["teacher_mask"][i])
                  and batch["rejected"] == endpoint["rejected"][i],
                  f"Historical input digest differs for seed {seed}, step {i+1}")
            total_valid += int(batch["teacher"].sum())
            if i in probe:
                a, s, t, r, w = tensor_batch(batch, None, device)
                aa, ss, tt, rr, ww, old_digest = legacy_prepare_batch(batch, device, False)
                check(digest == old_digest and r == rr and torch.equal(w, ww), "Loss or input replay changed")
                micro = protocol["microbatches"][grid_name(grid)]
                x = arm_update(experimental, optimizers[0], a, t["clean"], s, grid[0], r, w, micro, constants)
                y = arm_update(canonical, optimizers[1], aa, tt["clean"], ss, grid[0], rr, ww, micro, constants)
                check(torch.equal(x, y), "An individual short clean update differs")
                grids.add(grid_name(grid))
        check(state_digest(experimental.state_dict()) == state_digest(canonical.state_dict()),
              "Short clean replay model states differ")
        outcomes[seed] = dict(compared=len(endpoint["digest"]), eligible=total_valid,
                              short_updates=len(probe), short_grids=sorted(grids))
        print(f"Seed {seed}: {len(endpoint['digest']):,} frozen input hashes and {len(probe)} clean updates match",
              flush=True)
    result = dict(reusable=True, audit=outcomes, files=source_hashes(files), protocol_sha256=sha_file(PROTOCOL))
    write_json(path, result)
    return result


def new_models(legacy, arms):
    return [NativePotential(legacy).eval().requires_grad_(True) for _ in arms]


def checkpoint(phase, seed, step):
    return RUN / "training" / phase / f"seed_{seed}" / f"step_{step:05d}.pt"


def label(phase, arm, seed, step):
    return f"v14b_{phase}_{arm}_{seed}_{step:05d}"


def learning_rates(scheduled, index):
    if not scheduled:
        return BACKBONE_LR, HEAD_LR
    peaks = 3e-5, 1e-4
    if index < 500:
        return tuple(peak*(index+1)/500 for peak in peaks)
    factor = .5*(1.+cos(pi*(index-499)/7500))
    return tuple(1e-5+(peak-1e-5)*factor for peak in peaks)


def latest_state(phase, seed, end, config):
    final = checkpoint(phase, seed, end)
    rolling = final.with_name("last.pt")
    if final.with_suffix(".json").is_file():
        verify_sources(read_json(final.with_suffix(".json"))["files"])
        state = torch.load(final, weights_only=True, map_location="cpu")
        check(state["config"] == config and state["step"] == end, f"Changed completed milestone {final}")
        return state
    paths = [checkpoint(phase, seed, step) for step in MILESTONES[phase] if step <= end]
    if rolling.is_file():
        paths.append(rolling)
    candidates = []
    for path in paths:
        if path.is_file():
            receipt = path.with_suffix(".json")
            if path != rolling and receipt.is_file():
                verify_sources(read_json(receipt)["files"])
            state = torch.load(path, weights_only=True, map_location="cpu")
            check(state["config"] == config and 0 < state["step"] <= end
                  and int(state["history"][-1]["step"]) == state["step"]
                  and all(len(arr) == state["step"] for arr in state["audit"].values()),
                  f"Refusing to resume incompatible checkpoint {path}")
            candidates.append((state["step"], path == rolling, state))
    return max(candidates, key=lambda item: item[:2])[-1] if candidates else None


def save_milestone(path, state):
    save_state(path, state)
    write_json(path.with_suffix(".json"),
               dict(seed=state["config"]["seed"], phase=state["config"]["phase"], step=state["step"],
                    arms=list(state["models"]), seconds=state["history"][-1]["seconds"],
                    files=source_hashes([path])))


def train(legacy, spec, seed, phase, end, arms, protocol, device, *, mixture=MIXTURE, scheduled=False,
          historical=False):
    final = checkpoint(phase, seed, end)
    final.parent.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, phase=phase, arms=list(arms), start_sha256=spec["checkpoint_sha256"],
                  protocol_sha256=sha_file(PROTOCOL), scheduled=scheduled,
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
                  mixture=mixture, historical=historical)
    previous = latest_state(phase, seed, end, config)
    step0 = previous["step"] if previous else 0
    if step0 == end:
        if not final.with_suffix(".json").exists():
            save_milestone(final, previous)
        return previous["history"][-1]
    models = dict(zip(arms, new_models(legacy, arms), strict=True))
    optimizers = {arm: build_optimizer(model) for arm, model in models.items()}
    data = stream_for(phase, seed, mixture)
    teacher = TeacherTargets(phase, seed, mixture) if "P" in arms else None
    constants = read_json(CALIBRATION)
    history = previous["history"] if previous else []
    elapsed = history[-1]["seconds"] if history else 0.
    audit = dict(grid=torch.empty((end, 2), dtype=torch.int32),
                 indices=torch.empty((end, BATCH), dtype=torch.int32),
                 sigma=torch.empty((end, BATCH), dtype=torch.float32),
                 input_sha=torch.empty((end, 32), dtype=torch.uint8),
                 target_clean_sha=torch.empty((end, 32), dtype=torch.uint8),
                 target_p_sha=torch.zeros((end, 32), dtype=torch.uint8),
                 eligible=torch.empty((end, BATCH), dtype=torch.bool),
                 rejected=torch.empty((end,), dtype=torch.int32),
                 rates=torch.empty((end, 2), dtype=torch.float64))
    if previous:
        for arm in arms:
            models[arm].load_state_dict(previous["models"][arm], strict=True)
            optimizers[arm].load_state_dict(previous["optimizers"][arm])
        for key in audit:
            audit[key][:step0] = previous["audit"][key]
        del previous
    old = None
    if historical:
        old = torch.load(old_path(seed, end), weights_only=True, map_location="cpu")["audit"]["digest"].numpy()
    accum = {arm: torch.zeros(len(STATS), dtype=torch.float64, device=device) for arm in arms}
    block = perf_counter()
    teacher_prev = 0.
    torch.cuda.reset_peak_memory_stats(device)
    for index in range(step0, end):
        batch = data.batch(index)
        grid = batch["fs"], batch["n"]
        check_teacher_mask(batch, phase)
        fingerprint = input_digest(batch)
        check(old is None or fingerprint == old[index].tobytes(), "Restored mixed input differs from history")
        labels = teacher.for_step(index, batch, fingerprint) if teacher else None
        raw, sd, targets, region, weights = tensor_batch(batch, labels, device)
        rates = learning_rates(scheduled, index)
        for arm in arms:
            optimizer = optimizers[arm]
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr
            accum[arm] += arm_update(models[arm], optimizer, raw, targets[arm], sd, grid[0], region,
                                     weights, protocol["microbatches"][grid_name(grid)], constants)
        audit["grid"][index] = torch.as_tensor(grid)
        audit["rates"][index] = torch.as_tensor(rates, dtype=torch.float64)
        for key, source in (("indices", "indices"), ("sigma", "sigma"), ("eligible", "teacher")):
            audit[key][index] = torch.as_tensor(batch[source])
        audit["rejected"][index] = batch["rejected"]
        audit["input_sha"][index] = torch.tensor(list(fingerprint), dtype=torch.uint8)
        audit["target_clean_sha"][index] = torch.tensor(list(tensor_digest(batch["clean"])), dtype=torch.uint8)
        if labels is not None:
            audit["target_p_sha"][index] = torch.tensor(list(tensor_digest(labels)), dtype=torch.uint8)
        step = index+1
        if step % 100 == 0 and teacher:
            teacher.flush()
        if step % CHECKPOINT_EVERY and step != 100:
            continue
        torch.cuda.synchronize(device)
        interval = 100 if step == 100 else CHECKPOINT_EVERY
        seconds = perf_counter()-block
        if step == 100:
            print(f"{phase} seed {seed} {','.join(arms)}: 100 batches in {seconds:.2f}s, "
                  f"P targets {teacher.seconds if teacher else 0.:.2f}s", flush=True)
            status("training_probe", phase=phase, seed=seed, arms=list(arms), steps=step, seconds=seconds,
                   teacher_seconds=teacher.seconds if teacher else 0.,
                   peak_memory=int(torch.cuda.max_memory_allocated(device)))
            write_json(final.parent / "throughput.json",
                       dict(steps=step, updates=step*len(arms), seconds=seconds,
                            teacher_seconds=teacher.seconds if teacher else 0.,
                            peak_memory=int(torch.cuda.max_memory_allocated(device))))
            continue
        check(all({int(x["step"]) for x in optimizer.state.values()} == {step}
                  for optimizer in optimizers.values()), "Paired Adam steps diverged")
        measures = {arm: dict(zip(STATS, (values/interval).tolist(), strict=True))
                    for arm, values in accum.items()}
        check(all(np.isfinite(list(r.values())).all() for r in measures.values()), "Nonfinite training statistics")
        elapsed += seconds
        teacher_total = teacher.seconds if teacher else 0.
        history.append(dict(step=step, seconds=elapsed, block_seconds=seconds, stats=measures, rates=rates,
                            eligible=int(audit["eligible"][step-interval:step].sum()),
                            rejected=int(audit["rejected"][step-interval:step].sum()),
                            teacher_seconds=teacher_total-teacher_prev,
                            peak_memory=int(torch.cuda.max_memory_allocated(device))))
        state = dict(config=config, step=step, history=history,
                     audit={k: v[:step].clone() for k, v in audit.items()},
                     models={arm: model.state_dict() for arm, model in models.items()},
                     optimizers={arm: optimizer.state_dict() for arm, optimizer in optimizers.items()})
        if step in MILESTONES[phase]:
            save_milestone(checkpoint(phase, seed, step), state)
        else:
            save_state(final.with_name("last.pt"), state)
        status("training", phase=phase, seed=seed, arms=list(arms), steps=step, target=end,
               seconds=elapsed, stats=measures)
        print(f"{phase} seed {seed}: {step}/{end}, {elapsed:.1f}s, " +
              ", ".join(f"{a} loss {m['objective']:.6g}" for a, m in measures.items()), flush=True)
        for values in accum.values():
            values.zero_()
        block = perf_counter()
        teacher_prev = teacher_total
    if teacher:
        teacher.flush()
    return history[-1]


def ready_models(legacy, phase, step):
    models = {}
    for seed in SEEDS:
        path = checkpoint(phase, seed, step)
        receipt = read_json(path.with_suffix(".json"))
        verify_sources(receipt["files"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        check(state["step"] == step and state["config"]["seed"] == seed and state["config"]["phase"] == phase
              and state["config"]["protocol_sha256"] == sha_file(PROTOCOL), "Unexpected trained model")
        for arm, weights in state["models"].items():
            model = NativePotential(legacy[seed]).eval().requires_grad_(False)
            model.load_state_dict(weights, strict=True)
            name = label(phase, arm, seed, step)
            models[name] = model, dict(arm=arm, seed=seed, phase=phase, step=step, path=str(path),
                                       sha256=receipt["files"][str(path)])
    return models


def verify_teacher(protocol):
    teacher = physical_teacher()
    check(teacher.hashes == protocol["teacher"], "Teacher asset hashes changed")
    result = teacher.selfcheck()
    frozen_json(RUN / "teacher_replay.json", result)
    return result
