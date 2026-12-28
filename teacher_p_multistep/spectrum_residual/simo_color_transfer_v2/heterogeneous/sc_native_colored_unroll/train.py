"""Seed-matched two-arm T probe. No real records used in training."""
import argparse
import csv
import hashlib
import math
import copy
import json
from pathlib import Path
import sys
import time

import torch
from model import NativeColoredUnrollNet
from losses import components
from audit import audit_generator, digest, invariants

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/probe3k"
sys.path.insert(0, str(HERE.parent/"sc_sigma_decouple_probe"))
import runtime


def initialize():
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Probe training requires CUDA and assertions")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    env = dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
               device=torch.cuda.get_device_name(), platform=sys.platform, precision="fp32")
    print(env, flush=True)
    runtime.backend()
    import single, qe_core, synth_data
    OUT.mkdir(exist_ok=True, parents=True)
    return env, synth_data, audit_generator(synth_data, single, qe_core)


def learning_rate(step, steps):
    if step <= 500:
        return 3e-4 * step/500
    return 1e-5 + .5*(3e-4-1e-5)*(1+math.cos(math.pi*(step-500)/(steps-500)))


def check(net, test):
    return {key: invariants(net, *test[:2], endpoint=key) for key in ("outZ", "outX")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", choices=["B2-Base", "B2-Full"], required=True)
    parser.add_argument("--steps", type=int, default=3000, choices=[3000])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assert len(set(args.arm)) == len(args.arm)
    env, synth, audit = initialize()
    torch.manual_seed(args.seed)
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    test = synth.batch(8, torch.Generator(device="cuda").manual_seed(999))
    proto = NativeColoredUnrollNet().cuda()
    report = dict(environment=env, seed=args.seed, batch=args.batch_size, steps=args.steps,
                  initial=check(proto, test), generator=audit,
                  code={f: digest(HERE/f) for f in ["model.py", "losses.py", "synth_data.py",
                                                       "audit.py", "train.py"]})
    runtime.save(OUT/"preflight.json", report)
    arms = {}
    for name in args.arm:
        net = copy.deepcopy(proto).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        ema = copy.deepcopy(proto).eval().requires_grad_(False)
        weight = .05 if name == "B2-Full" else 0.
        arms[name] = net, opt, ema, weight
    fingerprint = hashlib.sha256()
    start = time.perf_counter()
    path = OUT/("-".join(args.arm)+"-losses.csv")
    with path.open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["step","arm","lr","loss","L_wave","L_stft","L_ripple","grad_norm"])
        for step in range(1, args.steps+1):
            y, psd, target, truth = synth.batch(args.batch_size, rng)
            lr = learning_rate(step, args.steps)
            if step == 1 or step % 100 == 0:
                for t in (y, psd, target, truth):
                    fingerprint.update(t.cpu().numpy().tobytes())
            for name, (net, opt, ema, weight) in arms.items():
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                parts = components(net(y, psd), target, psd, truth)
                loss = parts["L_wave"] + .5*parts["L_stft"] + weight*parts["L_ripple"]
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .001)
                metrics = torch.stack([loss, *parts.values(), norm]).detach().tolist()
                assert all(map(math.isfinite, metrics)) and metrics[-1] > 0
                writer.writerow([step, name, lr, *metrics])
                if step == 1 or step % 100 == 0:
                    print(name, step, "lr", lr, "metrics", metrics, "seconds",
                          round(time.perf_counter()-start, 2), flush=True)
                    log.flush()
    elapsed = time.perf_counter()-start
    for name, (net, opt, ema, weight) in arms.items():
        assert all(int(v["step"].item()) == args.steps for v in opt.state.values())
        assert all(torch.isfinite(p).all() for p in ema.parameters())
        dest = OUT/f"{name}-ema-s{args.seed}-step{args.steps}.pt"
        torch.save({k: v.cpu() for k, v in ema.state_dict().items()}, dest)
        meta = dict(arm=name, steps=args.steps, seed=args.seed, batch=args.batch_size,
                    w_ripple=weight, w_stft=.5, warmup=500, ema_decay=.999, grad_clip=1.,
                    stream_sample_sha256=fingerprint.hexdigest(), file=dest.name, sha256=digest(dest),
                    log=path.name, log_sha256=digest(path), elapsed_shared_seconds=elapsed,
                    peak_MiB=torch.cuda.max_memory_allocated()/2**20, final=check(ema, test))
        runtime.save(OUT/(name+".json"), meta)
        print(dest.name, meta["sha256"], flush=True)


if __name__ == "__main__":
    main()
