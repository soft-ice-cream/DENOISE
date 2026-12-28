"""M0 only. Ten common synthetic batches, with one optimizer per loss arm."""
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
OUT = HERE/"results"
sys.path.insert(0, str(HERE.parent/"sc_sigma_decouple_probe"))
import runtime


def main():
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("M0 timing requires CUDA and assertions")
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
    OUT.mkdir(exist_ok=True)
    leakage = audit_generator(synth_data, single, qe_core)
    runtime.save(OUT/"zero_leak.json", leakage)
    print("scalar equality", leakage["scalar_max_error"], flush=True)
    batch_size = 16
    seed = 0
    torch.manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    test = synth_data.batch(8, torch.Generator(device="cuda").manual_seed(999))
    proto = NativeColoredUnrollNet().cuda()
    count = sum(p.numel() for p in proto.parameters())
    assert 150000 <= count <= 400000
    summary = dict(environment=env, seed=seed, batch=batch_size, scope="M0", arms={},
                   initial=invariants(proto, *test[:2]), synthesis_ms=[])
    arms = {}
    for name, weight in [("B2-Base", 0.), ("B2-Full", .05)]:
        net = copy.deepcopy(proto).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        ema = copy.deepcopy(proto).eval().requires_grad_(False)
        arms[name] = net, opt, ema, weight
        summary["arms"][name] = dict(parameters=count, w_stft=.5, w_ripple=weight, steps=[])
        print(name, count, "parameters", flush=True)
    for step in range(1, 11):
        torch.cuda.synchronize()
        start = time.perf_counter()
        y, psd, target, truth = synth_data.batch(batch_size, rng)
        torch.cuda.synchronize()
        summary["synthesis_ms"].append((time.perf_counter()-start)*1000)
        assert torch.isfinite(psd).all() and psd.min() > 0 and not torch.equal(psd, truth)
        for name, (net, opt, ema, weight) in arms.items():
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            parts = components(net(y, psd), target, psd, truth)
            loss = parts["L_wave"] + .5*parts["L_stft"] + weight*parts["L_ripple"]
            assert torch.isfinite(torch.stack([loss, *parts.values()])).all()
            loss.backward()
            assert all(p.grad is not None for p in net.parameters())
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            assert norm > 0
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .001)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter()-start)*1000
            row = dict(step=step, loss=loss.item(), grad_norm=norm.item(), ms=elapsed,
                       peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                       **{k: v.item() for k, v in parts.items()})
            summary["arms"][name]["steps"].append(row)
            print(name, json.dumps(row, allow_nan=False), flush=True)
    for name, (net, opt, ema, _) in arms.items():
        entry = summary["arms"][name]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        assert all(int(v["step"].item()) == 10 for v in opt.state.values())
        entry["update_norm"] = sum((a-b).square().sum() for a,b in
                                   zip(net.parameters(), proto.parameters(), strict=True)).sqrt().item()
        assert entry["update_norm"] > 0
        entry["updated"] = invariants(net, *test[:2])
        entry["ema"] = invariants(ema, *test[:2])
        path = OUT/(name+"-smoke-ema-s0-step10.pt")
        torch.save({k: v.cpu() for k, v in ema.state_dict().items()}, path)
        entry.update(file=path.name, sha256=digest(path))
    runtime.save(OUT/"train_summary.json", summary)


if __name__ == "__main__":
    main()
