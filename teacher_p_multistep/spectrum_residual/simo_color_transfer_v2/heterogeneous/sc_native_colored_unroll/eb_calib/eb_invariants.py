"""Preflight invariants for EB-Calib, with no data-panel access or training."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT)); sys.path.insert(0, str(PARENT.parent)); sys.path.insert(0, str(HERE))

import diag25k_ckpt as ck; sys.path.insert(0, str(PARENT))
from ablation3k.model import AblationNet
from eb_core import apply, gamma_calib

EXPECTED_SHA = {
    0: "85693d9c1bc210dc5e7da8ec5fb3b87266f4204aefb68b2afd26beac9712abc8",
    1: "381dafd0566574e16836b6e1b4d84f1ddd63f94872d60dbf6f8928d078f5f066",
}


def load(seed):
    name = ck.S0 if seed == 0 else ck.S1
    identity = ck.identity(name)
    assert identity["sha256"] == EXPECTED_SHA[seed]
    net = AblationNet("B2-TimeOnly")
    net.load_state_dict(torch.load(ck.SNAPSHOTS[name], map_location="cpu", weights_only=True), strict=True)
    return net.eval().requires_grad_(False)


def mx(x):
    return float(np.max(np.abs(x)))


def rel(a, b):
    den = np.linalg.norm(b, axis=-1)
    return float(np.max(np.linalg.norm(a - b, axis=-1) / den))


def trial(net, y, s):
    # Exercise the same public batch entry used by every live shard.  Mode A
    # makes the network part row-wise inside eb_core.forward.
    return apply(net, y, s)[0]


def check(seed):
    net = load(seed)
    rng = np.random.default_rng(298021 + seed)
    y = rng.normal(size=(8, 2048))
    s = np.exp(rng.normal(size=(8, 1025)) * .6 - 2.0)
    base = trial(net, y, s)
    odd = trial(net, -y, s)
    single = trial(net, y[:1], s[:1])
    zero = trial(net, y, np.zeros_like(s))
    sm = s.copy(); sm[1::2] = 0
    mixed = trial(net, y, sm)
    altered = trial(net, y * np.array([1] + [-19] * 7)[:, None],
                   s * np.array([1] + [7] * 7)[:, None])
    isolated = trial(net, np.vstack([y[:1], np.zeros_like(y[1:])]), s)
    checks = {
        "neighbor_change": mx(altered[0] - base[0]),
        "isolated_same_width": mx(isolated[0] - base[0]),
        "unpadded_single_vs_batch": rel(single, base[:1]),
        "odd_max": mx(odd + base),
        "zero_noise_max": mx(zero - y),
        "mixed_zero_max": mx(mixed[1::2] - y[1::2]),
    }
    scales = {}
    for factor in (-3.7, 0.001, 1000.0):
        scaled = trial(net, y * factor, s * factor * factor)
        scales[str(factor)] = rel(scaled, base * factor)
    checks["relative_scale"] = scales
    # Use broad, smooth half-sine and pulse Probe traces with a positive PSD.
    t = np.linspace(0.0, np.pi, 2048, dtype=np.float64)
    half = np.sin(t)[None, :]
    pulse = np.zeros((1, 2048), dtype=np.float64)
    pulse[0, 900:1100] = np.sin(np.linspace(0.0, np.pi, 200))
    probe_y = np.concatenate([half, pulse], axis=0)
    probe_s = np.full((2, 1025), 1.0, dtype=np.float64)
    probe_gamma = gamma_calib(probe_y, probe_s)
    probe_out = trial(net, probe_y, probe_s)
    checks["probe_gamma"] = probe_gamma.tolist()
    checks["probe_output_max_error"] = mx(probe_out - probe_y)
    checks["probe_smoke_test"] = {
        "gamma": probe_gamma.tolist(),
        "output_max_error": checks["probe_output_max_error"],
        "pass": bool(np.all(probe_gamma == 0.0) and
                      checks["probe_output_max_error"] == 0.0),
    }
    assert max(checks[k] for k in ("neighbor_change", "isolated_same_width", "odd_max",
        "zero_noise_max", "mixed_zero_max")) == 0.0
    assert checks["unpadded_single_vs_batch"] < 1e-6
    assert max(scales.values()) < 1e-5
    assert np.all(probe_gamma == 0.0) and checks["probe_output_max_error"] == 0.0
    return checks


def main(dest):
    identities = {str(s): ck.identity(ck.S0 if s == 0 else ck.S1)
                  for s in (0, 1)}
    for s, identity in identities.items():
        assert identity["sha256"] == EXPECTED_SHA[int(s)]
    out = {"training": 0, "endpoint": "outZ", "strict_single_channel": True,
           "inference_mode": "A",
           "third_specimen_sealed": True,
           "weights": identities,
           "seeds": {str(s): check(s) for s in (0, 1)}}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(json.dumps(out, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main(HERE / "results" / "invariants.json")



