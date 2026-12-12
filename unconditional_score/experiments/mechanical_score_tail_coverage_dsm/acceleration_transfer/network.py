"""Inference with the original EDM weights and one scalar acceleration conversion."""

import time

from experiment import DOMAINS, N, PLAN, PROJECT, np, read, require, sha, verified, write_json, write_npz, arrays


def configure():
    from run_paired import backend
    return backend()


def origin(method):
    import torch
    from run_paired import finite_state, lineage_digest, state_digest

    p = PROJECT / PLAN["checkpoint"][method]
    verified(p, PLAN["checkpoint_sha256"][method])
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if method == "B0":
        require((ck["arm"], ck["scope"], ck["step"], ck["seen"], ck["sigma_data"]) ==
                ("B", "formal", 1000, 8000, 1.), "B0 source scope or step changed")
    else:
        require((ck["arm"], ck["seed"], ck["global_step"], ck["seen_global"]) ==
                ("T0", 7311, 21000, 168000), "T0 source scope or step changed")
    expected = PLAN["ema_sha256"][method]
    stored = state_digest(ck["ema"]) if method == "T0" else expected
    require(finite_state(ck["ema"]) and lineage_digest(ck["ema"]) == expected and stored == ck["ema_sha256"],
            f"{method} EMA identity changed")
    return ck["ema"]


def build(state, trainable=False):
    from run_paired import make_net
    return make_net(state, {"sigma_data": 1.}, trainable=trainable)


def valid_noise(sigma):
    low, high = map(np.float32, PLAN["sigma_limits"])
    return (sigma >= low) & (sigma <= high)


def infer_net(net, normalized_input, sigma):
    """Return original q and an explicitly unitless D. Inputs must be in support."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    u = np.asarray(normalized_input, dtype=np.float32)
    s = np.asarray(sigma, dtype=np.float32)
    require(u.shape == (len(s), N) and s.ndim == 1 and np.isfinite(u).all() and valid_noise(s).all(),
            "Expected normalized [B, 2048] and supported noise standard deviations")
    q, d = np.empty_like(u), np.empty_like(u)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for i in range(0, len(s), 16):
            part = slice(i, i+16)
            tx = torch.from_numpy(np.ascontiguousarray(u[part])).cuda()[:, None]
            sx = torch.from_numpy(s[part]).cuda()
            score = net(tx, sx)
            q[part] = score[:, 0].cpu().numpy()
            d[part] = (tx+sx[:, None, None]*score)[:, 0].cpu().numpy()
    require(np.isfinite(q).all() and np.isfinite(d).all(), "Nonfinite frozen inference")
    return q, d


def predict_acceleration(net, observation, noise_sd, scale):
    """Public research interface. One row per sensor record. Out-of-support uses identity."""
    require(np.isfinite(scale) and scale > 0, "A sealed acceleration scale is required")
    raw = np.asarray(observation, dtype=np.float64)
    sigma = (np.asarray(noise_sd, dtype=float)/scale).astype(np.float32)
    require(raw.ndim == 2 and raw.shape == (len(sigma), N) and np.isfinite(raw).all()
            and np.isfinite(sigma).all() and np.all(sigma > 0), "Expected N=2048 and positive physical noise scales")
    ok = valid_noise(sigma)
    result = raw.copy()
    q = np.full(raw.shape, np.nan, dtype=np.float32)
    q[ok], denoised = infer_net(net, (raw[ok]/scale).astype(np.float32), sigma[ok])
    result[ok] = denoised.astype(float)*scale
    return dict(prediction=result, q=q, sigma=sigma, used_network=ok)


def verify_conversion(net, inputs, domain_index, scale):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    j = np.flatnonzero(inputs["valid"][:, domain_index])[:4]
    require(len(j) > 0, "No supported inference arithmetic examples")
    u, sigma = inputs["noisy"][j, domain_index], inputs["sigma"][j, domain_index]
    q, d = infer_net(net, u, sigma)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        x = torch.from_numpy(u).cuda()[:, None]
        s = torch.from_numpy(sigma).cuda()
        denoised, score = net.net.from_raw(x, s, net.net.raw(x, s))
        direct = denoised[:, 0].cpu().numpy()
        bridge_q = (s[:, None, None]*score)[:, 0].cpu().numpy()
    d_rel = float(np.linalg.norm(d-direct)/np.linalg.norm(d))
    q_rel = float(np.linalg.norm(q-bridge_q)/np.linalg.norm(q))
    require(d_rel < 2e-6 and q_rel < 2e-6 and np.array_equal(d, u+sigma[:, None]*q),
            "Frozen EDM coordinates differ")
    physical = predict_acceleration(net, u.astype(float)*scale, sigma.astype(float)*scale, scale)
    require(np.array_equal(physical["used_network"], np.ones(len(j), bool)) and
            np.array_equal(physical["prediction"], d.astype(float)*scale), "Physical-unit round-trip differs")
    return dict(q_relative_difference=q_rel, D_relative_difference=d_rel, exact_float32_D_identity=True,
                exact_physical_unit_round_trip=True)


def predict_folder(folder, data, method, scales, state=None, *, identity=None):
    from run_paired import lineage_digest
    state = origin(method) if state is None else state
    weight_hash = lineage_digest(state)
    if identity is not None:
        require(weight_hash == identity, "Evaluation EMA changed")
    path = folder / f"{method}.npz"
    record = folder / f"{method}.json"
    if record.exists():
        info = read(record)
        verified(path, info["prediction_sha256"])
        require(info["ema_sha256"] == weight_hash and info["input_sha256"] == sha(folder/"inputs.npz"),
                "Predictions were generated on different input or weights")
        return arrays(path)["denoised"], info
    t = time.monotonic()
    net = build(state)
    q = np.full_like(data["noisy"], np.nan)
    d = data["noisy"].copy()
    for k in range(len(DOMAINS)):
        valid = data["valid"][:, k]
        q[valid, k], d[valid, k] = infer_net(net, data["noisy"][valid, k], data["sigma"][valid, k])
    require(lineage_digest(net.state_dict()) == weight_hash, "Weights or buffers mutated during inference")
    write_npz(path, q=q, denoised=d, query_id=data["query_id"], valid=data["valid"])
    info = dict(ema_sha256=weight_hash, input_sha256=sha(folder/"inputs.npz"),
                prediction_sha256=sha(path), charged_forward_rows=int(data["valid"].sum()),
                counted_parity_rows_in_this_block=0, supported_by_domain=data["valid"].sum(0).tolist(),
                seconds=time.monotonic()-t, d_identity="D = u + sigma*q in FP32, physical gain on readback",
                scales={domain: scales[domain] for domain in DOMAINS})
    write_json(record, info)
    print(folder.name, method, info["charged_forward_rows"], round(info["seconds"], 2), "s", flush=True)
    return d, info
