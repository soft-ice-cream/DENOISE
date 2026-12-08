"""Check deployed endpoint gradients, units, and domain boundaries."""

from copy import deepcopy

from v14b_common import (
    ANCHOR, GEOMETRY_GRIDS, RUN, SEEDS, check, configure, hot_models, np, read_json, sha_file,
    verify_sources, write_csv, write_json,
)
from v14_grid_common import GEOMETRY_SEED
from v14_model import NativePotential
from v14_preflight import CONSERVATIVE_ATOL, probe_inputs
import torch


def probe(model, filename):
    endpoint = deepcopy(model).cpu().double().eval().requires_grad_(False)
    details = []
    for fs, n in GEOMETRY_GRIDS:
        rng = np.random.default_rng(np.random.SeedSequence([GEOMETRY_SEED, fs, n]))
        for fixture, wave, sigma in probe_inputs(fs, n):
            y = torch.from_numpy(wave[None, :]).requires_grad_()
            sd = torch.tensor([sigma], dtype=y.dtype)
            p, q = (torch.from_numpy(v[None, :]/np.linalg.norm(v)) for v in rng.standard_normal((2, n)))
            deployed = endpoint(y, sd, fs, create_graph=True)
            expected, = torch.autograd.grad(endpoint.potential(y, sd, fs).sum(), y)
            difference = float((deployed.detach()-expected).abs().max())
            hvp, = torch.autograd.grad((deployed*p).sum(), y, retain_graph=True)
            hvq, = torch.autograd.grad((deployed*q).sum(), y)
            asymmetry = abs(float((q*hvp-p*hvq).sum()))
            h = 1e-5*max(1., float(y.detach().norm()))
            with torch.no_grad():
                plus = endpoint.potential(y+h*p, sd, fs)
                minus = endpoint.potential(y-h*p, sd, fs)
                directional = abs(float((plus-minus)/(2*h)-(p*deployed).sum()))
                scale = 9.80665
                converted = endpoint(y*scale, sd*scale, fs, scale)/scale
                unit_error = float((converted-deployed).abs().max())
            check(max(difference, asymmetry, unit_error) < CONSERVATIVE_ATOL and directional < 2e-6,
                  f"Geometry failed at {filename} / {fs}/{n} / {fixture}")
            details.append(dict(fs=fs, n=n, fixture=fixture, sigma=sigma, gradient_error=difference,
                                asymmetry=asymmetry, directional_error=directional, unit_error=unit_error))
    for fs, n in (ANCHOR, (512, 1027)):
        waves = [y for _, y, _ in probe_inputs(fs, n)]
        y = torch.from_numpy(np.stack([*waves, waves[0]])).requires_grad_()
        sd = torch.tensor([.003, 1., .00299, 1.0001], dtype=y.dtype)
        deployed = endpoint(y, sd, fs)
        expected, = torch.autograd.grad(endpoint.potential(y, sd, fs).sum(), y)
        perm = torch.tensor([3, 1, 0, 2])
        reordered = endpoint(y[perm], sd[perm], fs)
        error = float((deployed-expected).abs().max().detach())
        reorder_gap = float((reordered-deployed[perm]).abs().max().detach())
        identity = torch.equal(deployed[2:], y[2:])
        check(max(error, reorder_gap) < CONSERVATIVE_ATOL and identity,
              f"Identity fallback or batch reordering failed at {filename} / {fs}/{n}")
        details.append(dict(fs=fs, n=n, fixture="support_and_order", gradient_error=error,
                            reorder_error=reorder_gap, identity_outside_sigma=identity))
    return details


def verify_endpoint(path, legacy=None, residual_factory=None):
    reduced = path.relative_to(RUN / "training")
    dest = RUN / "geometry" / reduced
    verified = dest.with_suffix(".json")
    source = read_json(path.with_suffix(".json"))
    verify_sources(source["files"])
    identity = source["files"][str(path)]
    if verified.is_file():
        result = read_json(verified)
        check(result["checkpoint_sha256"] == identity and
              result["details_sha256"] == sha_file(dest.with_suffix(".csv")), "Stored endpoint verification drift")
        return result
    state = torch.load(path, weights_only=True, map_location="cpu")
    seed = state["config"]["seed"]
    results, detail = {}, []
    for arm, weights in state["models"].items():
        model = (residual_factory(legacy[seed], seed) if arm == "residual" else NativePotential(legacy[seed]))
        model.load_state_dict(weights, strict=True)
        rows = probe(model, f"{reduced}:{arm}")
        detail.extend(dict(arm=arm, **row) for row in rows)
        results[arm] = dict(probes=len(rows), max_gradient_error=max(row["gradient_error"] for row in rows),
                            max_asymmetry=max(row.get("asymmetry", 0.) for row in rows),
                            max_directional_error=max(row.get("directional_error", 0.) for row in rows),
                            max_unit_error=max(row.get("unit_error", 0.) for row in rows))
        print(f"{reduced} {arm}: geometry {results[arm]['max_gradient_error']:.2e}", flush=True)
    sheet = dest.with_suffix(".csv")
    write_csv(sheet, detail)
    result = dict(checkpoint=reduced.as_posix(), checkpoint_sha256=identity, details_sha256=sha_file(sheet),
                  seed=seed, step=state["step"], arms=results)
    write_json(verified, result)
    return result


def verify_all():
    legacy, _ = hot_models(configure("cpu"))
    files = sorted(path for path in (RUN / "training").glob("*/*/step_*.pt") if path.with_suffix(".json").exists())
    output = []
    for path in files:
        factory = None
        if path.parent.parent.name in ("residual", "residual_equal"):
            from v14b_residual import GatedResidual
            factory = GatedResidual
        output.append(verify_endpoint(path, legacy, factory))
    check(output, "No completed v14b training endpoints")
    return output


if __name__ == "__main__":
    verify_all()
