"""Check the synthetic generator's dependency surface and the frozen L4 estimator."""
import ast
import hashlib
import inspect
from pathlib import Path
import re
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_generator(synth, single, core):
    path = HERE/"synth_data.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert imports == ["import math", "import torch", "from single import scalar"]
    assert not re.search(r"\b(?:Q|T|F|QN|Mx|X|R)\b|panel|templates|artifact|read_csv|loadtxt|\.np[z y]", source)
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert not any(c.split(".")[-1] in {"open", "exec", "eval", "load", "from_file", "getattr",
                                       "__import__", "read", "read_bytes"} for c in calls)
    assert not any(isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in ast.walk(tree))
    assert calls.count("scalar") == 1
    assert synth.scalar is single.scalar and single.estimate is core.estimate
    assert Path(inspect.getfile(single.scalar)).resolve() == HERE.parent/"sc_joint_ema/single.py"
    assert Path(core.__file__).resolve() == HERE.parent/"mc_quiet/qe_core.py"
    # Compare independent one-row estimates with the single batched API call.
    quiet = np.random.default_rng(17).normal(size=(4, 8, 2048))
    expected = np.stack([core.estimate(quiet[:, i:i+1], (4,))["L4"][:, 0, 0].real for i in range(8)])
    actual = synth.scalar(quiet)
    assert np.array_equal(expected, actual)
    return dict(imports=imports, scalar_max_error=float(abs(actual-expected).max()),
                source_sha256=digest(path), single_sha256=digest(Path(single.__file__)),
                core_sha256=digest(Path(core.__file__)), calls=sorted(set(calls)))


def invariants(net, y, psd, endpoint='outZ'):
    def model(u, k):
        return net(u, k, endpoint=endpoint)
    net.eval()
    def relative(a, b):
        return float(((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)).max().detach())
    with torch.no_grad():
        base = model(y, psd)
        empty = model(y, torch.zeros_like(psd))
        mixed = psd.clone()
        mixed[::2] = 0
        result = model(y, mixed)
        assert torch.equal(empty, y) and torch.equal(result[::2], y[::2])
        active_error = relative(result[1::2], base[1::2])
        assert active_error < 1e-4
        odd = relative(model(-y, psd), -base)
        changes = {}
        for factor in (.001, -3.7, 1000.):
            changes[str(factor)] = relative(model(y*factor, psd*factor**2), factor*base)
        changed, changed_psd = y.clone(), psd.clone()
        changed[1:] *= -12
        changed_psd[1:] *= 7
        coupling = float((model(changed, changed_psd)[0]-base[0]).abs().max())
        single = relative(model(y[:1], psd[:1]), base[:1])
        try:
            model(y[:, None], psd)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a channel dimension")
    u, k = y.detach().requires_grad_(), psd.detach().requires_grad_()
    grads = torch.autograd.grad(model(u, k)[0].square().sum(), (u, k))
    assert all(g[0].norm() > 0 and torch.isfinite(g).all() for g in grads)
    off = max(float(g[1:].abs().max()) for g in grads)
    result = dict(endpoint=endpoint, zero_noise_max=float((empty-y).abs().max()),
                  mixed_zero_max=float((result[::2]-y[::2]).abs().max()),
                  mixed_active_error=active_error, relative_scale=changes, relative_odd=odd, neighbor_change=coupling,
                  off_row_gradient=off, single_vs_batch=single)
    print("invariants", result, flush=True)
    assert off == coupling == 0 and max(odd, single, *changes.values()) < 1e-4
    return result
