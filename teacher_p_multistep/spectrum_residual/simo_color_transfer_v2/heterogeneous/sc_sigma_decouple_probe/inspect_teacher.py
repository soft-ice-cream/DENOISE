"""Verify the actual four frozen assets and the complete T0 input chain."""
import inspect
import os
from functools import lru_cache
import numpy as np
from runtime import (BASELINE, CHANNEL, MANIFEST, RESULTS, TEST_SIGMAS, backend,
                     frozen, odd_control, save, sha, weights, read)


def parseval_test():
    y = np.random.default_rng(299031).normal(0, np.sqrt(.37), (256, 2048))
    power = abs(np.fft.rfft(y, norm="ortho")) ** 2
    energy = (y*y).sum(1)
    estimate = 2*power.sum(1) - power[:, 0] - power[:, -1]
    error = float(np.max(abs(energy-estimate)/energy))
    ratio = float(power.mean()/.37)
    assert error < 1e-12 and abs(ratio-1) < .15
    save(RESULTS/"unit_test_parseval.json", dict(passed=True, seed=299031, n=2048,
         windows=len(y), mean_snn_over_sigma2=ratio, max_parseval_relative_error=error))


def inspect_inputs():
    RESULTS.mkdir(exist_ok=True)
    parseval_test()
    assert CHANNEL in {"self_hosted", "none", "cpu_preflight"}
    enabled = CHANNEL != "none"
    assets = weights() if enabled else {}
    manifest = dict(channel=CHANNEL, weights=assets, teacher_manifest=sha(MANIFEST),
                    method_ledger=sha(BASELINE), T0=[], commit=os.getenv("GITHUB_SHA"),
                    run=os.getenv("GITHUB_RUN_ID"))
    interface = dict(entry="TeacherP._control", odd_symmetry_verified=False,
                     forward=0, tests=[], device=None)
    try:
        if not enabled:
            return None, None, []
        assert all(v["ok"] for v in assets.values()), "missing or invalid Teacher P asset"
        net = frozen()
        interface["device"] = str(net.templates.device)
        if CHANNEL == "self_hosted":
            assert net.templates.is_cuda, "self_hosted requires CUDA"
        else:
            assert os.environ["SIGMA_STAGE"] == "preflight" and not net.templates.is_cuda
        assert "ACCELERATION_SCALE" not in inspect.getsource(net._control)
        interface["internal_accel_scale_division"] = False
        v = np.random.default_rng(299031).normal(0, .1, (2, 2048))
        for sigma in TEST_SIGMAS:
            a = odd_control(net, v, sigma, interface)
            b = odd_control(net, -v, sigma, interface)
            error = float(abs(a+b).max())
            assert error < 1e-6
            interface["tests"].append(dict(sigma=sigma, finite=True, max_odd_error=error))
        interface["odd_symmetry_verified"] = True
        bench = backend()
        # Both T partitions call cases('T'), which unpacks all six archives.
        # Likewise, each F partition otherwise downloads the same ZIP again.
        bench.ps.cases = lru_cache(maxsize=2)(bench.ps.cases)
        items = bench.preparation("T0")
        assert len(items) == 3
        for pn, uid, _, x, force, *_ in items:
            ledger = read(bench.OLD/"artifacts/T0"/str(uid)/"ledger.json")
            assert pn == "T" and bench.ps.digest(x) == ledger["raw"]
            assert bench.ps.digest(force) == ledger["force"]
            manifest["T0"].append(dict(uid=uid, raw=ledger["raw"], force=ledger["force"]))
        return net, bench, items
    finally:
        save(RESULTS/"teacher_interface.json", interface)
        save(RESULTS/"input_manifest.json", manifest)


if __name__ == "__main__":
    inspect_inputs()
