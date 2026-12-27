from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
N = 2048
CH = N // 2 + 1
VARIANTS = ["DC_Y_outZ", "DC_Y_outX", "DC_W_outZ", "DC_W_outX"]


def dc_update(y, snn, x, sigma, eps=1e-12):
    y = np.asarray(y, dtype=float)
    snn = np.asarray(snn, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.shape != (N,) or x.shape != (N,) or snn.shape != (CH,):
        raise ValueError("strict single-channel shapes require y/x=(2048,), S_nn=(1025,)")
    if not np.isfinite(y).all() or not np.isfinite(x).all() or not np.isfinite(snn).all() or (snn < 0).any():
        raise ValueError("non-finite or negative single-channel input")
    Y = np.fft.rfft(y, norm="ortho")
    X = np.fft.rfft(x, norm="ortho")
    Z = (sigma * sigma * Y + snn * X) / (sigma * sigma + snn + eps)
    return np.fft.irfft(Z, n=N, norm="ortho")


def decouple(y, snn, denoise, sigma_schedule, init):
    if len(sigma_schedule) != 4:
        raise ValueError("registered schedule must contain exactly four steps")
    z = np.asarray(y, dtype=float).copy() if init == "Y" else np.asarray(init, dtype=float).copy()
    last_x = None
    for sigma in sigma_schedule:
        last_x = np.asarray(denoise(z, float(sigma)), dtype=float)
        if last_x.shape != (N,):
            raise ValueError("Teacher P must return one 2048-sample channel")
        z = dc_update(y, snn, last_x, float(sigma))
    return z, last_x


def main():
    interface = json.loads((RESULTS / "teacher_interface.json").read_text(encoding="utf-8"))
    if not json.loads((RESULTS / "unit_test_parseval.json").read_text(encoding="utf-8"))["passed"]:
        raise SystemExit("Parseval must pass before probe execution")
    rng = np.random.default_rng(299032)
    y = rng.normal(size=N)
    x = rng.normal(size=N)
    snn = np.full(CH, 0.25)
    smoke = dc_update(y, snn, x, 0.5)
    operator_smoke = dict(
        passed=bool(np.isfinite(smoke).all() and smoke.shape == (N,)),
        max_abs=float(np.max(np.abs(smoke))),
        input_channels=1,
        output_channels=1,
        fft="rfft_norm_ortho",
    )
    (RESULTS / "operator_smoke.json").write_text(json.dumps(operator_smoke, indent=2) + "\n", encoding="utf-8")
    if not operator_smoke["passed"]:
        raise SystemExit("operator smoke failed")
    runnable = bool(interface.get("probe_runnable"))
    status = "ready" if runnable else ("blocked_missing_waveforms" if not interface.get("data_inventory", {}).get("available", False)
                                       else "blocked_interface")
    rows = []
    for variant in VARIANTS:
        rows.append(dict(variant=variant, status=status,
                         reason=None if runnable else interface.get("blocked_reason")))
    result = dict(status=status, variants=rows,
                  primary_spectra=["W", "Mx", "X"], appendix_spectra=["R"], gates=[3, 4],
                  training=0, strict_single_channel=True,
                  note="No variant scores are emitted when the sealed archive lacks the required single-channel waveforms and quiet S_nn arrays.")
    (RESULTS / "probe_status.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("::notice::operator_smoke=passed", flush=True)
    print("::notice::variants=" + result["status"], flush=True)


if __name__ == "__main__":
    main()
