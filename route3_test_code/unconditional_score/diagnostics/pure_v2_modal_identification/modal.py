"""Frozen, cache-only SISO modal evaluator for the pure-v V2 follow-up."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOLLOW = ROOT / "diagnostics/pure_v2_4s_followup"
PILOT = ROOT / "diagnostics/pure_v2_4s_pilot"
ORDERS = list(range(2, 25, 2))
FS = 512.0
N = 2048
FREQ = np.fft.rfftfreq(N, 1 / FS)
MASK = (FREQ >= 10) & (FREQ <= 220)
EPS = np.finfo(np.float64).eps
MAX_FITS = 5200


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(name: str, value: dict) -> None:
    path = HERE / name
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def csv_write(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = HERE / name
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def protocol() -> dict:
    return {
        "name": "fixed_SISO_discrete_rational_LS_stability",
        "version": 1,
        "orders": ORDERS,
        "frequency_grid": "original_N2048_fs512_0.25Hz_no_zero_padding",
        "fit_band_Hz": [10, 220],
        "real_coefficient_complex_LS": True,
        "frequency_rows_equally_weighted": True,
        "solver": "scipy.linalg.lstsq_gelsd_FP64_no_normal_equations",
        "rank_rcond": "max(stacked_matrix_shape)*float64_eps",
        "pole_root_convention": "roots([1,a1,...,ap])",
        "pole_conversion": "s=fs*principal_log(z), fn=abs(s)/(2*pi), zeta=-real(s)/abs(s)",
        "physical": "0<abs(z)<1, 10<=fn<=220, 0<zeta<1, upper_half_plane_only",
        "cancellation": "abs(R/z)<1e-8*max(abs(H))",
        "adjacent_thresholds": {"frequency_relative": 0.005, "damping_relative": 0.10, "complex_residue_relative": 0.15},
        "minimum_contiguous_orders": 3,
        "truth_match_Hz": 1.0,
        "noiseless_control_thresholds": {"frequency_absolute_Hz": 0.01, "damping_absolute": 0.0001},
        "model_or_truth_not_in_fit": True,
        "fit_cap": MAX_FITS,
        "network_forward_cap": 0,
    }


def fit_curve(h: np.ndarray, curve: str) -> tuple[list[dict], list[dict]]:
    h = np.asarray(h, np.complex128)
    assert h.shape == (N // 2 + 1,) and np.isfinite(h).all()
    hh = h[MASK]
    rms = float(np.sqrt(np.mean(abs(hh) ** 2)))
    if not rms > 0:
        raise ValueError("FRF RMS is zero")
    hn = hh / rms
    w = np.exp(-2j * np.pi * FREQ[MASK] / FS)
    hp = float(np.max(abs(hh)))
    pole_rows, fit_rows = [], []
    for p in ORDERS:
        wp = np.stack([w ** k for k in range(p + 1)], axis=1)
        complex_design = np.concatenate([hn[:, None] * wp[:, 1:], -wp], axis=1)
        design = np.concatenate([complex_design.real, complex_design.imag], axis=0)
        target = np.concatenate([-hn.real, -hn.imag])
        col_scale = np.linalg.norm(design, axis=0)
        if not np.all(col_scale > 0):
            raise ArithmeticError("zero design column")
        balanced = design / col_scale
        rcond = max(balanced.shape) * EPS
        xscaled, _, rank, singular = lstsq(balanced, target, cond=rcond, lapack_driver="gelsd")
        x = xscaled / col_scale
        a, b = x[:p], x[p:] * rms
        pred = np.polynomial.polynomial.polyval(w, b) / np.polynomial.polynomial.polyval(w, np.r_[1, a])
        residual = float(np.linalg.norm(hh - pred) / np.linalg.norm(hh))
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else None
        fit_rows.append({"curve": curve, "order": p, "rank": int(rank), "columns": int(design.shape[1]),
                         "smax": float(singular[0]), "smin": float(singular[-1]), "condition": condition,
                         "rcond": rcond, "relative_complex_residual": residual, "status": "ok"})
        roots = np.roots(np.r_[1.0, a])
        da = np.polyder(np.r_[1.0, a])
        for ix, z in enumerate(roots):
            reason = None
            radius = float(abs(z))
            if not (np.isfinite(z.real) and np.isfinite(z.imag)):
                reason = "nonfinite_root"
            elif z.imag <= 0:
                reason = "lower_or_real_root"
            elif not 0 < radius < 1:
                reason = "unstable_or_zero_root"
            s = FS * np.log(z) if reason is None else None
            fn = float(abs(s) / (2 * np.pi)) if s is not None else None
            damping = float(-s.real / abs(s)) if s is not None and abs(s) > 0 else None
            if reason is None and not (10 <= fn <= 220 and 0 < damping < 1):
                reason = "outside_physical_band"
            denom = np.polyval(da, z)
            residue = np.polyval(b, z) / denom if abs(denom) > 1e-14 else None
            if reason is None and residue is None:
                reason = "derivative_near_zero"
            if reason is None and abs(residue / z) < 1e-8 * hp:
                reason = "numerical_pole_zero_cancellation"
            pole_rows.append({"curve": curve, "order": p, "pole_index": ix, "z_real": float(z.real),
                              "z_imag": float(z.imag), "radius": radius, "frequency_Hz": fn,
                              "damping": damping, "alpha_per_second": float(-s.real) if s is not None else None,
                              "residue_real": float(residue.real) if residue is not None else None,
                              "residue_imag": float(residue.imag) if residue is not None else None,
                              "reason": reason or "accepted"})
    return pole_rows, fit_rows


def relative(a: complex | float, b: complex | float) -> float | None:
    d = max(abs(a), abs(b))
    return abs(a - b) / d if d > 0 else None


def pole_distance(a: dict, b: dict) -> float | None:
    ra = complex(a["residue_real"], a["residue_imag"])
    rb = complex(b["residue_real"], b["residue_imag"])
    vals = [relative(a["frequency_Hz"], b["frequency_Hz"]), relative(a["damping"], b["damping"]), relative(ra, rb)]
    limits = [0.005, 0.10, 0.15]
    if any(v is None or v > lim for v, lim in zip(vals, limits)):
        return None
    return float(sum(v / lim for v, lim in zip(vals, limits)))


def stable_chains(poles: list[dict], curve: str) -> list[dict]:
    by_order = {p: sorted([x for x in poles if x["order"] == p and x["reason"] == "accepted"],
                          key=lambda x: (x["frequency_Hz"], x["damping"], x["pole_index"])) for p in ORDERS}
    chains: list[list[dict]] = [[x] for x in by_order[ORDERS[0]]]
    for prev_order, order in zip(ORDERS[:-1], ORDERS[1:]):
        prev = [c for c in chains if c[-1]["order"] == prev_order]
        curr = by_order[order]
        if prev and curr:
            cost = np.full((len(prev), len(curr) + len(prev)), 10.0)
            for i, chain in enumerate(prev):
                cost[i, len(curr) + i] = 4.0
                for j, candidate in enumerate(curr):
                    dist = pole_distance(chain[-1], candidate)
                    if dist is not None:
                        cost[i, j] = dist + 1e-12 * (i * len(curr) + j)
            rr, cc = linear_sum_assignment(cost)
            used = set()
            for i, j in zip(rr, cc):
                if j < len(curr) and cost[i, j] < 4.0:
                    prev[i].append(curr[j]); used.add(j)
            for j, candidate in enumerate(curr):
                if j not in used:
                    chains.append([candidate])
        else:
            chains.extend([[candidate] for candidate in curr])
    chains = [c for c in chains if len(c) >= 3]
    # Fragment merging is allowed only when both representative poles pass the
    # original fixed thresholds and no order is shared.
    changed = True
    while changed:
        changed = False
        for i in range(len(chains)):
            if changed: break
            for j in range(i + 1, len(chains)):
                if set(x["order"] for x in chains[i]) & set(x["order"] for x in chains[j]):
                    continue
                ai = min(chains[i], key=lambda x: abs(x["frequency_Hz"] - np.median([v["frequency_Hz"] for v in chains[i]])))
                bj = min(chains[j], key=lambda x: abs(x["frequency_Hz"] - np.median([v["frequency_Hz"] for v in chains[j]])))
                if pole_distance(ai, bj) is not None:
                    chains[i] = sorted(chains[i] + chains[j], key=lambda x: x["order"])
                    chains.pop(j); changed = True; break
    output = []
    for ix, chain in enumerate(chains):
        output.append({"curve": curve, "chain_id": ix, "orders": ",".join(str(x["order"]) for x in chain),
                       "member_poles": ",".join(f"{x['order']}:{x['pole_index']}" for x in chain),
                       "member_count": len(chain), "frequency_Hz": float(np.median([x["frequency_Hz"] for x in chain])),
                       "damping": float(np.median([x["damping"] for x in chain])),
                       "residue_real": float(np.median([x["residue_real"] for x in chain])),
                       "residue_imag": float(np.median([x["residue_imag"] for x in chain]))})
    return sorted(output, key=lambda x: (x["frequency_Hz"], x["damping"], x["chain_id"]))


def score_truth(chains: list[dict], truth_f: list[float], truth_z: list[float]) -> list[dict]:
    n, m = len(truth_f), len(chains)
    cost = np.full((n, m + n), 1000.0)
    for i in range(n):
        cost[i, m + i] = 2.0
        for j, chain in enumerate(chains):
            delta = abs(truth_f[i] - chain["frequency_Hz"])
            if delta <= 1:
                cost[i, j] = delta + 1e-10 * (i * max(m, 1) + j)
    rr, cc = linear_sum_assignment(cost)
    result = []
    for i, j in zip(rr, cc):
        chain = chains[j] if j < m and cost[i, j] < 2 else None
        result.append({"truth_index": int(i), "truth_frequency_Hz": float(truth_f[i]),
                       "truth_damping": float(truth_z[i]), "matched_chain": chain["chain_id"] if chain else None,
                       "estimated_frequency_Hz": chain["frequency_Hz"] if chain else None,
                       "estimated_damping": chain["damping"] if chain else None,
                       "frequency_error_Hz": abs(float(truth_f[i]) - chain["frequency_Hz"]) if chain else None,
                       "damping_error": abs(float(truth_z[i]) - chain["damping"]) if chain else None,
                       "alpha_error_per_second": abs(2 * math.pi * (float(truth_f[i]) * float(truth_z[i])
                                                     - chain["frequency_Hz"] * chain["damping"])) if chain else None})
    return result


def source_inventory() -> dict:
    expected = json.loads((FOLLOW / "FOLLOWUP_DATA_MANIFEST.json").read_text(encoding="utf8"))
    paths = {
        "local_report": FOLLOW / "PURE_V2_LEARNING_AND_FRF_SUPPORT_REPORT.md",
        "new_coupling_input": FOLLOW / "NEW_COUPLING_FRF.npz",
        "pilot_FRF_waveforms": PILOT / "FRF_COMPLEX_PER_STRUCTURE_BLOCK.npz",
        "pilot_fixed_clean": PILOT / "V2_FRF_CONFIRMATION.npz",
        "fixed_3000_checkpoint_only": FOLLOW / "checkpoint_3000.pt",
        "new_coupling_FRF_scalar_metrics": FOLLOW / "FRF_COUPLING_PER_STRUCTURE_BLOCK.csv",
    }
    hashes = {name: sha(path) for name, path in paths.items()}
    assert hashes["new_coupling_input"] == expected["new_coupling_sha"]
    assert hashes["pilot_fixed_clean"] == expected["old_fixed_FRF_sha"]
    assert hashes["fixed_3000_checkpoint_only"] == json.loads((FOLLOW / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf8"))["checkpoints"][-1]["sha"]
    return {"files": {name: {"path": str(path), "sha256": hashes[name]} for name, path in paths.items()},
            "uploaded_report_sha256": "6192fd4cdbdc634f996208424794c34f3bd466dce40f5a81b64088500b6f47b6",
            "uploaded_report_matches_local": hashes["local_report"] == "6192fd4cdbdc634f996208424794c34f3bd466dce40f5a81b64088500b6f47b6",
            "cache_availability": {
                "new_coupling_raw_waveforms": True,
                "new_coupling_1000_3000_full_complex_FRF_or_D_waveforms": False,
                "fixed_raw_1000_waveforms": True,
                "fixed_3000_full_complex_FRF_or_D_waveforms": False,
                "scalar_E2_magnitude_phase_tables_cannot_reconstruct_complex_FRF": True,
            }}


def f0_preflight() -> None:
    started = time.perf_counter()
    save_json("MODAL_EVALUATOR_PROTOCOL.json", protocol())
    inventory = source_inventory()
    save_json("SOURCE_AND_CACHE_IDENTITIES.json", inventory)
    cache = np.load(PILOT / "FRF_COMPLEX_PER_STRUCTURE_BLOCK.npz", allow_pickle=False)
    cases = [("F0_H_N_clean", cache["references"][8, 2]),
             ("F0_H_sampled", cache["references"][8, 1])]
    all_poles, all_fit, all_chains, controls = [], [], [], []
    for name, h in cases:
        poles, fits = fit_curve(h, name)
        chains = stable_chains(poles, name)
        matches = score_truth(chains, [60.0], [0.02])
        match = matches[0]
        controls.append({"curve": name, "truth_matches": matches, "stable_chain_count": len(chains),
                         "frequency_control_pass": match["frequency_error_Hz"] is not None and match["frequency_error_Hz"] <= 0.01,
                         "damping_control_pass": match["damping_error"] is not None and match["damping_error"] <= 1e-4,
                         "fit_residual_by_order": [{"order": z["order"], "relative_complex_residual": z["relative_complex_residual"]} for z in fits]})
        all_poles.extend(poles); all_fit.extend(fits); all_chains.extend(chains)
    csv_write("POLES_ALL_ORDERS.csv", all_poles)
    csv_write("FIT_NUMERICS_ALL_ORDERS.csv", all_fit)
    csv_write("STABLE_POLE_CHAINS.csv", all_chains)
    csv_write("CLEAN_REFERENCE_IDENTIFICATION.csv", [{"curve": c["curve"], **c["truth_matches"][0],
                                                         "stable_chain_count": c["stable_chain_count"],
                                                         "frequency_control_pass": c["frequency_control_pass"],
                                                         "damping_control_pass": c["damping_control_pass"]} for c in controls])
    preflight = {"status": "complete", "controls": controls,
                 "fits_used": len(all_fit), "fits_cap": MAX_FITS,
                 "new_network_forwards": 0, "new_training_updates": 0,
                 "elapsed_seconds": time.perf_counter() - started}
    save_json("MODAL_EVALUATOR_PREFLIGHT.json", preflight)
    save_json("COMPUTE_ACCOUNTING.json", {"main_order_fits": len(all_fit), "extra_fits": 0,
                                           "total_fits": len(all_fit), "fit_cap": MAX_FITS,
                                           "network_forwards": 0, "training_updates": 0,
                                           "new_SDE_paths": 0, "new_structures": 0,
                                           "elapsed_seconds": preflight["elapsed_seconds"]})
    print(json.dumps({"F0_controls": [{"curve": c["curve"], "match": c["truth_matches"][0],
                                         "frequency_pass": c["frequency_control_pass"],
                                         "damping_pass": c["damping_control_pass"],
                                         "chains": c["stable_chain_count"]} for c in controls],
                      "fits": len(all_fit), "cache_gap": inventory["cache_availability"]}, ensure_ascii=False))


def fixed_systems() -> list[tuple[str, list[float], list[float], list[float]]]:
    return [
        ("F0_single", [60], [.02], [1]),
        ("F1_separated", [30, 80, 150], [.02, .015, .015], [1, .7, .4]),
        ("F2_close", [60, 61.5, 150], [.006, .008, .015], [1, -.8, .4]),
        ("F3_weak", [25, 90, 170], [.01, .015, .01], [1, .04, .4]),
        ("F4_slow", [12, 65, 140], [.0015, .004, .008], [1, .6, -.4]),
        ("F5_fast", [45, 100, 190], [.04, .04, .03], [1, .6, .4]),
    ]


def frf_waveforms(wave: np.ndarray, impacts: np.ndarray) -> np.ndarray:
    assert wave.shape == (4, N)
    force_spectrum = impacts * FS
    return np.sum(force_spectrum[:, None] * np.fft.rfft(wave.astype(np.float64), axis=-1), axis=0) / np.sum(force_spectrum ** 2)


def all_cached_curves():
    # Evaluator sees only the returned complex FRF. Truth metadata is separated
    # and used only after all chains for that curve have been frozen.
    manifest = json.loads((FOLLOW / "FOLLOWUP_DATA_MANIFEST.json").read_text(encoding="utf8"))
    new_path = FOLLOW / "NEW_COUPLING_FRF.npz"
    old_path = PILOT / "FRF_COMPLEX_PER_STRUCTURE_BLOCK.npz"
    assert sha(new_path) == manifest["new_coupling_sha"]
    assert sha(PILOT / "V2_FRF_CONFIRMATION.npz") == manifest["old_fixed_FRF_sha"]
    new = np.load(new_path, allow_pickle=False)
    old = np.load(old_path, allow_pickle=False)
    root = np.load(PILOT / "V2_FRF_CONFIRMATION.npz", allow_pickle=False)
    scale = json.loads((PILOT / "SCALE_V2_CALIBRATION.json").read_text(encoding="utf8"))["scale_v2"]
    impacts = new["J"]
    assert np.array_equal(impacts, root["J"])
    sys.path.insert(0, str(ROOT / "diagnostics/frf_length_noise_tradeoff_v1"))
    import analyze as fr  # Uses only the frozen analytic FRF reference formula.

    for i in range(8):
        m = int(new["m"][i])
        truth_f = new["f"][i, :m].tolist()
        truth_z = new["zeta"][i, :m].tolist()
        for ci, channel in enumerate(["CROSS", "DRIVE", "MIX"]):
            coeff = new["residue"][i, ci, :m]
            hn = np.fft.rfft(new["clean"][i, ci, 0].astype(np.float64)) / (FS * impacts[0])
            cont, sampled, analytic_finite, _ = fr.frfs(truth_f, truth_z, coeff, FREQ, FS, N)
            cont, sampled, analytic_finite = cont / scale, sampled / scale, analytic_finite / scale
            assert np.max(abs(hn - analytic_finite)) < 1e-5 * max(1., float(np.max(abs(hn))))
            base = {"domain": "challenge", "structure": f"R{i}", "channel": channel,
                    "truth_f": truth_f, "truth_z": truth_z, "truth_coeff": coeff.tolist(),
                    "m1_alias": bool(m == 1)}
            for reference, h in [("H_N_clean", hn), ("H_sampled", sampled)]:
                name = f"R{i}_{channel}_{reference}"
                yield name, h, {**base, "method": reference, "reference": reference, "block": None,
                                "H_cont_e2": float(np.sum(abs(hn[MASK] - cont[MASK]) ** 2) / np.sum(abs(cont[MASK]) ** 2))}
            for block in range(4):
                name = f"R{i}_{channel}_b{block}_RAW"
                yield name, frf_waveforms(new["observed"][i, ci, block], impacts), {
                    **base, "method": "RAW_H1", "reference": "H_N_clean", "block": block}

    for i, (structure, truth_f, truth_z, coeff) in enumerate(fixed_systems()):
        base = {"domain": "fixed", "structure": structure, "channel": "fixed",
                "truth_f": truth_f, "truth_z": truth_z, "truth_coeff": coeff, "m1_alias": False}
        for reference, h in [("H_N_clean", old["references"][8 + i, 2]),
                             ("H_sampled", old["references"][8 + i, 1])]:
            name = f"{structure}_{reference}"
            yield name, h, {**base, "method": reference, "reference": reference, "block": None}
        for block in range(4):
            for method, arr in [("RAW_H1", old["fixed_observed"][i, block]),
                                ("D1000_H1", old["fixed_D"][i, block])]:
                name = f"{structure}_b{block}_{method}"
                yield name, frf_waveforms(arr, impacts), {**base, "method": method,
                                                          "reference": "H_N_clean", "block": block}


def run_available() -> None:
    started = time.perf_counter()
    assert (HERE / "MODAL_EVALUATOR_PREFLIGHT.json").exists()
    assert json.loads((HERE / "MODAL_EVALUATOR_PROTOCOL.json").read_text(encoding="utf8")) == protocol()
    identities = source_inventory()
    assert identities == json.loads((HERE / "SOURCE_AND_CACHE_IDENTITIES.json").read_text(encoding="utf8"))
    existing_poles = list(csv.DictReader((HERE / "POLES_ALL_ORDERS.csv").open(encoding="utf-8-sig", newline="")))
    existing_fits = list(csv.DictReader((HERE / "FIT_NUMERICS_ALL_ORDERS.csv").open(encoding="utf-8-sig", newline="")))
    existing_chains = list(csv.DictReader((HERE / "STABLE_POLE_CHAINS.csv").open(encoding="utf-8-sig", newline="")))
    curve_dir = HERE / "curves"
    curve_dir.mkdir(exist_ok=True)
    # The F0 pair was already fitted in the preflight. Preserve those 24 fits.
    for curve in ["F0_single_H_N_clean", "F0_single_H_sampled"]:
        old_name = curve.replace("F0_single", "F0")
        file = curve_dir / f"{curve}.json"
        if not file.exists():
            result = {"curve": curve,
                      "poles": [{**r, "curve": curve} for r in existing_poles if r["curve"] == old_name],
                      "fits": [{**r, "curve": curve} for r in existing_fits if r["curve"] == old_name],
                      "chains": [{**r, "curve": curve} for r in existing_chains if r["curve"] == old_name],
                      "reused_preflight": True}
            assert len(result["fits"]) == 12
            save_json(f"curves/{curve}.json", result)
    count_new = 0
    for name, h, meta in all_cached_curves():
        file = curve_dir / f"{name}.json"
        if file.exists():
            continue
        account = json.loads((HERE / "COMPUTE_ACCOUNTING.json").read_text(encoding="utf8"))
        if account["total_fits"] + 12 > MAX_FITS:
            raise RuntimeError("fit hard cap reached")
        poles, fits = fit_curve(h, name)
        chains = stable_chains(poles, name)
        result = {"curve": name, "poles": poles, "fits": fits, "chains": chains,
                  "input_FRF_sha256": hashlib.sha256(np.asarray(h, np.complex128).tobytes()).hexdigest(),
                  "metadata": meta}
        save_json(f"curves/{name}.json", result)
        count_new += 12
        account["main_order_fits"] += 12
        account["total_fits"] += 12
        account["elapsed_seconds"] += time.perf_counter() - started
        started = time.perf_counter()
        save_json("COMPUTE_ACCOUNTING.json", account)
    # One cached curve per original method/input identity. No network call.
    results = [json.loads(p.read_text(encoding="utf8")) for p in sorted(curve_dir.glob("*.json"))]
    all_poles = [x for r in results for x in r["poles"]]
    all_fits = [x for r in results for x in r["fits"]]
    all_chains = [x for r in results for x in r["chains"]]
    assert len(all_fits) == json.loads((HERE / "COMPUTE_ACCOUNTING.json").read_text(encoding="utf8"))["total_fits"]
    csv_write("POLES_ALL_ORDERS.csv", all_poles)
    csv_write("FIT_NUMERICS_ALL_ORDERS.csv", all_fits)
    csv_write("STABLE_POLE_CHAINS.csv", all_chains)
    score_rows, match_rows = [], []
    for result in results:
        meta = result.get("metadata")
        if meta is None:
            # This branch is only a crash recovery edge; normal runs attach F0 metadata below.
            assert result["curve"].startswith("F0_single")
            meta = {"domain": "fixed", "structure": "F0_single", "channel": "fixed",
                    "truth_f": [60], "truth_z": [.02], "truth_coeff": [1],
                    "method": result["curve"].removeprefix("F0_single_"), "block": None}
        chains = result["chains"]
        for ch in chains:
            ch["chain_id"] = int(ch["chain_id"])
            ch["frequency_Hz"] = float(ch["frequency_Hz"])
            ch["damping"] = float(ch["damping"])
        matches = score_truth(chains, meta["truth_f"], meta["truth_z"])
        missing = sum(x["matched_chain"] is None for x in matches)
        extra = len(chains) - (len(matches) - missing)
        num = {"curve": result["curve"], "domain": meta["domain"], "structure": meta["structure"],
               "channel": meta["channel"], "block": meta["block"], "method": meta["method"],
               "truth_count": len(matches), "detected_count": len(chains), "matched_count": len(matches) - missing,
               "missed_count": missing, "extra_stable_count": extra,
               "fit_residual_order_2": float(result["fits"][0]["relative_complex_residual"]),
               "fit_residual_order_24": float(result["fits"][-1]["relative_complex_residual"]),
               "fit_numerical_failures": sum(x["status"] != "ok" for x in result["fits"]),
               "m1_alias": meta.get("m1_alias", False)}
        score_rows.append(num)
        for row in matches:
            ix = row["truth_index"]
            coeff = meta["truth_coeff"]
            strength = abs(coeff[ix])
            maxstrength = max(abs(v) for v in coeff)
            near = any(j != ix and abs(meta["truth_f"][j] - meta["truth_f"][ix]) <= 4 for j in range(len(coeff)))
            match_rows.append({**{k: num[k] for k in ["curve", "domain", "structure", "channel", "block", "method"]},
                               **row, "weak_under_10pct": strength < .1 * maxstrength if maxstrength > 0 else None,
                               "near_frequency_le_4Hz": near,
                               "relative_frequency_error": row["frequency_error_Hz"] / row["truth_frequency_Hz"] if row["frequency_error_Hz"] is not None else None,
                               "relative_damping_error": row["damping_error"] / row["truth_damping"] if row["damping_error"] is not None and row["truth_damping"] > 0 else None})
    csv_write("CLEAN_REFERENCE_IDENTIFICATION.csv", [x for x in score_rows if x["method"] in ("H_N_clean", "H_sampled")])
    csv_write("MODAL_IDENTIFICATION_PER_CASE.csv", score_rows)
    csv_write("MODAL_MATCH_AND_MISS_BY_TRUTH.csv", match_rows)
    print(json.dumps({"cached_curves_identified": len(results), "fits": len(all_fits),
                      "new_fits_this_call": count_new, "available_methods": sorted(set(x["method"] for x in score_rows)),
                      "missing_D3000_complex_FRF": True}, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "preflight":
        f0_preflight()
    elif sys.argv[1] == "available":
        run_available()
    else:
        raise SystemExit("usage: modal.py [preflight|available]")
