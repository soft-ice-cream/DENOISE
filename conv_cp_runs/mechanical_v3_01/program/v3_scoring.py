"""Score sealed observations with the original Route 3 reader."""

from collections import Counter
from time import perf_counter

from v3_common import CUT, FAMILIES, RUN, check, np, read_json, sha_file, source_hashes, write_csv, write_json
from v2_score import GRID, frf, load_csv, modal_job, solver, summarize, wave_rows


def peak_weight(meta, width):
    return np.stack([
        .5 + .5*np.cos(np.pi*np.clip(np.min(np.abs(GRID[:, None]-row["fd"][None, :]), axis=1)-(width-.5), 0, 1))
        for row in meta
    ])


def regional_readouts(pred, ref, peak):
    difference = np.abs(pred-ref)**2
    energy = np.abs(ref)**2
    amplitude2 = (np.abs(pred)-np.abs(ref))**2
    phase2 = np.maximum(difference-amplitude2, 0.)
    result = {}
    for label, weight in (("peak", peak), ("off", 1-peak)):
        mass = np.sum(weight, axis=1)
        err, ref_energy, amp_err, phase_err = [np.sum(v*weight, axis=1)
                                                for v in (difference, energy, amplitude2, phase2)]
        result.update({
            f"{label}_frf_relative": np.sqrt(np.divide(err, ref_energy, where=ref_energy > 0,
                                                       out=np.full_like(err, np.nan))),
            f"{label}_frf_rms": np.sqrt(np.divide(err, mass, where=mass > 0, out=np.full_like(err, np.nan))),
            f"{label}_clean_energy": ref_energy,
            f"{label}_amplitude_rms": np.sqrt(np.divide(amp_err, mass, where=mass > 0,
                                                     out=np.full_like(err, np.nan))),
            f"{label}_phase_rms": np.sqrt(np.divide(phase_err, mass, where=mass > 0,
                                                 out=np.full_like(err, np.nan))),
        })
    return result


def trace_job(args):
    row, method, curve, want_chains = args
    fit, _ = solver()
    archived = fit.__globals__["archived"]
    spectrum = np.zeros(archived.FREQ.shape, dtype=np.complex128)
    spectrum[archived.MASK] = curve
    roots, fits = archived.fit_curve(spectrum, "") if np.any(curve) else ([], [])
    chains = archived.stable_chains(roots, "")
    check(len(chains) == want_chains, f"Chain trace changed the frozen readout: {row['id']}/{method}")
    members = {p for c in chains for p in c["member_poles"].split(",")}
    result = []
    for fit_row in fits:
        order = fit_row["order"]
        candidates = [p for p in roots if p["order"] == order]
        accepted = [p for p in candidates if p["reason"] == "accepted"]
        reasons = Counter(p["reason"] for p in candidates)
        near_truth = 0
        all_truth = set()
        for p in accepted:
            freq = p["frequency_Hz"]*np.sqrt(1-p["damping"]**2)
            distance = np.abs(row["fd"]-freq)
            matches = np.flatnonzero(distance <= 1.).tolist()
            all_truth.update(matches)
            near_truth += bool(matches)
        result.append({
            "id": row["id"], "parent": row["parent"], "method": method, "order": order,
            "roots": len(candidates), "accepted": len(accepted), "accepted_near_truth": near_truth,
            "true_modes_with_candidate": len(all_truth), "stable_chains": len(chains),
            "in_stable_chain": sum(f"{order}:{p['pole_index']}" in members for p in accepted),
            "relative_fit_residual": fit_row["relative_complex_residual"],
            **{f"reason_{k}": reasons[k] for k in (
                "lower_or_real_root", "unstable_or_zero_root", "outside_physical_band",
                "derivative_near_zero", "numerical_pole_zero_cancellation", "nonfinite_root")},
        })
    return result


def _matched_rows(meta, data, method, output, pool, have_trace):
    impulses = np.array([row["impulse"] for row in meta])
    ref = frf(data["clean"], impulses)
    pred = frf(output, impulses)
    wave = list(wave_rows(meta, method, data, output, pred, ref))
    rows = {row["id"]: row for row in wave}
    for width in (2, 5):
        values = regional_readouts(pred, ref, peak_weight(meta, width))
        for key, series in values.items():
            for row, value in zip(wave, series, strict=True):
                row[f"{key}_{width}hz"] = float(value) if np.isfinite(value) else None
    selected = [i for i, row in enumerate(meta) if row["snr"] == 10 and row["group"] in FAMILIES]
    jobs = ((meta[i], method, pred[i], ref[i]) for i in selected)
    result = pool.map(modal_job, jobs, chunksize=8) if pool is not None else map(modal_job, jobs)
    lookup = {row["id"]: i for i, row in enumerate(meta)}
    modes, poles, failures, retries = [], [], [], []
    for sample, fields, mode_rows, pole_rows in result:
        if "modal_failure" in fields:
            failure = fields["modal_failure"]
            i = lookup[sample]
            _, fields, mode_rows, pole_rows = modal_job((meta[i], method, pred[i], ref[i]))
            retries.append({"id": sample, "first_failure": failure, "retry": fields.get("modal_failure", "ok")})
            if "modal_failure" in fields:
                failures.append(sample)
        rows[sample].update(fields)
        if "n_est" in fields:
            rows[sample]["zero_poles"] = int(fields["n_est"] == 0)
        modes.extend(dict(id=sample, **row) for row in mode_rows)
        poles.extend(dict(id=sample, **row) for row in pole_rows)
    trace = []
    if have_trace:
        args = ((meta[i], method, pred[i], wave[i]["n_est"])
                for i in selected if meta[i]["group"] == "near" and "n_est" in wave[i])
        traced = pool.map(trace_job, args, chunksize=8) if pool is not None else map(trace_job, args)
        for rows_per_record in traced:
            trace.extend(rows_per_record)
    return wave, modes, poles, trace, retries, failures, len(selected)


def score_shard(name, meta, data, method, output, provenance, pool=None, have_trace=False):
    folder = RUN / "score" / name / method
    audit_path = folder / "audit.json"
    if audit_path.is_file():
        old = read_json(audit_path)
        if old["provenance"] == provenance and old["trace_requested"] == have_trace and not old["modal_failed"]:
            for path, digest in old["outputs"].items():
                check(sha_file(path) == digest, f"Changed score file: {path}")
            return old
    begin = perf_counter()
    check(output.shape == data["raw"].shape and np.isfinite(output).all(), f"Bad prediction: {name}/{method}")
    if method[0] in "ABCD" and method[1:2] == "_":
        check(np.array_equal(output[:, :CUT], data["raw"][:, :CUT]), f"Front changed: {name}/{method}")
    records, modes, poles, trace, retries, failures, requested = _matched_rows(
        meta, data, method, output, pool, have_trace,
    )
    outputs = []
    for label, rows in (("records", records), ("modes", modes), ("poles", poles),
                        ("summary", list(summarize(records))), ("stable_trace", trace), ("retries", retries)):
        if rows:
            dest = folder / (label+".csv")
            write_csv(dest, rows)
            outputs.append(dest)
    done = sum("complete" in r for r in records)
    check(done + len(failures) == requested, f"Modal score ledger has missing IDs: {name}/{method}")
    result = {
        "provenance": provenance, "observations": len(records), "modal_requested": requested,
        "modal_completed": done, "modal_failed": failures, "trace_requested": have_trace,
        "trace_rows": len(trace), "estimator_failures": len(retries), "outputs": source_hashes(outputs),
        "seconds": perf_counter()-begin,
    }
    write_json(audit_path, result)
    print("Scored", name, method, done, "/", requested, "modal;",
          round(result["seconds"], 1), "seconds", flush=True)
    return result


def archived_score_rows(name, method):
    folder = RUN / "score" / name / method
    audit = read_json(folder / "audit.json")
    rows = load_csv(folder / "records.csv")
    check(len(rows) == audit["observations"], f"Incomplete score ledger for {name}/{method}")
    return rows
