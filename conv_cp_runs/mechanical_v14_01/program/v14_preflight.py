"""Replay v13 and validate physical scoring, gradients, and memory before training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from gc import collect
from pathlib import Path
from time import perf_counter
from traceback import format_exc

from v14_grid_common import (
    ACC, ANCHOR, COMMON_BAND, CONFIRM_GRIDS, DEV_GRIDS, FULL_BAND, GEOMETRY_GRIDS, GEOMETRY_SEED,
    IMMUTABLE_NAMES, PHYSICAL_SEED, PLAN, PORTABLE, PREFLIGHT, PROGRAM, RUN, SCALE, SEEDS, TRAIN_GRIDS,
    V13, V13_FREEZE, check, configure, development_data, hot_archive, hot_models, hot_name, np, read_json,
    sha_file, source_hashes, status, support, verify_file, verify_sources, write_csv, write_json,
)
from v14_acquisition import DECAYS, acquisition, dictionary
from v14_model import NativePotential, packed_to_time, predict, spectral_bank
from v14_score import fit, modal_job, scores
from v13_common import dev_baseline_paths
from v7_model import TEMPLATES
from v5_train import exclusive
from v2_score import acquisition as original_acquisition, load_csv
import torch

COMPARISON_KEYS = ("complete", "zero_poles", "n_est", "hit", "extra", "miss")
CONSERVATIVE_ATOL = 1e-12
WAVE_RTOL = 2e-6
WAVE_ATOL = 2e-7
RESOURCE_SAMPLES = 4
KNOWN_CONTROLS = {
    "zero": ([], [], []),
    "single": ([38.7], [3.5], [1.]),
    "separated": ([38.7, 55.3], [5., 8.], [1., -.65]),
    "near": ([55.3, 57.6], [5., 6.], [1., .55]),
    "slow_weak_near": ([55.3, 57.6], [1.5, 2.], [1., .25]),
}


def original_records(name):
    if name in ("raw", "clean"):
        directory = dev_baseline_paths()[name][0]
    else:
        directory = V13 / "score/dev" / name
    audit, path = directory / "audit.json", directory / "records.csv"
    verify_file(path, read_json(audit)["files"][str(path)])
    return path, {row["id"]: row for row in load_csv(path)}


def replay(models, pool):
    entry, obs, data, meta = development_data()
    selection = np.flatnonzero(data["snr"] == 10)
    acq = acquisition(*ANCHOR)
    selected, direct = original_acquisition()
    dynamic = acq.usable_bins()
    check(np.array_equal(selected, dynamic), "Original force-line mask changed")
    force_error = float(np.max(abs(direct-1/(acq.fs*acq.nominal_force[selected]))))
    check(force_error < 1e-14, "Original force inverse changed")
    waveforms = {name: data[name] for name in ("clean", "raw")}
    wave_table, summaries, paths = [], {}, [Path(entry[key]["file"]) for key in ("observed", "truth")]
    for seed, model in models.items():
        old, receipt = hot_archive(seed, obs)
        name = hot_name(seed)
        source = V13 / "predictions/dev" / (name + ".npz")
        paths.extend((source, source.with_suffix(".json")))
        output = predict(model, obs["raw"], obs["sigma"], ANCHOR[0])
        waveforms[name] = output
        delta = output.astype(float)-old
        absolute = np.max(abs(delta), axis=1)
        amplitude = np.linalg.norm(old.astype(float), axis=1)
        relative = np.linalg.norm(delta, axis=1)/np.where(amplitude > 0., amplitude, 1.)
        agree = np.where(amplitude > 0., relative <= WAVE_RTOL, absolute <= WAVE_ATOL)
        check(agree.all() and np.array_equal(output[~support(obs["sigma"])], obs["raw"][~support(obs["sigma"])]),
              f"Waveform replay or support changed for seed {seed}")
        wave_table.extend(dict(seed=seed, id=str(id_), support=bool(valid), max_abs=float(e), relative_l2=float(r))
                          for id_, valid, e, r in zip(obs["id"], support(obs["sigma"]), absolute, relative, strict=True))
        worst = int(np.argmax(relative))
        summaries[name] = dict(waveforms=len(old), bitwise_equal=bool(np.array_equal(old, output)),
                               max_abs=float(absolute.max()), max_relative_l2=float(relative.max()),
                               worst_id=str(obs["id"][worst]), archived_sha256=receipt["sha256"],
                               parameter_names=list(model.state_dict()))
        print(f"{name}: {len(old)} waveforms, max relative deviation {relative.max():.2e}", flush=True)
    modal_table = []
    for name, wave in waveforms.items():
        path, original = original_records(name)
        paths.append(path)
        jobs = ((*ANCHOR, FULL_BAND, None, 0., *acq.frf(wave[i], meta[i]["impulse"]), meta[i])
                for i in selection)
        near_complete, mismatches = 0, 0
        for now, i in zip(pool.map(modal_job, jobs, chunksize=12), selection, strict=True):
            old = original[now["id"]]
            match = all(now[key] == int(old[key]) for key in COMPARISON_KEYS)
            mismatches += int(not match)
            near_complete += now["complete"] if meta[i]["group"] == "near" else 0
            modal_table.append(dict(method=name, parent=meta[i]["parent"], group=meta[i]["group"], **now,
                                    **{f"archived_{key}": int(old[key]) for key in COMPARISON_KEYS}, match=match))
        check(mismatches == 0, f"Native scoring changed {mismatches} archived outcomes for {name}")
        if name.startswith("Hot"):
            check(near_complete == IMMUTABLE_NAMES[int(name.split("_")[1])], "v13 near recovery changed")
        summaries.setdefault(name, {}).update(modal_records=len(selection), near_complete=near_complete,
                                               classification_mismatches=mismatches)
        print(f"{name}: {len(selection)} matched modal scores, near complete {near_complete}/384", flush=True)
    write_csv(PREFLIGHT / "anchor_waveforms.csv", wave_table)
    write_csv(PREFLIGHT / "anchor_modal.csv", modal_table)
    return summaries, paths, force_error


def dictionary_checks(grids):
    with np.load(TEMPLATES, allow_pickle=False) as source:
        original = source["physical"]
    texture = []
    for fs, n in grids:
        acq = acquisition(fs, n)
        region, bank = dictionary(fs, n)
        original_grid = (fs, n) == ANCHOR
        checks = bank[np.linspace(0, len(bank)-1, min(len(bank), 19), dtype=int)].astype(float)
        time = packed_to_time(torch.from_numpy(checks), region, n).numpy()
        freq = np.fft.rfft(time, norm="ortho")[:, region]
        original_packing = np.sqrt(2.)*np.concatenate((freq.real, freq.imag), axis=1)
        norm = float(np.max(abs(np.linalg.norm(bank, axis=1)-1.)))
        fft_error = float(np.max(abs(checks-original_packing)))
        origin = 13/fs
        shift = float(np.max(abs(acq.force_spectrum(origin)-
                                acq.nominal_force*np.exp(-2j*np.pi*acq.freq*origin))))
        dc_error = float(abs(acq.nominal_force[0]-1.))
        check(norm < 4e-7 and fft_error < 1e-12 and shift < 1e-12 and dc_error < 1e-12,
              f"Dictionary or force calibration drift on {fs}/{n}")
        if original_grid:
            check(np.array_equal(bank, original), "Reconstructed original dictionary differs in FP32")
        texture.append(dict(fs=fs, n=n, duration_s=acq.seconds, bin_spacing_hz=fs/n,
                            first_hz=float(acq.freq[region.start]), last_hz=float(acq.freq[region.stop-1]),
                            atoms=bank.shape[0], packed_columns=bank.shape[1], bytes=bank.nbytes,
                            max_row_norm_error=norm, inverse_fft_packing_error=fft_error,
                            unit_force_area_error=dc_error, force_shift_error=shift,
                            nominal_contact_s=.004, legacy_equal=bool(np.array_equal(bank, original))
                            if original_grid else None))
    write_csv(PREFLIGHT / "dictionaries.csv", texture)
    return texture


def probe_inputs(fs, n):
    random = np.random.default_rng(np.random.SeedSequence([GEOMETRY_SEED, fs, n]))
    acq = acquisition(fs, n)
    near = np.array([1., .35])@acq.modal_waveforms([55.3, 57.6], [3., 4.], onset=0.)
    near *= .25/(np.linalg.norm(near)/np.sqrt(n))
    pulse = np.zeros(n)
    pulse[min(37, n-2)] = .5
    pulse[-1] = .28
    return (("near", near+random.normal(0., .07, n), .07), ("impulse", pulse, .015),
            ("random", random.normal(0., .13, n), .13))


def geometry_checks(models, grids):
    rows = []
    for seed, model in models.items():
        exact = NativePotential(model).cpu().double().eval().requires_grad_(False)
        for fs, n in grids:
            random = np.random.default_rng(np.random.SeedSequence([GEOMETRY_SEED, fs, n, seed]))
            for name, samples, sigma in probe_inputs(fs, n):
                y = torch.from_numpy(samples[None, :]).requires_grad_()
                sd = torch.tensor([sigma], dtype=y.dtype)
                p, q = (torch.from_numpy(w[None, :]/np.linalg.norm(w))
                        for w in random.standard_normal((2, n)))
                output = exact(y, sd, fs, create_graph=True)
                direct, = torch.autograd.grad(exact.potential(y, sd, fs).sum(), y)
                gap = float((direct-output.detach()).abs().max())
                j_p, = torch.autograd.grad((p*output).sum(), y, retain_graph=True)
                j_q, = torch.autograd.grad((q*output).sum(), y)
                symmetry = abs(float((q*j_p-p*j_q).sum()))
                h = 1e-5*max(1., float(y.detach().norm()))
                with torch.no_grad():
                    finite_diff = (exact.potential(y+h*p, sd, fs)-exact.potential(y-h*p, sd, fs))/(2*h)
                    predicted_direction = (p*output).sum()
                    fd_gap = abs(float(finite_diff-predicted_direction))
                    s = 9.80665
                    converted = exact(s*y, s*sd, fs, s)
                    conversion_gap = float((converted/s-output).abs().max())
                check(max(gap, symmetry, conversion_gap) < CONSERVATIVE_ATOL and fd_gap < 2e-6,
                      f"FP64 consistency check failed at seed {seed}, {fs}/{n}, {name}")
                rows.append(dict(seed=seed, fs=fs, n=n, sample=name, sigma=sigma, gradient_gap=gap,
                                 projected_asymmetry=symmetry, directional_error=fd_gap, unit_error=conversion_gap))

        fs, n = ANCHOR
        y = torch.stack(tuple(torch.from_numpy(samples) for _, samples, _ in probe_inputs(fs, n)))
        y = torch.cat((y, y[:1]), dim=0).requires_grad_()
        sigma = torch.tensor([.003, 1., .00299, 1.0001], dtype=y.dtype)
        output = exact(y, sigma, fs)
        expected, = torch.autograd.grad(exact.potential(y, sigma, fs).sum(), y)
        perm = torch.tensor([3, 1, 0, 2])
        reordered = exact(y[perm], sigma[perm], fs)
        consistency = float((output-expected).detach().abs().max())
        reorder_error = float((output[perm]-reordered).detach().abs().max())
        check(torch.equal(output[2:], y[2:]) and max(consistency, reorder_error) < CONSERVATIVE_ATOL,
              f"Support fallback or batch reorder failed for seed {seed}")
        rows.append(dict(seed=seed, fs=fs, n=n, sample="support_and_reorder", sigma=None,
                         gradient_gap=consistency, projected_asymmetry=None, directional_error=None,
                         unit_error=None, batch_reorder_error=reorder_error, identity_outside_support=True))
        print(f"Seed {seed}: geometric and unit checks completed on {len(grids)} grids", flush=True)
    write_csv(PREFLIGHT / "geometry.csv", rows)
    return rows


def calibration_parents():
    rng = np.random.default_rng(PHYSICAL_SEED)
    parents = []
    for i in range(48):
        gap = rng.uniform(1., 4.)
        low = rng.uniform(14., 94.-gap)
        decay = np.exp(rng.uniform(np.log(.6), np.log(12.), 2)).tolist()
        relative_strength = rng.uniform(.12, 1.)
        parents.append(dict(id=f"near_{i:03d}", fd=[low, low+gap], alpha=decay, gap_hz=gap,
                            residues=[1., float(rng.choice([-1., 1.]))*relative_strength]))
    return parents


def calibration(pool, grids):
    fixture_rows, scores_by_id, summary = [], [], []
    parents = calibration_parents()
    for fs, n in grids:
        acq = acquisition(fs, n)
        for name, (fd, alpha, residues) in KNOWN_CONTROLS.items():
            signed_impulse = -.75
            normalized = signed_impulse*(np.asarray(residues)@acq.modal_waveforms(fd, alpha))/SCALE
            mask, h = acq.frf(normalized, signed_impulse, COMMON_BAND)
            estimate = fit(mask, h, acq, band=COMMON_BAND)
            score = scores(estimate, fd, alpha)
            reconstruction_error = (float(np.linalg.norm(estimate["reconstruction"]-h)/np.linalg.norm(h))
                                    if len(fd) else 0.)
            passed = bool(score["complete"] and (score["max_fd_error_Hz"] or 0.) < .01 and
                          (score["max_alpha_error_per_s"] or 0.) < .05 and reconstruction_error < .01 and
                          estimate["rank"] == len(fd))
            fixture_rows.append(dict(fs=fs, n=n, sample=name, band_hz=f"{acq.freq[mask][0]:g}–{acq.freq[mask][-1]:g}",
                                     n_bins=int(mask.sum()), residue_rank=estimate["rank"],
                                     residual_ref_relative=reconstruction_error, passed=passed, **score))
        jobs, identities = [], []
        for i, parent in enumerate(parents):
            clean = (np.asarray(parent["residues"])@acq.modal_waveforms(parent["fd"], parent["alpha"]))/SCALE
            sigma = float(np.linalg.norm(clean)/np.sqrt(n*10))
            for rep in (-1, 0, 1):
                noisy = "raw" if rep >= 0 else "clean"
                random = np.random.default_rng(np.random.SeedSequence([PHYSICAL_SEED, fs, n, i, rep+1]))
                wave = clean+sigma*random.standard_normal(n) if rep >= 0 else clean
                mask, h = acq.frf(wave, 1., COMMON_BAND)
                name = f"{parent['id']}/{rep}"
                jobs.append((fs, n, COMMON_BAND, None, 0., mask, h, {**parent, "id": name}))
                identities.append(dict(fs=fs, n=n, seconds=acq.seconds, parent=parent["id"], rep=rep, method=noisy,
                                       sigma=sigma if rep >= 0 else 0., gap_hz=parent["gap_hz"],
                                       gap_times_free_s=parent["gap_hz"]*(acq.seconds-.004-acq.calibration.half)))
        outcomes = [dict(**row, **meta) for row, meta in
                    zip(pool.map(modal_job, jobs, chunksize=12), identities, strict=True)]
        scores_by_id.extend(outcomes)
        for method in ("clean", "raw"):
            items = [row for row in outcomes if row["method"] == method]
            for lower, upper in ((0., np.inf), (0., 2.), (2., 4.), (4., np.inf)):
                block = [row for row in items if lower <= row["gap_times_free_s"] < upper]
                if block:
                    summary.append(dict(fs=fs, n=n, seconds=acq.seconds, method=method, lower_gap_T=lower,
                                        upper_gap_T=upper if np.isfinite(upper) else None, records=len(block),
                                        complete=sum(row["complete"] for row in block),
                                        zero_poles=sum(row["zero_poles"] for row in block)))
            print(f"{fs} Hz / {n}: {method} {sum(r['complete'] for r in items)}/{len(items)} complete", flush=True)
    write_json(PREFLIGHT / "calibration_parents.json", dict(seed=PHYSICAL_SEED, parents=parents))
    write_csv(PREFLIGHT / "known_modes.csv", fixture_rows)
    write_csv(PREFLIGHT / "calibration_by_id.csv", scores_by_id)
    write_csv(PREFLIGHT / "calibration_summary.csv", summary)
    return fixture_rows, summary, len(scores_by_id)


def measure_resource(model, device, fs, n, batch, backward):
    random = torch.Generator(device=device).manual_seed(GEOMETRY_SEED+fs+n)
    inputs = .2*torch.randn((batch, n), device=device, generator=random)
    sigma = torch.full((batch,), .08, device=device)
    context = nullcontext if backward else torch.no_grad
    model.requires_grad_(backward)
    # Adam allocates and updates its moments. Zero learning rate keeps the probe weights intact.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.) if backward else None

    def one():
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
        with context():
            output = model(inputs, sigma, fs, create_graph=backward)
            if backward:
                residual = output-.85*inputs
                bins, _ = spectral_bank(fs, n, device, inputs.dtype)
                spectrum = torch.fft.rfft(residual, norm="ortho")[:, bins]
                objective = residual.square().mean() + (spectrum.real.square()+spectrum.imag.square()).mean()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        return output.detach()

    for _ in range(2):
        check(torch.isfinite(one()).all(), "Unstable resource probe")
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_memory = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(RESOURCE_SAMPLES):
        start = perf_counter()
        one()
        torch.cuda.synchronize(device)
        times.append(perf_counter()-start)
    return dict(fs=fs, n=n, mode="forward_backward_adam" if backward else "forward", microbatch=batch,
                completed=True, median_s=float(np.median(times)), p90_s=float(np.quantile(times, .9)),
                occupied_start_bytes=start_memory, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


def resource_checks(model, device):
    rows = []
    for fs, n in dict.fromkeys((*TRAIN_GRIDS, (512, 512), (2048, 8192))):
        for backward in (False, True):
            if not backward:
                batches = (1,)
            elif n >= 8192:
                batches = (4, 2, 1)
            else:
                batches = (32, 16, 8, 4, 2, 1)
            for batch in batches:
                try:
                    reading = measure_resource(model, device, fs, n, batch, backward)
                except torch.cuda.OutOfMemoryError:
                    rows.append(dict(fs=fs, n=n, mode="forward_backward_adam" if backward else "forward",
                                     microbatch=batch, completed=False))
                else:
                    rows.append(reading)
                    print(f"{fs}/{n}, {reading['mode']}, B={batch}: {reading['median_s']:.3f} s, "
                          f"{reading['peak_allocated_bytes']/2**30:.2f} GiB", flush=True)
                    break
                finally:
                    model.zero_grad(set_to_none=True)
                    collect()
                    torch.cuda.empty_cache()
    write_csv(PREFLIGHT / "resources.csv", rows)
    return rows


def preregistration(specs):
    source = [
        PLAN, V13_FREEZE, V13 / "verification.json", TEMPLATES,
        ACC / "signals.py", ACC.parent / "single_hit_measured_force_recovery/force_forward.py",
        ACC.parent / "single_hit_measured_force_recovery/PROTOCOL.json",
        PORTABLE / "run01/ACQUISITION.npz", PORTABLE / "direct_frf_modal/solver.py",
        *(PROGRAM / f"v14_{name}.py" for name in ("grid_common", "acquisition", "model", "score", "preflight")),
        *(Path(spec["checkpoint"]) for spec in specs.values()),
    ]
    return dict(
        training_updates=0, seeds=list(SEEDS), original_grid=ANCHOR, confirm_grids=CONFIRM_GRIDS,
        training_grids=TRAIN_GRIDS, development_grids=DEV_GRIDS, geometry_grids=GEOMETRY_GRIDS,
        fd_nominal_band_hz=FULL_BAND, cross_grid_band_hz=COMMON_BAND, decays_per_s=DECAYS,
        calibration_seed=PHYSICAL_SEED, geometry_seed=GEOMETRY_SEED, calibration_parents=48,
        reference_wave_rtol=WAVE_RTOL, conservative_atol=CONSERVATIVE_ATOL, sources=source_hashes(source),
    )


def run(workers):
    started = perf_counter()
    device = configure()
    status("loading_frozen_weights")
    legacy, specs = hot_models(device)
    models = {seed: NativePotential(model) for seed, model in legacy.items()}
    for seed in SEEDS:
        check(all(torch.equal(v, models[seed].state_dict()[k]) for k, v in legacy[seed].state_dict().items()),
              "The native model changed a trained parameter")
    protocol_file = PREFLIGHT / "protocol.json"
    protocol = preregistration(specs)
    write_json(protocol_file, protocol)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        status("anchor_replay")
        anchors, anchor_paths, force_gap = replay(models, pool)
        status("native_scoring_calibration")
        fixtures, calibration_readout, count = calibration(pool, tuple(dict.fromkeys((*CONFIRM_GRIDS, *DEV_GRIDS))))
    status("dictionary_and_geometry")
    grids = tuple(dict.fromkeys((*GEOMETRY_GRIDS, *DEV_GRIDS)))
    dictionaries = dictionary_checks(grids)
    geometry = geometry_checks(legacy, GEOMETRY_GRIDS)
    status("gpu_resource_measurement")
    resources = resource_checks(models[SEEDS[0]], device)
    complete_grids = {(r["fs"], r["n"]) for r in resources
                      if r["completed"] and r["mode"] == "forward_backward_adam"}
    readiness = all(r["passed"] for r in fixtures) and set(TRAIN_GRIDS).issubset(complete_grids) and (
        (2048, 8192) in complete_grids)
    if complete_grids.issuperset(TRAIN_GRIDS):
        throughputs = {(r["fs"], r["n"]): r["median_s"]*32/r["microbatch"] for r in resources
                       if r["completed"] and r["mode"] == "forward_backward_adam"}
        budget = dict(seconds_per_effective_batch={f"{fs}/{n}": throughputs[fs, n] for fs, n in TRAIN_GRIDS},
                      reference_hours_112000_uniform=sum(throughputs[g] for g in TRAIN_GRIDS)/len(TRAIN_GRIDS)*112000/3600)
    else:
        budget = None
    sources = {**protocol["sources"], **source_hashes(anchor_paths)}
    verify_sources(sources)
    products = source_hashes(sorted(path for path in PREFLIGHT.iterdir()
                                   if path.suffix in (".json", ".csv") and path.name != "verification.json"))
    receipt = dict(verified=True, ready_for_training=readiness, elapsed_seconds=perf_counter()-started,
                   torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device), training_updates=0,
                   original_force_inverse_gap=force_gap, anchors=anchors,
                   calibration_records=count, fixture_total=len(fixtures), fixture_passed=sum(r["passed"] for r in fixtures),
                   dict_grids=len(dictionaries), geometry_rows=len(geometry),
                   max_gradient_gap=max(r["gradient_gap"] for r in geometry),
                   max_asymmetry=max(r["projected_asymmetry"] for r in geometry if r["projected_asymmetry"] is not None),
                   max_unit_error=max(r["unit_error"] for r in geometry if r["unit_error"] is not None),
                   resource_budget=budget, products=products, sources=sources)
    path = PREFLIGHT / "verification.json"
    write_json(path, receipt)
    status("preflight_complete", ready_for_training=readiness, verification_sha256=sha_file(path))
    print(f"Preflight finished: training gate {readiness}; {len(fixtures)} physical fixtures, "
          f"{len(geometry)} gradient controls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with exclusive(RUN):
        try:
            run(args.workers)
        except Exception as error:
            write_json(RUN / "failure.json", dict(type=type(error).__name__, message=str(error), trace=format_exc()))
            status("failed", error=str(error))
            raise
