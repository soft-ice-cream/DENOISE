"""Replay Teacher P on the twenty original observations of the five named cases."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
TRANSFER = Path("unconditional_score/experiments/mechanical_score_tail_coverage_dsm/acceleration_transfer")
ARCHIVE = "five_case_latest_20261203"
SAMPLER_COMMIT = "c9ec7aecf5856ad9edcee41edec19dcc862a082e"
PARENTS = ("Q1-0-g-00255", "Q1-0-g-00290", "Q1-0-g-00361", "scale-0-g-00178", "test_highcount:00101")
FOCUS = dict(zip(PARENTS, (178., 44.75, 174., 82.25, 15.25), strict=True))
LEVELS = (0, 5, 10, 15)
ARMS = ("raw", "P1", "P4", "clean")
FS, N = 512, 2048
BAND = slice(40, 881)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def direct_frf(wave, force):
    return np.fft.rfft(wave, axis=-1)[..., BAND] / (FS*force)


def relative(trace, clean):
    return float(np.linalg.norm(trace-clean)/np.linalg.norm(clean))


def snr(trace, clean):
    error = np.linalg.norm(trace-clean)
    return float(20*np.log10(np.linalg.norm(clean)/error)) if error > 0 else None


def load_cases(transfer):
    previous = transfer / ARCHIVE
    receipt = previous / "VERIFY.json"
    reference = read_json(receipt)
    casefile = previous / "SIGNALS_AND_FRF.npz"
    sources = {str(receipt.relative_to(transfer)): digest(receipt)}
    for path, expected in (reference["source_files"] |
                           {str(casefile.relative_to(transfer)): reference["output_files"][casefile.name]}).items():
        file = transfer / path.replace("\\", "/")
        observed = digest(file)
        require(observed == expected, f"The original archive changed: {file}")
        sources[file.relative_to(transfer).as_posix()] = observed
    root = transfer / "frf_classical_comparison"
    meta = read_json(root / "CASE_PARAMETERS.json")
    with np.load(casefile, allow_pickle=False) as sealed, \
            np.load(root/"CASE_DATA.npz", allow_pickle=False) as original, \
            np.load(transfer/"run01"/"ACQUISITION.npz", allow_pickle=False) as instrument:
        cases = {key: sealed[key] for key in sealed.files}
        expected = [f"{p}/positive/{db}/0" for p in PARENTS for db in LEVELS]
        require(cases["query_id"].tolist() == expected and cases["acceleration"].shape == (20, 3, N)
                and cases["parent"].tolist() == np.repeat(PARENTS, 4).tolist()
                and cases["nominal_db"].tolist() == list(LEVELS)*len(PARENTS),
                "The selected query IDs or their order differ from the original five cases")
        require(cases["states"].tolist() == ["raw", "denoised", "clean"]
                and np.array_equal(cases["frequency_hz"], np.arange(40, 881)/4)
                and np.array_equal(cases["time_s"], np.arange(N)/FS),
                "Unexpected waveform or frequency axes")
        indexed = {q: i for i, q in enumerate(original["query_id"].tolist())}
        selection = [indexed[q] for q in expected]
        raw, clean = original["arms"].tolist().index("raw"), original["arms"].tolist().index("clean")
        waves = original["accelerations"][selection][:, [raw, clean]]
        frfs = original["frf"][selection][:, [raw, clean]]
        require(np.array_equal(waves, cases["acceleration"][:, [0, 2]])
                and np.array_equal(frfs, cases["complex_frf"][:, [0, 2]])
                and np.array_equal(original["sigma"][selection], cases["sigma_normalized"]),
                "Raw, clean, or noise sigma differ between the original archives")
        force = instrument["unit_force_spectrum"][instrument["fri"]]
        impulses = np.array([meta[p]["effective_impulse"] for p in cases["parent"]])
        require(np.array_equal(force*impulses[:, None], cases["complex_force_spectrum"]),
                "Signed force reference changed")
        require(np.array_equal(direct_frf(cases["acceleration"], cases["complex_force_spectrum"][:, None, :]),
                               cases["complex_frf"]), "Complex FRF no longer reproduces the original archive")
    return cases, meta, sources, reference


def release(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args]).decode().strip()

    require(git("rev-parse", f"{SAMPLER_COMMIT}^{{commit}}") == SAMPLER_COMMIT,
            "The requested sampler commit is missing")
    result = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", SAMPLER_COMMIT, "--",
                             "teacher_p_multistep", "teacher_p", "route3_test_code"], check=False)
    require(result.returncode == 0, "Inference or scoring package differs from the pinned Git revision")
    sys.path.insert(0, str(repo))
    solver = repo / "route3_test_code" / TRANSFER / "direct_frf_modal"
    sys.path.insert(0, str(solver))
    weights = read_json(repo/"teacher_p"/"manifest.json")
    inputs = [repo/"teacher_p"/"manifest.json", *sorted((repo/"teacher_p_multistep").glob("*.py")),
              *sorted((repo/"teacher_p").glob("*.py")), solver/"solver.py", solver/"run_fits.py",
              solver.parent/"all_mode_review"/"reconstruction.py", solver.parent/"signals.py",
              solver.parents[3]/"diagnostics"/"pure_v2_modal_identification"/"modal.py"]
    return weights, {p.relative_to(repo).as_posix(): digest(p) for p in dict.fromkeys(inputs)}


def infer(cases, weights, history):
    from teacher_p import ACCELERATION_SCALE, load_model
    from teacher_p_multistep import predict
    from teacher_p_multistep.sampler import DRAWS, ETA, RHO, SEED, STEPS, STOP

    require(torch.cuda.is_available(), "The published reference inference uses CUDA FP32")
    require(float(cases["normalization_scale"]) == ACCELERATION_SCALE, "Teacher acceleration scale mismatch")
    require(weights["files"]["C_ema"]["state_sha256"] == history["C_ema_state_digest"]
            and weights["files"]["physical_input_checkpoint"]["sha256"] == history["physical_base_sha256"]
            and weights["files"]["physical_synthesis_checkpoint"]["sha256"] == history["physical_head_sha256"],
            "The released teacher differs from the prior five-case reference")
    model = load_model(device="cuda")
    raw = np.ascontiguousarray(cases["acceleration"][:, 0]/ACCELERATION_SCALE, dtype=np.float32)
    sigma = cases["sigma_normalized"].astype(np.float32)
    started = perf_counter()
    p1 = np.stack([model.predict(y, sd) for y, sd in zip(raw, sigma, strict=True)])
    p1_seconds = perf_counter()-started
    p4, nfe = np.empty_like(raw), np.empty(len(sigma), dtype=int)
    rng_indices = np.empty(len(sigma), dtype=int)
    batched = [(index, np.flatnonzero(cases["nominal_db"] == level)) for index, level in enumerate(LEVELS)]
    started = perf_counter()
    for index, rows in batched:
        p4[rows], nfe[rows] = predict(model, raw[rows], sigma[rows], rng_index=index, return_nfe=True)
        rng_indices[rows] = index
    p4_seconds = perf_counter()-started
    for index, rows in batched:
        repeated, repeat_nfe = predict(model, raw[rows], sigma[rows], rng_index=index, return_nfe=True)
        require(np.array_equal(repeated, p4[rows]) and np.array_equal(repeat_nfe, nfe[rows]),
                f"Sampler replay differs in RNG group {index}")
    expected_nfe = np.where((sigma >= .003) & (sigma <= 1.), np.where(sigma <= STOP, 1, STEPS*DRAWS), 0)
    require(np.array_equal(nfe, expected_nfe) and np.array_equal(p4[nfe == 1], p1[nfe == 1]),
            "A record did not use the published sigma route")
    restored = p1.astype(float)*ACCELERATION_SCALE
    errors = np.asarray([relative(x, old) for x, old in zip(restored, cases["acceleration"][:, 1], strict=True)])
    require(errors.max() <= 1e-5, "Frozen one-step teacher failed archived waveform replay")
    waves = np.stack((cases["acceleration"][:, 0], restored,
                      p4.astype(float)*ACCELERATION_SCALE, cases["acceleration"][:, 2]), axis=1)
    settings = dict(steps=STEPS, draws=DRAWS, rho=RHO, eta=ETA, stop_sigma=STOP, seed=SEED,
                    rng_by_nominal_db=dict(zip(LEVELS, range(len(LEVELS)), strict=True)),
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype="float32",
                    p1_seconds=p1_seconds, p4_seconds=p4_seconds, replay_bitwise=True,
                    historical_p1_max_relative_l2=float(errors.max()), historical_p1_bitwise=bool(np.all(errors == 0.)))
    return waves, nfe, rng_indices, settings


class Rows(list):
    writerow = list.append


def score(cases, meta, waves, frfs, nfe, rng):
    from run_fits import fit, emit_scores
    from solver import archived

    modal, per_mode, poles = Rows(), Rows(), Rows()
    metrics = []
    focus = []
    for i, key in enumerate(cases["query_id"]):
        parent, level, key = str(cases["parent"][i]), int(cases["nominal_db"][i]), str(key)
        info = meta[parent]
        by_arm = dict(zip(ARMS, frfs[i], strict=True))
        by_wave = dict(zip(ARMS, waves[i], strict=True))
        row = dict(parent=parent, query_id=key, nominal_db=level, sigma_normalized=cases["sigma_normalized"][i],
                   p4_nfe=nfe[i], rng_index=rng[i])
        truth = dict(panel="five_case", parent=parent, rep=0, snr=level, group=info.get("family", "highcount"),
                     branch=info["branch"], state="on", model="teacher_p", fd=info["fd_hz"], alpha=info["decay"],
                     residues=info["engine_output_gain"]*np.asarray(info["beta"])*np.asarray(info["gamma"]),
                     frfs=by_arm)
        center = FOCUS[parent]
        central, = np.flatnonzero(cases["frequency_hz"] == center)
        local = abs(cases["frequency_hz"]-center) <= 1.
        for arm in ARMS:
            previous = len(per_mode), len(poles)
            emit_scores(truth, arm, fit(by_arm[arm]), (modal, per_mode, poles))
            modal[-1]["query_id"] = key
            for entry in [*per_mode[previous[0]:], *poles[previous[1]:]]:
                entry["query_id"] = key
            if arm != "clean":
                row[f"snr_{arm}_db"] = snr(by_wave[arm], by_wave["clean"])
                row[f"prefix38_{arm}_db"] = snr(by_wave[arm][:38], by_wave["clean"][:38])
                row[f"relative_frf_{arm}"] = relative(by_arm[arm], by_arm["clean"])
            row[f"hits_{arm}"] = modal[-1]["hit"]
            row[f"extras_{arm}"] = modal[-1]["extra"]
            row[f"complete_{arm}"] = modal[-1]["complete"]
            focus.append(dict(parent=parent, query_id=key, nominal_db=level, arm=arm, center_hz=center,
                              center_height_ratio=abs(by_arm[arm][central])/abs(by_arm["clean"][central]),
                              window_max_ratio=np.max(abs(by_arm[arm][local]))/np.max(abs(by_arm["clean"][local])),
                              relative_local_frf=relative(by_arm[arm][local], by_arm["clean"][local])))
        row["p4_minus_p1_snr_db"] = row["snr_P4_db"]-row["snr_P1_db"]
        row["p4_minus_p1_frf_pp"] = 100*(row["relative_frf_P4"]-row["relative_frf_P1"])
        row["p4_minus_p1_hits"] = row["hits_P4"]-row["hits_P1"]
        metrics.append(row)
    require(len(modal) == 20*len(ARMS), "A case is missing from modal scoring")
    return metrics, focus, modal, per_mode, poles, archived.ORDERS


def main():
    default_repo = WORKSPACE if (WORKSPACE/"teacher_p_multistep").is_dir() else WORKSPACE/".github-delivery-v14"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=default_repo)
    parser.add_argument("--archive-root", type=Path, default=WORKSPACE/TRANSFER)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/"VERIFY.json").exists(), f"Use a new output directory: {out}")
    torch.set_num_threads(1)
    cases, meta, archive_hashes, history = load_cases(args.archive_root.resolve())
    weights, code = release(args.repo.resolve())
    waves, nfe, rng, settings = infer(cases, weights, history)
    print(f"Replayed 20 observations. Teacher P routes: {sum(nfe == 16)} four-step, {sum(nfe == 1)} one-step.",
          flush=True)
    frfs = direct_frf(waves, cases["complex_force_spectrum"][:, None, :])
    metrics, focus, modal, by_mode, poles, orders = score(cases, meta, waves, frfs, nfe, rng)
    for name, table in (("METRICS.csv", metrics), ("LOCAL_PEAKS.csv", focus), ("MODAL.csv", modal),
                        ("BY_MODE.csv", by_mode), ("POLES.csv", poles)):
        write_csv(out/name, table)
    with (out/"PREDICTIONS.npz").open("wb") as file:
        np.savez_compressed(file, parent=cases["parent"], query_id=cases["query_id"], nominal_db=cases["nominal_db"],
                            sigma_normalized=cases["sigma_normalized"], p4_nfe=nfe, rng_index=rng, arms=np.array(ARMS),
                            prediction_P1=waves[:, 1], prediction_P4=waves[:, 2], complex_frf_P1=frfs[:, 1],
                            complex_frf_P4=frfs[:, 2], time_s=cases["time_s"], frequency_hz=cases["frequency_hz"],
                            normalization_scale=cases["normalization_scale"])
    from report import create_figures, create_report

    figures = create_figures(out, cases, meta, waves, frfs, PARENTS, LEVELS, FOCUS, ARMS)
    create_report(out, metrics, focus, modal, settings, PARENTS, LEVELS, figures)
    files = [out/name for name in ("METRICS.csv", "LOCAL_PEAKS.csv", "MODAL.csv", "BY_MODE.csv",
                                  "POLES.csv", "PREDICTIONS.npz", "RESULTS.md")]
    products = {p.relative_to(out).as_posix(): digest(p) for p in [*files, *figures.values()]}
    verify = dict(sampler_commit=SAMPLER_COMMIT, source_code=code, original_files=archive_hashes,
                  evaluation_scripts={name: digest(HERE/name) for name in ("run.py", "report.py")},
                  teacher_weights={key: value["sha256"] for key, value in weights["files"].items()},
                  execution=settings, exact_observations=20, stable_pole_orders=orders, fit_records=len(modal),
                  nfe_counts={str(count): int((nfe == count).sum()) for count in sorted(set(nfe.tolist()))},
                  assets=products)
    (out/"VERIFY.json").write_text(json.dumps(verify, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Finished twenty paired observations and {len(modal)} Route 3 readouts.", flush=True)


if __name__ == "__main__":
    main()
