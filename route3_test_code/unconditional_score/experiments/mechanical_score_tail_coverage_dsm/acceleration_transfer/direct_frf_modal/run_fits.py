"""Run frozen direct complex FRF fits, then open modal truth only for scoring."""
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import gzip
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
GRID = np.arange(10.0, 220.25, 0.25)
META = "panel parent rep snr group branch state model arm".split()
RECORD = "n_truth n_est hit miss extra any_extra complete signal_frf_rel recon_frf_rel recon_frf_l2 recon_peak_frf_rel recon_off_frf_rel self_fit_rel".split()
MODE = "truth_index fd truth_zeta truth_residue hit est_index abs_fd_hz abs_alpha abs_zeta_pp abs_residue_scaled local_frf_rel closest_hz".split()
POLE = "est_index fd_hz fn_hz alpha zeta physical_residue truth_index".split()


def fit(h):
    from solver import fit_frf
    return fit_frf(GRID, h)


def fit_pair(pair):
    return tuple(fit(h) for h in pair)


def digest(h):
    return hashlib.sha256(np.asarray(h, dtype="<c16").tobytes()).hexdigest()


def relative(error, reference):
    d = np.linalg.norm(reference)
    return float(np.linalg.norm(error) / d) if d else None


def emit_scores(r, arm, result, writers):
    freqs, alphas, residues = (np.asarray(r[k], dtype=float) for k in ("fd", "alpha", "residues"))
    est = result["fd_hz"]
    cost = abs(freqs[:, None] - est)
    i, j = linear_sum_assignment(np.where(cost <= 1, cost, 1e6))
    matched = {int(t): int(e) for t, e in zip(i, j) if cost[t, e] <= 1}
    inverse = {e: t for t, e in matched.items()}
    obs = r["frfs"]["model" if arm == "denoised" else arm]
    ref = r["frfs"]["clean"]
    reconstructed = result["h_reconstructed"]
    error = reconstructed - ref
    band = np.abs(GRID[:, None] - freqs) <= 3
    peaks = band.any(axis=1)
    meta = {key: r[key] for key in META[:-1]}
    meta["arm"] = arm
    nh = len(matched)
    extra, miss = len(est) - nh, len(freqs) - nh
    writers[0].writerow(dict(**meta, n_truth=len(freqs), n_est=len(est), hit=nh, miss=miss,
        extra=extra, any_extra=int(extra > 0), complete=int(extra == miss == 0),
        signal_frf_rel=relative(obs - ref, ref), recon_frf_rel=relative(error, ref),
        recon_frf_l2=float(np.linalg.norm(error)), recon_peak_frf_rel=relative(error[peaks], ref[peaks]),
        recon_off_frf_rel=relative(error[~peaks], ref[~peaks]), self_fit_rel=relative(reconstructed - obs, obs)))
    for t, f in enumerate(freqs):
        e = matched.get(t)
        zeta = alphas[t] / np.hypot(2 * np.pi * f, alphas[t])
        distances = abs(np.delete(freqs, t) - f)
        scale = np.max(abs(residues))
        fields = dict(**meta, truth_index=t, fd=f, truth_zeta=zeta, truth_residue=residues[t],
            hit=int(e is not None), est_index=e, closest_hz=float(min(distances)) if distances.size else None,
            local_frf_rel=relative(error[band[:, t]], ref[band[:, t]]))
        if e is not None:
            fields.update(abs_fd_hz=abs(f-est[e]), abs_alpha=abs(alphas[t]-result["alpha"][e]),
                abs_zeta_pp=100*abs(zeta-result["zeta"][e]),
                abs_residue_scaled=abs(residues[t]-result["residue"][e])/scale if scale else None)
        writers[1].writerow(fields)
    for e, f in enumerate(est):
        writers[2].writerow(dict(**meta, est_index=e, fd_hz=f, fn_hz=result["fn_hz"][e], alpha=result["alpha"][e],
            zeta=result["zeta"][e], physical_residue=result["residue"][e], truth_index=inverse.get(e)))


def write_evidence(stream, identity, spectrum, result):
    compact = dict(spectrum_sha256=digest(spectrum), identity=identity, chains=result["chains"],
                   orders=result["fits"], physical_residue_fit_rank=result["residue_rank"])
    stream.write(json.dumps(compact, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                    default=lambda x: x.item())+"\n")


def main():
    from inputs import iter_records, verify_sources
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, default=HERE/"run")
    args = parser.parse_args()
    start = time.monotonic()
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    manifest = verify_sources()
    records = [r for panel in ("q1", "latest") for r in iter_records(panel)]
    counts = Counter(r["panel"] for r in records)
    if counts != {"q1": 3716, "latest": 1408}:
        raise ValueError(counts)
    keys = [(r["panel"], r["parent"], r["rep"], r["snr"], r["state"]) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Nonunique paired recording key")
    clean_spectra, clean_keys = {}, []
    for r in records:
        if not np.array_equal(r["freq"], GRID):
            raise ValueError("Unequal frequency grids")
        k = digest(r["frfs"]["clean"])
        clean_spectra[k] = r["frfs"]["clean"]
        clean_keys.append(k)
    out.mkdir(parents=True, exist_ok=True)
    (out/"source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf8")
    print(f"{counts}, {len(clean_spectra)} distinct clean spectra, {args.workers} workers", flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(gzip.open(out/"fit_evidence.jsonl.gz", "wt", encoding="utf8"))
        writers = []
        for filename, fields in [("records", RECORD), ("modes", MODE), ("poles", POLE)]:
            handle = stack.enter_context((out/(filename+".csv")).open("w", encoding="utf-8-sig", newline=""))
            writer = csv.DictWriter(handle, fieldnames=META+fields)
            writer.writeheader()
            writers.append(writer)
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers))
        clean_results = {}
        for k, v in zip(clean_spectra, pool.map(fit, clean_spectra.values(), chunksize=4)):
            write_evidence(stream, ["clean", k], clean_spectra[k], v)
            clean_results[k] = v
        for r, k in zip(records, clean_keys):
            emit_scores(r, "clean", clean_results[k], writers)
        print(f"All clean controls scored in {time.monotonic()-start:.1f}s", flush=True)
        del clean_results
        pairs = ((r["frfs"]["raw"], r["frfs"]["model"]) for r in records)
        for index, (r, results) in enumerate(zip(records, pool.map(fit_pair, pairs, chunksize=3)), 1):
            for key, arm, fitted in zip(("raw", "model"), ("raw", "denoised"), results):
                emit_scores(r, arm, fitted, writers)
                write_evidence(stream, [*keys[index-1], arm], r["frfs"][key], fitted)
            if index % 1000 == 0:
                print(f"{index}/{len(records)} paired records scored", flush=True)
    metadata = dict(records=dict(counts), clean_fits=len(clean_spectra), measurement_fits=len(records)*2,
                    order_sweep=list(range(2,25,2)), wall_seconds=time.monotonic()-start, workers=args.workers,
                    new_network_forwards=0, optimizer_updates=0)
    (out/"run.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    print(metadata, flush=True)


if __name__ == "__main__":
    main()

