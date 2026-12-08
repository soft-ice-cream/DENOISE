"""Score ID-aligned waveform predictions on the published v13 development board."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN.with_name("mechanical_v3_01") / "program"))

from v3_common import np, read_json, read_npz, sha_file, verify_file, write_csv, write_json
from v3_data import metadata
from v3_scoring import _matched_rows
from v2_score import align


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, help="NPZ with id and prediction arrays")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    manifest_path = RUN / "development_manifest.json"
    manifest = read_json(manifest_path)
    observed, truth = (manifest["development"][key] for key in ("observed", "truth"))
    for source in (observed, truth):
        verify_file(ROOT / source, manifest["files"][source]["sha256"])
    observations, target = (read_npz(ROOT / path) for path in (observed, truth))
    if not all(np.array_equal(observations[key], target[key]) for key in ("id", "sigma")):
        raise ValueError("Development observations and truth are misaligned")

    archive = read_npz(args.prediction)
    ids = archive["id"]
    if ids.ndim != 1 or not len(ids):
        raise ValueError("Expected a nonempty vector of development IDs")
    selected = np.isin(observations["id"], ids)
    panel = {key: values[selected] for key, values in {**observations, **target}.items()}
    output = align(panel, ids, archive["prediction"])
    if "sigma" in archive:
        sigma_by_id = dict(zip(ids.tolist(), archive["sigma"], strict=True))
        if not np.array_equal(panel["sigma"], [sigma_by_id[key] for key in panel["id"]]):
            raise ValueError("Prediction noise scales are misaligned")

    args.out.mkdir(parents=True, exist_ok=False)
    context = nullcontext() if args.workers == 1 else ProcessPoolExecutor(max_workers=args.workers)
    with context as pool:
        records, modes, poles, _, retries, failures, requested = _matched_rows(
            metadata("dev", panel), panel, "candidate", output, pool, False,
        )
    for name, rows in (("records", records), ("modes", modes), ("poles", poles), ("retries", retries)):
        write_csv(args.out / f"{name}.csv", rows)
    write_json(args.out / "audit.json", {
        "development_manifest_sha256": sha_file(manifest_path),
        "prediction_sha256": sha_file(args.prediction),
        "observations": len(records),
        "modal_requested": requested,
        "modal_completed": sum("complete" in row for row in records),
        "modal_failed": failures,
    })
    if failures:
        raise SystemExit(f"Route 3 failed on {len(failures)} records. See {args.out / 'audit.json'}")


if __name__ == "__main__":
    main()
