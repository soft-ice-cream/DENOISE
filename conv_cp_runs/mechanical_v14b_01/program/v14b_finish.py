"""Apply the development decision and verify the resulting v14b delivery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from traceback import format_exc

from v14b_common import COMPARISON, PROTOCOL, RUN, check, configure, hot_models, np, read_json, sha_file, status, write_json
from v14b_geometry import verify_all
from v14b_report import verify_and_report
from v2_score import load_csv
from v5_train import exclusive


def inspect_boundaries(decision):
    path = COMPARISON / decision["selections"][-1]["phase"] / "step_08000"
    points = load_csv(path/"cross_dev.csv")
    by_id = load_csv(path/"cross_dev_by_id.csv")
    report = []
    for item in points:
        if item["protection"] == "True":
            continue
        records = [row for row in by_id if all(row[k] == item[k] for k in ("method", "fs", "n"))]
        effective = np.asarray([float(r["effective_seconds"]) for r in records])
        gap = np.asarray([float(r["gap_hz"]) for r in records])
        zeros = np.asarray([int(r["zero_poles"]) for r in records], dtype=bool)
        report.append(dict(method=item["method"], fs=int(item["fs"]), n=int(item["n"]),
                           front_gain_db=float(item["front_gain_db"]), tail_gain_db=float(item["tail_gain_db"]),
                           zero_delta=float(item["zero_delta_raw"]),
                           effective_seconds=np.quantile(effective, [0., .5, 1.]).tolist(),
                           short_resolution=int(np.count_nonzero(gap*effective < 2)),
                           zero_short_resolution=int(np.count_nonzero(zeros & (gap*effective < 2)))))
    check(report, "Expected at least one failed boundary protection check")
    write_json(COMPARISON/"boundary_diagnosis.json", report)


def finish(workers):
    decision = read_json(RUN/"development_decision.json")
    action = decision["action"]
    independent = action == "confirmation_required"
    if action == "residual_required":
        from v14b_residual import run_residual
        record = COMPARISON/"residual"/"decision.json"
        if record.exists():
            residual = read_json(record)
            for spec in residual["models"].values():
                check(sha_file(spec["path"]) == spec["sha256"], "Residual weights changed")
        else:
            device = configure()
            legacy, specs = hot_models(device)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                residual = run_residual(legacy, specs, read_json(PROTOCOL), device, pool)
        independent = residual["qualifies"]
    elif action == "inspect_boundaries":
        inspect_boundaries(decision)
    if independent:
        from v14b_confirm import confirm
        directory = COMPARISON/"confirmation"
        if not (directory/"decision.json").exists():
            confirm(workers)
        else:
            old = read_json(directory/"decision.json")
            check(sha_file(directory/"freeze.json") == old["freeze_sha256"] and
                  sha_file(directory/"prediction_barrier.json") == old["prediction_barrier_sha256"],
                  "Completed confirmation receipts changed")
    status("verifying_geometry_and_delivery")
    verify_all()
    receipt = verify_and_report()
    status("complete", action=receipt["action"], new_updates=receipt["new_updates"],
           checkpoints=receipt["checkpoint_count"], verified=receipt["verified"])
    print(f"v14b verified: {receipt['new_updates']:,} updates, {receipt['checkpoint_count']} checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with exclusive(RUN):
        try:
            finish(args.workers)
        except Exception as error:
            write_json(RUN/"finish_failure.json", dict(error=str(error), traceback=format_exc()))
            status("finish_failed", error=str(error))
            raise
