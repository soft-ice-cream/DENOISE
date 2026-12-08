"""Resume development using the v12 archive that supplied v13's U scores."""

import argparse
from traceback import format_exc

from v14_grid_common import RUN, SEEDS, source_hashes, status, write_json
from v13_common import control_locations, frozen_json
from v5_train import exclusive
import v14_evaluate
from v14_run import run

registered_paths = v14_evaluate.anchor_archive_paths


def archived_control_paths():
    paths = registered_paths()
    original = control_locations()
    for seed in SEEDS:
        name = f"U_{seed}"
        paths[name] = original[name]
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with exclusive(RUN):
        try:
            v14_evaluate.anchor_archive_paths = archived_control_paths
            controls = archived_control_paths()
            sources = [path / "audit.json" for seed in SEEDS for path in controls[f"U_{seed}"]]
            frozen_json(RUN/"scoring_reference_correction.json",
                        dict(reason="The v13 development ledger references the v12 U score archive",
                             sources=source_hashes([__file__, *sources])))
            run(args.workers)
        except Exception as error:
            write_json(RUN/"failure.json", dict(type=type(error).__name__, message=str(error), trace=format_exc()))
            status("failed", detail=str(error))
            raise
        finally:
            v14_evaluate.anchor_archive_paths = registered_paths
