"""Execute the v14 development stages and apply their registered branch rules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from traceback import format_exc

from v14_grid_common import (
    DEV_GRIDS, PREFLIGHT, PROGRAM, RUN, SEEDS, TRAIN_GRIDS, check, configure, hot_models, np,
    read_json, sha_file, source_hashes, status, verify_file, verify_sources, write_json,
)
from v14_data import BALANCED_MIXTURE, DATA, MIXTURE, make_mixture, mixture_identities
from v14_evaluate import OUTPUT, anchor_score, cross_development
from v14_train import (
    BACKBONE_LR, BATCH, FORMAL_STEPS, HEAD_LR, MIN_LR, PROTOCOL, WARM_STEPS, checkpoint_models,
    file_for, train_until,
)
from v5_train import exclusive
from v2_score import load_csv

ORIGINAL_MIXTURE = "mixture7030"
EQUAL_MIXTURE = "mixture_equal"
WARM_DROP = -.03
SCREEN_MARGIN = -.02


def freeze_training():
    preflight = PREFLIGHT/"verification.json"
    pre = read_json(preflight)
    check(pre["ready_for_training"] and pre["training_updates"] == 0, "Preflight did not pass")
    verify_sources(pre["products"])
    verify_sources(pre["sources"])
    training_files = [PROGRAM/f"v14_{x}.py" for x in ("data", "evaluate", "train", "run")]
    mixture = DATA/ORIGINAL_MIXTURE/"seal.json"
    verify_sources(read_json(mixture)["files"])
    hashes = source_hashes([preflight, mixture, *training_files])
    if PROTOCOL.exists():
        saved = read_json(PROTOCOL)
        check(saved["sources"] == hashes, "Frozen v14 training sources changed")
        return saved
    measured = load_csv(PREFLIGHT/"resources.csv")
    micro, batches = {}, {}
    for row in measured:
        key = int(row["fs"]), int(row["n"])
        if row["completed"] == "True" and row["mode"] == "forward_backward_adam" and key in TRAIN_GRIDS:
            k = f"{key[0]}/{key[1]}"
            micro[k] = int(row["microbatch"])
            batches[k] = float(row["median_s"])*BATCH/micro[k]
    check(len(micro) == len(TRAIN_GRIDS), "A training microbatch has no resource probe")
    pairs = {key: sum(p*batches[grid] for grid, p in {
        **dict.fromkeys(batches, tail / 5), "512/2048": anchor}.items())
             for key, anchor, tail in (("primary", .30, .70), ("retry", .40, .60))}
    protocol = dict(sources=hashes, seeds=list(SEEDS), batch=BATCH, microbatches=micro,
                    grids=TRAIN_GRIDS, development_grids=DEV_GRIDS,
                    mixture=MIXTURE, equal_mixture=BALANCED_MIXTURE,
                    warmup=dict(steps=8000, interim=4000, margin=WARM_DROP, anchor_fraction=.15,
                                backup_anchor_fraction=.225, backups=1, objective="clean"),
                    supervision=dict(steps=24000, interim=12000, arms=dict(A="clean", B="mixed"),
                                     development_margin=SCREEN_MARGIN, tie="A"),
                    training_rates=dict(head=HEAD_LR, backbone=BACKBONE_LR, final=MIN_LR),
                    bare_compute_hours=dict(warm=2*WARM_STEPS*pairs["primary"]/3600.,
                                           primary=112000*pairs["primary"]/3600.,
                                           equal=64000*pairs["primary"]/3600.,
                                           backup=2*WARM_STEPS*pairs["retry"]/3600.))
    write_json(PROTOCOL, protocol)
    return read_json(PROTOCOL)


def phase(legacy, specs, name, mixture, fraction, arms, endpoints, device, micro, pool, warm=None):
    timeline = {}
    for step in endpoints:
        for seed in SEEDS:
            train_until(legacy[seed], specs[seed], seed, name, mixture, fraction, arms, step, device, micro, warm)
        destination = OUTPUT/name/f"step_{step:05d}"
        models = checkpoint_models(legacy, name, step)
        status("scoring_original_development", phase=name, step=step)
        anchor = anchor_score(models, pool, destination)
        print(f"{name} s{step}: " + ", ".join(f"{k}={p['near_complete']}/384" for k, p in anchor.items()), flush=True)
        timeline[step] = anchor
    return timeline


def warm_result(anchor):
    return all(readout["versus_hot"]["mean"] >= WARM_DROP for readout in anchor.values())


def choose_arm(anchor, cross):
    result = {}
    for arm in ("A", "B"):
        keys = {f"supervision_{arm}_{seed}_{FORMAL_STEPS:05d}" for seed in SEEDS}
        primary = [anchor[key] for key in sorted(keys)]
        field = [row for row in cross if row["method"] in keys]
        check(len(field) == 2*(len(DEV_GRIDS)-1), "Missing development grid")
        anchor_pass = all(row["versus_hot"]["mean"] >= SCREEN_MARGIN and row["versus_u"]["mean"] > 0.
                          and row["engineering"] for row in primary)
        cross_pass = all(row["protections"] for row in field)
        result[arm] = dict(anchor_pass=anchor_pass, cross_protections=cross_pass,
                           mean_seen_complete=float(np.mean([row["complete"] for row in field
                                                            if (row["fs"], row["n"]) in TRAIN_GRIDS])))
    eligible = [a for a, p in result.items() if p["anchor_pass"] and p["cross_protections"]]
    selected = max(eligible, key=lambda a: (result[a]["mean_seen_complete"], a == "A")) if eligible else None
    return dict(selected=selected, by_arm=result)


def run(workers):
    started = perf_counter()
    existing = RUN/"development_decision.json"
    if existing.exists():
        frozen = read_json(existing)
        verify_file(PROTOCOL, frozen["training_protocol_sha256"])
        verify_sources(frozen["files"])
        print(f"Development already complete: {frozen['action']}", flush=True)
        return
    status("locking_training_inputs")
    if not (DATA/ORIGINAL_MIXTURE/"seal.json").exists():
        pre = read_json(PREFLIGHT/"verification.json")
        check(pre["ready_for_training"], "Preflight did not pass")
        verify_sources(pre["sources"])
        verify_sources(pre["products"])
        status("enrolling_training_parents")
        with exclusive(DATA):
            make_mixture(ORIGINAL_MIXTURE, MIXTURE)
    protocol = freeze_training()
    device = configure()
    legacy, specs = hot_models(device)
    records = {}
    action = "warmup_stopped"
    selected = None
    with ProcessPoolExecutor(max_workers=workers) as pool:
        warm, fraction = "warmup", .15
        records[warm] = phase(legacy, specs, warm, ORIGINAL_MIXTURE, fraction, {"warm": "clean"},
                              (4000, WARM_STEPS), device, protocol["microbatches"], pool)
        if not warm_result(records[warm][WARM_STEPS]):
            warm, fraction = "warmup_retry", .225
            status("registered_warmup_retry", fraction=fraction)
            records[warm] = phase(legacy, specs, warm, ORIGINAL_MIXTURE, fraction, {"warm": "clean"},
                                  (4000, WARM_STEPS), device, protocol["microbatches"], pool)
        if warm_result(records[warm][WARM_STEPS]):
            action = "development_stopped"
            name = "supervision"
            arms = {"A": "clean", "B": "mixed"}
            records[name] = phase(legacy, specs, name, ORIGINAL_MIXTURE, fraction, arms, (12000, FORMAL_STEPS),
                                  device, protocol["microbatches"], pool, warm)
            destination = OUTPUT/name/f"step_{FORMAL_STEPS:05d}"
            models = checkpoint_models(legacy, name, FORMAL_STEPS)
            status("native_development_scoring", phase=name)
            cross = cross_development(models, pool, destination)
            choice = choose_arm(records[name][FORMAL_STEPS], cross)
            write_json(destination/"selection.json", choice)
            selected = choice["selected"]
            if selected:
                status("enrolling_equal_mixture", selected=selected)
                with exclusive(DATA):
                    make_mixture(EQUAL_MIXTURE, BALANCED_MIXTURE, {ORIGINAL_MIXTURE: mixture_identities(ORIGINAL_MIXTURE)})
                equal_warm, equal_joint = "equal_warmup", "equal_supervision"
                records[equal_warm] = phase(legacy, specs, equal_warm, EQUAL_MIXTURE, fraction, {"warm": "clean"},
                                            (WARM_STEPS,), device, protocol["microbatches"], pool)
                records[equal_joint] = phase(legacy, specs, equal_joint, EQUAL_MIXTURE, fraction,
                                             {selected: arms[selected]}, (FORMAL_STEPS,), device,
                                             protocol["microbatches"], pool, equal_warm)
                status("native_development_scoring", phase=equal_joint)
                cross_development(checkpoint_models(legacy, equal_joint, FORMAL_STEPS), pool,
                                  OUTPUT/equal_joint/f"step_{FORMAL_STEPS:05d}")
                action = "confirmation_ready"
    files, updates = [], 0
    for name, timeline in records.items():
        for seed in SEEDS:
            for step in timeline:
                file = file_for(name, seed, step).with_suffix(".json")
                readout = read_json(file)
                verify_sources(readout["files"])
                files.extend([file, *readout["files"]])
                if step == max(timeline):
                    updates += sum(readout["updates"].values())
    files.extend(path for path in OUTPUT.rglob("*") if path.suffix in (".json", ".csv"))
    mixed = [path for path in DATA.glob("mixture*/seal.json")]
    files.extend(mixed)
    receipt = dict(action=action, selected=selected, weighted_anchor_fraction=fraction, development=records,
                   elapsed_seconds=perf_counter()-started, training_updates=updates,
                   training_protocol_sha256=sha_file(PROTOCOL), files=source_hashes(files))
    write_json(existing, receipt)
    status("development_complete", action=action, selected=selected, updates=updates,
           development_receipt_sha256=sha_file(existing))
    print(f"v14 development completed, {action}, {updates:,} training updates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    with exclusive(RUN):
        try:
            run(options.workers)
        except Exception as error:
            write_json(RUN/"failure.json", dict(type=type(error).__name__, message=str(error), trace=format_exc()))
            status("failed", detail=str(error))
            raise
