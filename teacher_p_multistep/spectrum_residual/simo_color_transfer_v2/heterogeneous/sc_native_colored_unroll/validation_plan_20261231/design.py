"""Build and check a prospective validation design, using only the standard library.

No data readers for vibration records, model imports, weights or inference.
Default mode compares bytes with the committed planning outputs.  --write only
writes the seven design tables and the JSON audit in this directory.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import NormalDist, stdev

HERE = Path(__file__).resolve().parent
B = HERE.parent
ETH = B / "eth_multi_sensor"
REVIEW = B / "research_review_20261231"
EB = B / "eb_calib"
DEST = HERE / "design"
PREFIX = "teacher_p_multistep/spectrum_residual/simo_color_transfer_v2/heterogeneous/" + B.name + "/"
SOURCES = {}


def check(value, detail):
    if not value:
        raise ValueError(detail)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def source(path):
    data = path.read_bytes()
    SOURCES[path.relative_to(B).as_posix()] = digest(data)
    return data


def read_json(path):
    return json.loads(source(path))


def read_csv(path):
    return list(csv.DictReader(io.StringIO(source(path).decode("utf-8-sig"))))


def encode(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def metadata(protocol):
    """Only the hashed, historical scoring metadata and the old review are used."""
    full = read_json(B / "FULL25K_SEAL.json")
    eb = read_json(EB / "EB_CALIB_SEAL.json")
    inv = read_json(EB / "results/invariants.json")
    eth = read_json(ETH / "ETH_MULTI_SENSOR_SEAL.json")
    rev = read_json(REVIEW / "results/audit.json")
    check(rev["evidence_commit"] == protocol["eth_release_commit"], "origin")
    for s in (full, eb, eth):
        check(s["strict_single_channel"] and not s["third_specimen_accessed"], "seal")
    check(inv["training"] == eth["training"] == eb["training"] == 0, "frozen evidence")
    check(eth["window"] == "exp20" and eth["stage"] == "B_complete", "window")
    check(digest(source(EB / "results/invariants.json")) ==
          eb["sha256"][PREFIX + "eb_calib/results/invariants.json"], "invariants")
    for record in inv["weights"].values():
        key = PREFIX + record["file"]
        check(record["step"] == 25000 and record["sha256"] == full["sha256"][key]
              == eb["sha256"][key] == eth["frozen_sha256"][key], "weight manifests")
    for name in ("results/schema_audit.json", "results/hit_segmentation.csv"):
        check(digest(source(ETH / name)) == eth["sha256"][name], name)
    for name in ("b2_margins.csv", "eth_gate3_tests.csv"):
        check(digest(source(REVIEW / "results" / name)) == rev["tables_sha256"][name], name)
    margins = read_csv(REVIEW / "results/b2_margins.csv")
    check(len(margins) == 6 and sum(r["passed"] == "True" for r in margins) == 2, "old gates")
    tests = read_json(ETH / "results/schema_audit.json")["tests"]
    hits = defaultdict(list)
    for row in read_csv(ETH / "results/hit_segmentation.csv"):
        hits[int(row["test"])].append(int(row["event"]))
    check(set(hits) == set(range(1, 33)) and len(tests) == 32, "ETH tests")
    cfg = protocol["locked"]["eth"]
    check(sorted(i for i in hits if len(hits[i]) == 9) == cfg["extra_tests"], "ninth hit")
    check(rev["prior_scored_tests"] == cfg["prior_scored_tests"], "prior exposure")
    layouts = defaultdict(list)
    for test in tests:
        i = test["test"]
        check(hits[i] == list(range(1, test["detected"] + 1)), "event order")
        check(test["detected"] in (8, 9), "event count")
        layouts[tuple(test["nodes"])].append((i, test["input_axis"]))
    check(len(layouts) == 16, "layout count")
    result = []
    omitted = set(cfg["prior_scored_tests"])
    for n, (nodes, group) in enumerate(sorted(layouts.items(), key=lambda x: min(x[1])), 1):
        check(len(group) == 2 and {a for _, a in group} == {"+x", "+y"}, "axes")
        seen = any(i in omitted for i, _ in group)
        for i, axis in sorted(group):
            result.append(dict(test=i, layout=f"L{n:02}", nodes=join(nodes), axis=axis,
                               hits=len(hits[i]), exact8=int(len(hits[i]) == 8),
                               ninth=int(len(hits[i]) == 9), prior_test=int(i in omitted),
                               prior_layout=int(seen)))
    check(len({r["test"] for r in result}) == 32, "duplicate test")
    check(sum(1-r["prior_layout"] for r in result) == 26, "omit-layout sensitivity")
    return result, inv["weights"], eth["counts"]["release"]


def join(events):
    return " ".join(map(str, events))


def nested(pool, small, large):
    """Each ordered contrast uses a smaller subset of the same larger fit."""
    for big in combinations(pool, large):
        for little in combinations(big, small):
            yield little, big


def rotations(spec):
    """Rows are local event IDs, not independent subjects or inferred results."""
    n, r, c, h = (spec[k] for k in ("n", "ref", "pool", "held"))
    s, b, tag = spec["small"], spec["large"], spec["id"]
    check(r+c+h == n and 0 < s < b <= c, tag)
    events = tuple(range(1, n+1))
    rows = []
    role_counts = [Counter(), Counter(), Counter()]
    small_sets, big_sets, edges = Counter(), Counter(), Counter()
    for reference in combinations(events, r):
        rest = tuple(i for i in events if i not in reference)
        for held in combinations(rest, h):
            pool = tuple(i for i in rest if i not in held)
            check(sorted(reference+pool+held) == list(events), "overlap")
            for counter, part in zip(role_counts, (reference, pool, held)):
                counter.update(part)
            pairs = list(nested(pool, s, b))
            check(len(pairs) == math.comb(c, b)*math.comb(b, s), "nested count")
            for little, big in pairs:
                check(set(little) < set(big) <= set(pool), "nesting")
                small_sets[little] += 1
                big_sets[big] += 1
                edges[little, big] += 1
            rows.append(dict(design=tag, split_id=f"{tag}-{len(rows)+1:03}",
                             ref_hits=join(reference), candidate_pool=join(pool),
                             held_hits=join(held) or "NA", K=s, raw_K=b,
                             nested_edges=len(pairs), valid_LOH=int(h>0)))
    check(len(rows) == math.comb(n, r)*math.comb(n-r, h), "coverage")
    check(len({(x["ref_hits"], x["held_hits"]) for x in rows}) == len(rows), "unique")
    for count, size in zip(role_counts, (r, c, h)):
        check(all(count[i]*n == len(rows)*size for i in events), "role imbalance")
    for count, total in ((small_sets, math.comb(n, s)), (big_sets, math.comb(n, b)),
                         (edges, math.comb(n, b)*math.comb(b, s))):
        check(len(count) == total and len(set(count.values())) == 1, "edge imbalance")
    edge_count = sum(edges.values())
    return rows, dict(design=tag, n=n, tests=spec["tests"], rotations_per_test=len(rows),
                      per_hit_reference=role_counts[0][1], per_hit_pool=role_counts[1][1],
                      per_hit_held=role_counts[2][1], edges_per_test=edge_count,
                      edges_per_condition_and_method=edge_count*spec["tests"],
                      unique_reference_sets=math.comb(n, r), unique_small=len(small_sets),
                      unique_large=len(big_sets), allowed_LOH=int(h>0))


def field_schedule(cfg):
    """Hypothetical effective-hit slots, not specimens, attempts or field data."""
    seed = cfg["schedule_seed"]
    check(cfg["schedule_kind"] == "hypothetical_development_slots_only", "pilot slots")
    check(cfg["preferred_roles"] == [8, 8, 4], "field allocation")
    rows = []
    for slot in range(1, cfg["pilot_new_development_structures"]+1):
        for layout in range(1, cfg["layouts_per_structure"]+1):
            for axis in range(1, cfg["axes_per_layout"]+1):
                def order(purpose, event):
                    key = f"{seed}|{slot}|{layout}|{axis}|{purpose}|{event}"
                    return digest(key.encode()), event

                roles = {}
                for block in range(4):
                    ids = range(5*block+1, 5*block+6)
                    shuffled = sorted(ids, key=lambda i: order("role", i))
                    labels = ["reference"]*2 + ["candidate"]*2 + ["held"]
                    roles.update(zip(shuffled, labels, strict=True))
                pool = [i for i, v in roles.items() if v == "candidate"]
                ranked = sorted(pool, key=lambda i: order("pool", i))
                check(len(ranked) == 8 and len(roles) == 20, "field slots")
                for event, role in sorted(roles.items()):
                    rows.append(dict(design="pilot_template_only", slot=slot, layout=layout,
                                     axis=axis, effective_event=event, block=(event-1)//5+1,
                                     role=role, fit_rank=ranked.index(event)+1 if event in pool else "NA"))
    return rows


def workload(planned):
    """Budget of distinct fits per block. Not a log of completed evaluation."""
    conf = planned["contrasts"]
    fresh = len(conf["fresh_noise_seeds"])
    core = len(conf["full_arms"])
    ext = len(conf["extended_arms"])
    # Columns are block, trials, scenarios, fits per trial and scenario,
    # LSFD gates, basis.  Counts exclude fixed-pole re-fits and unit tests.
    jobs = [
        ("V1_R4", 32, 1, math.comb(8, 4), 1, "all native four-hit references"),
        ("V1_C12", 32, fresh+2, core*(8+math.comb(8, 2)), 2, "14 arms, K=1 and 2"),
        ("V2_R3", 32, 1, math.comb(8, 3), 1, "native triplets for D341"),
        ("V2_C4", 32, fresh+2, math.comb(8, 4), 2, "Raw4 only"),
        ("V2_extra_R4", 4, 1, math.comb(9, 4), 1, "nine-hit reference sets"),
        ("V2_extra_C124", 4, fresh+2, ext*(9+math.comb(9, 2))+math.comb(9, 4),
         2, "eight arms K=1 and 2, Raw4"),
        ("V2_breadth", 32, (len(conf["conditions"])-1)*fresh,
         ext*(8+math.comb(8, 2))+math.comb(8, 4), 2, "other five settings, K=1 and 2, Raw4"),
        ("V3_PSD", 32, 1, 8*2*2, 2, "native singles B11 x two seeds x half and double PSD")
    ]
    return [dict(block=tag, tests=tests, exposures=cells, fits_per_test_exposure=per,
                 pLSCF=tests*cells*per, LSFD=tests*cells*per*gates, basis=basis)
            for tag, tests, cells, per, gates, basis in jobs]


def power_grid(spec):
    """Illustrative normal approximation with a known paired SD, not a power claim."""
    alpha = spec["alpha_one_sided"]
    normal = NormalDist()
    rows = []
    for power in spec["power"]:
        z = normal.inv_cdf(1-alpha)+normal.inv_cdf(power)
        for sd in spec["paired_sd_pp"]:
            for delta in spec["distances_to_boundary_pp"]:
                rows.append(dict(one_sided_alpha=alpha, power=power, sd_pp=sd,
                                 distance_to_boundary_pp=delta,
                                 independent_units=math.ceil((z*sd/delta)**2)))
    return rows


def planning_scale(layouts):
    """Estimate spread only for planning, on the older, shared-reference score table."""
    scores = read_csv(REVIEW / "results/eth_gate3_tests.csv")
    index = {(int(s["test"]), s["spectrum"], int(s["db"]), int(s["K"]), s["method"]):
             float(s["f1"]) for s in scores}
    check(len(scores) == len(index) == 3712, "old score universe")
    rows = []
    for spectrum, db, model_k, raw_k in (
            ("native", 0, 1, 1), ("HetColor", 5, 1, 2), ("HetColor", 5, 1, 4),
            ("HetColor", 5, 2, 4), ("HetColor", 5, 2, 8), ("Mx", 5, 1, 4)):
        for seed in (0, 1):
            dist = defaultdict(list)
            for row in layouts:
                t = row["test"]
                model = index[t, spectrum, db, model_k, f"B2-TimeOnly+EB+Protect-s{seed}"]
                raw = index[t, spectrum, db, raw_k, "Raw"]
                dist[row["layout"]].append(model-raw)
            check(len(dist) == 16 and all(len(v) == 2 for v in dist.values()), "layout")
            x = [sum(v)/2 for v in dist.values()]
            sd = stdev(x)
            rows.append(dict(reference="historical_overlap", spectrum=spectrum, db=db,
                             K=model_k, raw_K=raw_k, seed=seed, layouts=len(x),
                             old_mean_gap_pp=f"{sum(x)/len(x):.6f}",
                             old_layout_sd_pp=f"{sd:.6f}",
                             approximate_95_half_width_pp=f"{1.96*sd/math.sqrt(len(x)):.6f}"))
    return rows


def design():
    spec = read_json(HERE / "protocol.json")
    p = spec["planned"]
    scope = spec["scope"]
    check(scope["training"] == scope["model_calls"] == 0 and scope["third_specimen_sealed"]
          and not any(scope[k] for k in ("third_specimen_accessed", "auto_unseal", "auto_train")),
          "planning only")
    conf = p["contrasts"]
    check(len(set(conf["full_arms"])) == len(conf["full_arms"]) == 14, "arms")
    check(len(set(conf["extended_arms"])) == len(conf["extended_arms"]) == 8, "arms")
    check(set(conf["extended_arms"]) <= set(conf["full_arms"]), "subset")
    seeds = conf["fresh_noise_seeds"]
    check(len(set(seeds)) == len(seeds) == 4
          and spec["locked"]["eth"]["historical_noise_seed"] not in seeds, "noise draws")
    check(len({tuple(v) for v in conf["conditions"]})*2 == p["stats"]["screening_family_size"]
          == 12, "conditions")
    layouts, weights, previous_counts = metadata(spec)
    schedule, summary = [], []
    for rotation in p["rotations"]:
        check(rotation["tests"] == sum(t["hits"] >= rotation["n"] for t in layouts), "eligibility")
        rows, entry = rotations(rotation)
        schedule.extend(rows)
        summary.append(entry)
    check([r["rotations_per_test"] for r in summary] == [280, 70, 280, 630], "rotations")
    check(len(set(r["split_id"] for r in schedule)) == len(schedule) == 1260, "schedule")
    check(sum(r["ninth"] for r in layouts) == 4, "nine hits")
    work = workload(p)
    field = p["field"]
    check(sum(field["preferred_roles"]) == 20 and
          field["minimum_hits_for_8v8_plus_holdout"] == 8+8+1, "field design")
    tables = {"eth_layouts.csv": layouts, "eth_splits.csv": schedule,
              "split_counts.csv": summary, "workload.csv": work,
              "historical_spread.csv": planning_scale(layouts),
              "sample_size_scenarios.csv": power_grid(field),
              "field_roles.csv": field_schedule(field)}
    files = {name: encode(table) for name, table in tables.items()}
    result = dict(status="design_checked_no_study_run", historical_commit=spec["historical_commit"],
                  **scope, study_evidence_generated=False, raw_waveforms_read=0,
                  checkpoint_files_opened=0, weight_ids_from_historical_manifests=weights,
                  staged_rotations=len(schedule), tests=len(layouts), distinct_layouts=16,
                  role_intersections=0, nested_balance=True,
                  projected_ETH_calls_excluding_replay_fixed_poles_and_QTF={
                      key: sum(t[key] for t in work) for key in ("pLSCF", "LSFD")},
                  prior_ETH_release_calls={k: previous_counts[k] for k in ("pLSCF", "LSFD")},
                  projected_V1_fixed_pole_extra_LSFD=32*(2+len(seeds))*math.comb(8,4)*(3*4+6),
                  projected_field_pilot_valid_hits=(field["pilot_new_development_structures"]
                      *field["layouts_per_structure"]*field["axes_per_layout"]
                      *sum(field["preferred_roles"])),
                  sources_sha256=SOURCES, design_code_sha256=digest(Path(__file__).read_bytes()),
                  tables_sha256={k:digest(v) for k,v in files.items()})
    files["audit.json"] = (json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate planning tables only")
    args = parser.parse_args()
    files = design()
    if args.write:
        DEST.mkdir(exist_ok=True)
    for name, data in files.items():
        target = DEST / name
        if args.write:
            target.write_bytes(data)
        check(target.read_bytes() == data, "unexpected planning file: "+name)
    print("Design OK. No training, inference, waveform access or unsealing.")
    print(files["split_counts.csv"].decode().strip())
    print(json.loads(files["audit.json"])["projected_ETH_calls_excluding_replay_fixed_poles_and_QTF"])


if __name__ == "__main__":
    main()
