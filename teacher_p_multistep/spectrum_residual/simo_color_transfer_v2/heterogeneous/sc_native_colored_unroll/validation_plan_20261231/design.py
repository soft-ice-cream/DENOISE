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


def check_v1(spec, schedule):
    """Validate prospective role counts. No measured poles or scores are computed."""
    p, eth = spec["planned"], spec["locked"]["eth"]
    cfg, arms = p["v1"], p["contrasts"]["full_arms"]
    gate, decision = cfg["reference_gate"], cfg["decision"]
    short, long = gate["primary"], gate["sensitivity"]
    check(cfg["design"] == "D431" and cfg["K1_methods_from"] == "contrasts.full_arms"
          and cfg["K2_methods"] == ["Raw"] and cfg["per_test_K2_combinations"] == 28,
          "V1 has only one double-hit arm")
    check(spec["schema"] == 2 and gate["name"] == "Gate V1.0" and gate["before_new_method_comparisons"]
          and gate["reference_gate"] == spec["locked"]["primary_gate"] == 3
          and not gate["silent_drop"], "reference gate")
    check((short["n"], short["window"]) == (eth["points"], eth["window"]) == (2048, "exp20")
          and (long["n"], long["window"], long["alpha"]) == (8192, "rect", 0)
          and long["same_ref_hits"] and long["independent_of_fit_and_held"]
          and not long["use_for_inference"], "short and long R4")
    check(gate["center_hz"] == eth["reference_centers_hz"] == [1.7, 2.58, 4.17, 6.3]
          and gate["pair_tolerance_hz"] == eth["match_bins"]*eth["sample_rate_hz"]/short["n"],
          "four reference centers or pairing tolerance")
    refs = Counter(r["ref_hits"] for r in schedule if r["design"] == "D431")
    check(len(refs) == gate["subsets_per_test"] == 70 and set(refs.values()) == {4}
          and sum(refs.values()) == gate["main_folds_per_test"] == 280
          and all(len(key.split()) == gate["reference_hits"] == 4 for key in refs),
          "all four held-hit choices must remain for every reference")
    total = len(refs)*gate["tests"]
    check(total == gate["subsets"] == 2240 and total*len(gate["center_hz"]) ==
          gate["main_mode_opportunities_per_reference_type"] == 8960
          and "complete4_short" in gate["parallel_sensitivity"], "Gate V1.0 denominators")
    first = p["contrasts"]["screening_primary"]
    check((first["arm"], first["K"], first["baseline"], first["base_K"]) ==
          ("B11.s0", 1, "Raw", 2) and first["strict_both"] and
          first["endpoints"] == ["lower_delta_F1_pp>0", "upper_delta_LOH_abs<0"],
          "engineering comparison")
    second = [(x["baseline"], x["K"]) for x in decision["tier2"]]
    labels = p["contrasts"]["labels"]
    check([labels[row["baseline"]] for row in decision["tier2"]] ==
          [row["label"] for row in decision["tier2"]]
          and labels[first["arm"]] == "B2-s0+EB+P"
          and decision["tier1_signal"] == "signed_difference_in_LOH_errors"
          and decision["if_tier1_pass_and_W_EBP_CI_includes_zero"] ==
          "protected_pipeline_engineering_gain_only", "method labels and claim boundary")
    check(second == [("W-EBP", 1), ("Wsingle", 1), ("SC-Tune.s0", 1)]
          and all(m in arms for m, _ in second)
          and decision["arm"] == first["arm"] and decision["K"] == first["K"]
          and decision["table"] == "primary.csv" and decision["matrix"] == "decision.json"
          and decision["learning_gain_requires"] == ["tier1_pass", "lower_delta_F1_pp_vs_W-EBP>0"]
          and decision["ci_level"] == .95 and p["stats"]["primary_unit"] == "layout16"
          and p["stats"]["ci_quantiles"] == [.025, .975], "paired method increments")
    return dict(name=gate["name"], status="planned_only", reference_pairs=total,
                references={short["id"]: total, long["id"]: total},
                center_checks_per_type=total*4, main_folds_per_test=sum(refs.values()),
                all_folds=gate["tests"]*sum(refs.values()), actual_scores_computed=False,
                sensitivity=gate["parallel_sensitivity"], tier2_baselines=[m for m, _ in second])


def check_background(spec):
    """Audit Stage A metadata only, including the previous-event tail_db convention."""
    p, eth = spec["planned"], spec["locked"]["eth"]
    cfg = p["v3_counterfactuals"]
    a, b = cfg["A"], cfg["B"]
    metadata = read_json(ETH / "results/schema_audit.json")
    tests = {x["test"]: x for x in metadata["tests"]}
    bands = metadata["noise"]["modal_bands_hz"]
    peaks = [x for test in tests.values() for x in test["quiet"]["peak_hz"]]
    near = sum(any(lo <= x <= hi for lo, hi in bands) for x in peaks)
    check(len(peaks) == cfg["pretrigger_rows"] == 192 and near ==
          metadata["noise"]["peaks_near_response"] == cfg["near_modal_peaks"] == 138
          and not cfg["cause_established"], "Stage A spectral overlap")
    check(cfg["K"] == 1 and cfg["input"] == "native" and cfg["reference"] == "R4_short"
          and not cfg["repeat_inference_per_split"] and cfg["reuse_v1_fit"] == ["Raw"]
          and cfg["arms"] == ["Raw", "Wsingle", "W-EBP", "B01.s0", "B11.s0", "SC-Tune.s0"]
          and set(cfg["arms"]) <= set(p["contrasts"]["full_arms"])
          and cfg["gamma_on"] == ["W-EBP", "B11.s0"] and cfg["gamma_other"] is None,
          "V3 native single-hit arms")
    left, right = a["window_relative_to_t0_half_open"]
    check((left, right) == (-532, -20) and right-left == a["sample_count"] == 512
          and a["seconds"] == (right-left)/eth["sample_rate_hz"] == 5.12
          and (a["window"], a["nperseg"], a["noverlap"]) == ("hann", 256, 128)
          and a["event_range_inclusive"] == [2, 8] and a["disallow_long_reference"]
          and a["strata_db"] == ["< -3", "[-3,3]", "> +3"] and a["stratification_only"]
          and a["tail_db_source"] == "hit_segmentation.csv previous event m-1 of same test",
          "causal pre-hit window and stratification")
    rows = read_csv(ETH / "results/hit_segmentation.csv")
    events = {(int(r["test"]), int(r["event"])): r for r in rows}
    check(len(events) == len(rows) == 260 and metadata["sample_index_base"] == 0, "event IDs")
    strata = Counter()
    gaps, overlaps, headroom = [], [], []
    for i, test in tests.items():
        for m in range(1, 9):
            r = events[i, m]
            t0 = int(r["t0"])
            end = int(events[i, m+1]["t0"])-4 if (i, m+1) in events else test["n"]
            headroom.append(end-((t0-4)+8192))
            check(t0 >= 4 and headroom[-1] >= 0, "8192-sample reference crosses event")
            if m == 1:
                continue
            prev = events[i, m-1]
            check(int(prev["t0"])+int(prev["next_samples"]) == t0, "previous event")
            db = float(prev["tail_db"])
            check(math.isfinite(db), "Stage A tail_db")
            strata["low" if db < -3 else "high" if db > 3 else "middle"] += 1
            start, stop = t0+left, t0+right
            previous_start = int(prev["t0"])-4
            gaps.append(start-(previous_start+2048))
            overlaps.append(max(0, min(stop, previous_start+8192)-start))
            check(gaps[-1] >= 0 and 0 <= start < stop < t0-4, "short reference overlap")
    check(sum(strata.values()) == 224 and set(strata) == {"low", "middle", "high"},
          "all causal-window events retained")
    check(b["diagnostic_only"] and not b["deployable"] and b["event_range_inclusive"] == [1, 8]
          and b["units"] == "linear_power" and b["outside"] == "unchanged",
          "flat floor is diagnostic only")

    def bins(band):
        lo, hi = band
        return [k for k in range(eth["points"]//2+1)
                if lo <= k*eth["sample_rate_hz"]/eth["points"] <= hi]

    high, low = bins(b["median_band_hz_inclusive"]), bins(b["replace_band_hz_inclusive"])
    check(high == list(range(410, 922)) and low == list(range(17, 205)), "V3 flat-band bins")
    return dict(stage_A_peak_proximity=[near, len(peaks)], stage_A_is_causal_proof=False,
                min_8192_margin_samples=min(headroom), A_events=len(gaps),
                A_strata_by_previous_tail_db=dict(strata), A_min_short_gap_samples=min(gaps),
                A_previous_long_overlap_events=sum(n > 0 for n in overlaps),
                A_max_previous_long_overlap_samples=max(overlaps), A_score_reference="R4_short",
                B_events=len(tests)*8, B_median_bins=[high[0], high[-1]],
                B_replacement_bins=[low[0], low[-1]], B_deployable=False)


def workload(planned):
    """Incremental ETH fits. Conditional estimates never schedule a method or condition."""
    conf, v1, v2, cf = (planned[k] for k in ("contrasts", "v1", "v2", "v3_counterfactuals"))
    fresh, core = len(conf["fresh_noise_seeds"]), len(conf["full_arms"])
    ext, cells = len(conf["extended_arms"]), v1["exposures"]
    breadth = v2["breadth"]
    held = "conditional_on_V1_review"
    check(cells == fresh+2 == 6 and v1["K2_methods"] == ["Raw"], "V1 exposure budget")
    check(v2["status"] == breadth["status"] == v2["core_K2"]["status"] == held
          and not v2["default_run"] and not breadth["budget_locked"]
          and breadth["selected_methods"] is None and breadth["selected_conditions"] is None
          and len(conf["conditions"])-1 == breadth["additional_conditions"] == 5
          and v2["core_K2"]["reuse"] == ["Raw"] and "Raw" in conf["extended_arms"],
          "V2 requires manual V1 review")
    tests = v1["reference_gate"]["tests"]
    pairs = math.comb(8, 2)
    check(tests*cells*pairs == v2["core_K2"]["pLSCF_per_method_all_core"], "K2 unit cost")
    methods = len(set(cf["arms"])-set(cf["reuse_v1_fit"]))
    scalar = set(planned["sensitivity_psd_multipliers"])-{0, 1}
    check(scalar == {.5, 2}, "V3 scalar pressure")
    rows = []

    def add(block, status, n, exposures, fits, gates, basis):
        count = n*exposures*fits
        rows.append(dict(block=block, status=status, tests=n, exposures=exposures,
                         fits_per_test_exposure=fits, pLSCF=count, LSFD=count*gates, basis=basis))

    # Gate V1.0 uses the same A in both references. Results are reused over four H choices.
    for key in ("primary", "sensitivity"):
        gate = v1["reference_gate"]
        ref = gate[key]
        add("V1_"+ref["id"], "planned_V1", tests, 1, math.comb(8, gate["reference_hits"]),
            1, f"Gate V1.0 native R4 N={ref['n']} {ref['window']} gate=3")
    add("V1_K1", "planned_V1", tests, cells, core*8, 2, "K=1 all 14 arms")
    add("V1_K2_Raw", "planned_V1", tests, cells, pairs, 2, "K=2 Raw only")
    add("V2_R3", held, tests, 1, math.comb(8, 3), 1, "native triplets for D341")
    add("V2_C4", held, tests, cells, math.comb(8, 4), 2, "Raw4 only")
    add("V2_core_K2", held, tests, cells, (ext-1)*pairs, 2,
        "7 non-Raw K=2 arms on core exposures only (5376 per approved arm)")
    add("V2_extra_R4", held, 4, 1, math.comb(9, 4), 1, "nine-hit references")
    add("V2_extra_C124", held, 4, cells, ext*(9+math.comb(9, 2))+math.comb(9, 4), 2,
        "nine-hit scenario: 8 arms K=1 and 2 plus Raw4")
    add("V2_breadth", held, tests, breadth["additional_conditions"]*fresh,
        ext*(8+pairs)+math.comb(8, 4), 2, "5 extra conditions with illustrative 8 arms plus Raw4")
    check(rows[-1]["pLSCF"] == breadth["candidate_pLSCF"], "V2 breadth scenario")
    add("V3_PSD", "later_V3", tests, 1, 8*2*len(scalar), 2,
        "native K=1 B11 two seeds x 0.5 and 2 (0 and 1 reuse cached fits)")
    for key, label in (("A", "causal pre-hit tail"), ("B", "flat diagnostic only")):
        first, last = cf[key]["event_range_inclusive"]
        add("V3_"+key, "later_V3", tests, 1, (last-first+1)*methods, 2,
            f"{label} hits {first}..{last} K=1 five new fits plus cached Raw")
    return rows


def budgets(planned, rows):
    def total(status=None):
        return {name: sum(r[name] for r in rows if status is None or r["status"] == status)
                for name in ("pLSCF", "LSFD")}

    gate = planned["v1"]["reference_gate"]
    fixed = gate["fixed_poles"]
    check(fixed["single"] == ["Raw", "B11.s0", "B11.s1"] and fixed["double"] == ["Raw"]
          and not fixed["score_as_detection"], "fixed roots diagnostic")
    fixed_each = gate["subsets"] * planned["v1"]["exposures"] * (
        4*len(fixed["single"])+math.comb(4, 2)*len(fixed["double"]))
    by_ref = {gate[k]["id"]: fixed_each for k in ("primary", "sensitivity")}
    v1 = total("planned_V1")
    for prefix, expected in (("V1_", planned["v1"]["pLSCF"]),
                             ("V3_", planned["v3_counterfactuals"]["incremental_pLSCF"])):
        actual = {r["block"]: r["pLSCF"] for r in rows if r["block"].startswith(prefix)}
        check(dict(actual, total=sum(actual.values())) == expected, prefix+"protocol estimates")
    check(v1 == {"pLSCF": 31360, "LSFD": 58240}, "V1 workload")
    check(total("later_V3") == {"pLSCF": 3424, "LSFD": 6848}, "V3 workload")
    return dict(V1=v1, V2_conditional_scenario=total("conditional_on_V1_review"),
                V2_default_pLSCF=0, V2_budget_locked=False, V3_later=total("later_V3"),
                V1_fixed_pole_extra_LSFD_by_reference=by_ref,
                all_rows_scenario_not_default=total())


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
    gate_v1 = check_v1(spec, schedule)
    background = check_background(spec)
    work = workload(p)
    costs = budgets(p, work)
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
                  gate_V1_0=gate_v1, V3_design_metadata=background,
                  projected_ETH_calls_excluding_replay_fixed_poles_and_QTF=costs,
                  prior_ETH_release_calls={k: previous_counts[k] for k in ("pLSCF", "LSFD")},
                  projected_V1_fixed_pole_extra_LSFD=sum(
                      costs["V1_fixed_pole_extra_LSFD_by_reference"].values()),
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
        if args.write and (not target.exists() or target.read_bytes() != data):
            target.write_bytes(data)
        check(target.read_bytes() == data, "unexpected planning file: "+name)
    print("Design OK. No training, inference, waveform access or unsealing.")
    print(files["split_counts.csv"].decode().strip())
    print(json.loads(files["audit.json"])["projected_ETH_calls_excluding_replay_fixed_poles_and_QTF"])


if __name__ == "__main__":
    main()
