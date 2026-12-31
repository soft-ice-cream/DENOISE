"""Read-only protocol and allocation tests. No waveform files or inference."""
import csv
import hashlib
import itertools
import json
import math
import unittest
from collections import Counter, defaultdict
from statistics import mean

import design as d


def table(name):
    with (d.HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def hits(row, name):
    return frozenset(int(i) for i in row[name].split()) if row[name] != "NA" else frozenset()


class AllocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = json.loads((d.HERE / "protocol.json").read_bytes())
        cls.t = table("design/eth_layouts.csv")
        cls.s = table("design/eth_splits.csv")
        cls.by_design = defaultdict(list)
        for row in cls.s:
            cls.by_design[row["design"]].append(row)

    def test_boundaries(self):
        p = self.p
        self.assertEqual(p["scope"], dict(this_delivery="design_only", training=0, model_calls=0,
                         third_specimen_sealed=True, third_specimen_accessed=False,
                         auto_unseal=False, auto_train=False))
        self.assertFalse(p["planned"]["proposed_tolerances"]["engineering_approval"])
        self.assertEqual(p["candidate"]["checkpoint"], "step25000-ema")
        self.assertEqual(p["candidate"]["endpoint"], "outZ")
        self.assertEqual(p["locked"]["primary_gate"], 3)
        self.assertEqual(p["locked"]["qtf"]["spectra"], ["W", "Mx", "X"])
        self.assertEqual(p["locked"]["qtf"]["separate_appendix"], ["R"])
        self.assertEqual(p["locked"]["eth"]["window"], "exp20")
        self.assertEqual(p["planned"]["contrasts"]["screening_primary"], dict(
            design="D431", arm="B11.s0", K=1, baseline="Raw", base_K=2, db=5,
            spectrum="HetColor", repeats="fresh4",
            endpoints=["lower_delta_F1_pp>0", "upper_delta_LOH_abs<0"], strict_both=True))
        self.assertEqual(len(p["locked"]["q_guard"]["conditions"]) *
                         len(p["locked"]["q_guard"]["spectra"]) *
                         len(p["locked"]["q_guard"]["limits"]), 40)

    def test_planning_bytes(self):
        expected = d.design()
        self.assertEqual(len(expected), 8)
        self.assertEqual(set(expected), {f.name for f in d.DEST.iterdir() if f.is_file()})
        for key, value in expected.items():
            self.assertEqual((d.DEST / key).read_bytes(), value, key)

    def test_eligible_groups(self):
        self.assertEqual([int(r["test"]) for r in self.t if int(r["ninth"])], [4, 29, 30, 31])
        self.assertEqual([int(r["test"]) for r in self.t if int(r["prior_test"])], [9, 15, 26])
        self.assertEqual(sum(int(r["exact8"]) for r in self.t), 28)
        self.assertEqual(len({r["layout"] for r in self.t if not int(r["prior_layout"])}), 13)
        self.assertEqual(sum(int(r["hits"]) for r in self.t), 260)
        groups = defaultdict(list)
        for r in self.t:
            groups[r["layout"]].append((r["nodes"], r["axis"]))
        self.assertEqual(len(groups), 16)
        for g in groups.values():
            self.assertEqual(len(set(x[0] for x in g)), 1)
            self.assertCountEqual([x[1] for x in g], ["+x", "+y"])

    def test_exhaustive_partitions(self):
        self.assertEqual(len(self.s), 1260)
        self.assertEqual(len({r["split_id"] for r in self.s}), 1260)
        spec = {"D431": (4, 3, 1, 280), "D440": (4, 4, 0, 70),
                "D341": (3, 4, 1, 280), "D441": (4, 4, 1, 630)}
        self.assertEqual(set(self.by_design), set(spec))
        for name, (nr, nc, nh, total) in spec.items():
            rows = self.by_design[name]
            self.assertEqual(len(rows), total)
            domain = set(range(1, nr+nc+nh+1))
            partitions = set()
            for row in rows:
                a, c, h = (hits(row, f) for f in ("ref_hits", "candidate_pool", "held_hits"))
                self.assertEqual((len(a), len(c), len(h)), (nr, nc, nh))
                self.assertEqual(a | c | h, domain)
                self.assertFalse(a & c or a & h or c & h)
                self.assertEqual(bool(int(row["valid_LOH"])), bool(h))
                partitions.add((a, c, h))
            self.assertEqual(len(partitions), total)

    def test_nested_and_balanced(self):
        for name, rows in self.by_design.items():
            edge_counts = Counter()
            role_counts = defaultdict(Counter)
            for row in rows:
                for col in ("ref_hits", "candidate_pool", "held_hits"):
                    role_counts[col].update(hits(row, col))
                pool = sorted(hits(row, "candidate_pool"))
                k, k_raw = (1, 2) if name == "D431" else (2, 4)
                pairs = list(d.nested(pool, k, k_raw))
                self.assertEqual(len(set(pairs)), 6)
                self.assertEqual(int(row["nested_edges"]), len(pairs))
                self.assertTrue(all(set(i) < set(j) <= set(pool) for i, j in pairs))
                edge_counts.update(pairs)
                if name != "D431":
                    self.assertEqual(len(list(d.nested(pool, 1, 4))), 4)
            for role in role_counts.values():
                self.assertLessEqual(len(set(role.values())), 1)
            self.assertEqual(len(set(edge_counts.values())), 1)
            if name == "D431":
                self.assertEqual([role_counts[k][1] for k in role_counts], [140, 105, 35])
                self.assertEqual(set(edge_counts.values()), {30})
                self.assertEqual(sum(edge_counts.values())*32*4, 215040)

    def test_overlap_negative_control(self):
        refs = {hits(r, "ref_hits") for r in self.by_design["D431"]}
        for row in self.by_design["D431"]:
            a = hits(row, "ref_hits")
            h = hits(row, "held_hits")
            for little, big in d.nested(sorted(hits(row, "candidate_pool")), 1, 2):
                for swap in (set(little), set(big)-set(little), set(big)):
                    changed = {(a-set(out)) | swap for out in itertools.combinations(a, len(swap))}
                    self.assertTrue(changed <= refs)
                    self.assertEqual(len(changed), 4 if len(swap) == 1 else 6)
                    self.assertTrue(all(t.isdisjoint(h) and len(t) == 4 for t in changed))

    def test_invalid_roles_are_rejected(self):
        v = self.p["planned"]["rotations"][0]
        for change in (dict(ref=5), dict(held=2), dict(small=2), dict(large=4)):
            with self.assertRaises(ValueError):
                d.rotations({**v, **change})

    def test_balanced_pilot(self):
        pilot = table("design/field_roles.csv")
        self.assertEqual(len(pilot), 480)
        groups = defaultdict(list)
        for r in pilot:
            self.assertEqual(r["design"], "pilot_template_only")
            groups[r["slot"], r["layout"], r["axis"]].append(r)
        self.assertEqual(len(groups), 24)
        for rows in groups.values():
            self.assertEqual([int(r["effective_event"]) for r in rows], list(range(1, 21)))
            for start in range(0, 20, 5):
                segment = rows[start:start+5]
                self.assertEqual(Counter(r["role"] for r in segment),
                                 Counter(reference=2, candidate=2, held=1))
            ranks = sorted(int(r["fit_rank"]) for r in rows if r["role"] == "candidate")
            self.assertEqual(ranks, list(range(1, 9)))
            self.assertTrue(all(r["fit_rank"] == "NA" for r in rows if r["role"] != "candidate"))

    def test_cost_and_power_examples(self):
        work = table("design/workload.csv")
        for r in work:
            self.assertEqual(int(r["tests"])*int(r["exposures"])*int(r["fits_per_test_exposure"]),
                             int(r["pLSCF"]))
        self.assertEqual(sum(int(r["pLSCF"]) for r in work[:2]), 99008)
        self.assertEqual(sum(int(r["pLSCF"]) for r in work), 356552)
        self.assertEqual(sum(int(r["LSFD"]) for r in work), 708568)
        audit = json.loads((d.DEST / "audit.json").read_bytes())
        self.assertEqual(audit["projected_V1_fixed_pole_extra_LSFD"], 241920)
        grid = table("design/sample_size_scenarios.csv")
        self.assertEqual(len(grid), 18)
        self.assertEqual([int(r["independent_units"]) for r in grid if float(r["power"]) == .9],
                         [43, 11, 3, 169, 43, 11, 379, 95, 24])

    def test_accounting_examples(self):
        # Synthetic arithmetic only. Joint hits, rejected links, unmatched proposals.
        nr, npred, links, j = 8, 9, 7, 6
        rejected, u = links-j, npred-links
        self.assertEqual(npred, j+rejected+u)
        self.assertAlmostEqual(200*j/(nr+npred), 70.58823529411765)
        # The relative risk is a ratio of means, not a mean of per-row ratios.
        x, y = [.1, .5], [.1, .4]
        self.assertAlmostEqual(100*(mean(x)/mean(y)-1), 20)
        self.assertNotAlmostEqual(mean(a/b for a, b in zip(x, y)), mean(x)/mean(y))
        # Common support, set-composition effects, circular wrap and singular cases.
        a, b = {1: 2, 2: 4, 3: 40}, {1: 6, 2: 2, 4: 5}
        c = a.keys() & b.keys()
        ac, bc = [mean(m[i] for i in c) for m in (a, b)]
        ma, mb = mean(a.values()), mean(b.values())
        self.assertAlmostEqual((ac-bc)+(ma-ac)-(mb-bc), ma-mb)
        self.assertEqual(abs((179-(-179)+180) % 360-180), 2)
        self.assertTrue(math.isclose(math.log(10)/20.48, .11243091274, abs_tol=1e-10))

    def test_inventory_and_checksum(self):
        matrix = table("EXPERIMENTS.csv")
        self.assertEqual(len(matrix), 27)
        self.assertEqual(len(set(r["编号"] for r in matrix)), 27)
        self.assertEqual(len([r for r in matrix if r["优先级"] == "首轮"]), 10)
        self.assertTrue(all(None not in r and all(r.values()) for r in matrix))
        self.assertEqual(matrix[-1]["状态"], "继续封存")
        manifest = d.HERE / "SHA256SUMS.txt"
        entries = manifest.read_text(encoding="utf-8").splitlines()
        items = [r.split("  ", 1) for r in entries]
        self.assertEqual(len(items), len(dict(items)))
        files = [*d.HERE.glob("*.md"), *d.HERE.glob("*.py"), d.HERE / "EXPERIMENTS.csv",
                 d.HERE / "protocol.json", *d.DEST.glob("*.csv"), d.DEST / "audit.json"]
        self.assertCountEqual([f.relative_to(d.HERE).as_posix() for f in files],
                              [p for _, p in items])
        for expected, name in items:
            self.assertEqual(hashlib.sha256((d.HERE / name).read_bytes()).hexdigest(),
                             expected, name)


if __name__ == "__main__":
    unittest.main()
