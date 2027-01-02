"""Independent static checks. Run with python -B -m unittest -v test_design."""
import itertools
import unittest
from collections import Counter

import design as d


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.p = d.read(d.HERE / 'protocol.json')

    def test_offline_roundtrip(self):
        a = d.run()
        self.assertEqual([a[k] for k in ('training', 'pLSCF', 'LSFD', 'model_calls')], [0] * 4)
        self.assertIs(a['third_specimen_accessed'], False)
        self.assertEqual(len(d.read(d.DESIGN / 'source_locks.json')), 15)

    def test_edges_from_permutations(self):
        def key(seq):
            return tuple(sorted(seq))
        unique = {(key(s[:4]), s[4], key(s[4:6]), key(s[4:7]), s[7])
                  for s in itertools.permutations(range(1, 9))}
        self.assertEqual(len(unique), 1680)
        self.assertEqual({(a, c, h) for a, _, _, c, h in unique}, set(d.roles()))
        for i, (n, k) in enumerate([(70, 24), (8, 210), (28, 60), (56, 30), (8, 210)]):
            c = Counter(row[i] for row in unique)
            self.assertEqual((len(c), set(c.values())), (n, {k}))

    def test_reject_duplicates_or_overlap(self):
        folds = d.roles()
        with self.assertRaisesRegex(ValueError, 'uniqueness'):
            d.check_edges([folds[-1]] + folds[1:])
        a, c, _ = folds[0]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            d.check_edges([(a, c, c[0])] + folds[1:])

    def test_preselected_cases_and_strata(self):
        force = d.csv_rows(d.DESIGN / 'force_key.csv')
        for axis in ('+x', '+y'):
            self.assertEqual(Counter(r['stratum'] for r in force if r['axis'] == axis),
                             {'low': 32, 'mid': 64, 'high': 32})
        cases = d.csv_rows(d.DESIGN / 'cases.csv')
        self.assertEqual([(int(r['test']), int(r['single'])) for r in cases],
                         [(27, 2), (3, 1), (25, 1), (30, 1), (20, 3), (10, 2)])
        for r in cases:
            a = tuple(map(int, r['ref_hits'].split()))
            c = tuple(sorted(int(r[k]) for k in ('single', 'added', 'unused')))
            self.assertEqual(d.roles()[int(r['split'].split('-')[1])-1], (a, c, int(r['held'])))
        force[0]['peak_as_recorded'] = 'nan'
        with self.assertRaisesRegex(ValueError, 'force'):
            d.force_plan(force, self.p)

    def test_line_exposure_grid(self):
        pars = d.csv_rows(d.DESIGN / 'parents.csv')
        self.assertEqual(Counter((r['kind'], r['n_true']) for r in pars),
                         {x: 8 for x in itertools.product(['isolated', 'near'], ['6', '10'])})
        cells = d.csv_rows(d.DESIGN / 'line_grid.csv')
        fs = {r['parent']: float(r['f_star']) for r in pars}
        self.assertEqual(len(cells), 864)
        for par, f in fs.items():
            grid = {(float(r['line_hz']) - f, int(r['level_db']))
                    for r in cells if r['parent'] == par}
            self.assertEqual(len(grid), 27)
            self.assertEqual({(round(o, 8), l) for o, l in grid},
                             set(itertools.product([-16, -8, -4, -2, 0, 2, 4, 8, 16], [-6, 0, 6])))
        pars[0]['f_star'] = '180'
        with self.assertRaisesRegex(ValueError, 'clipping'):
            d.lines(pars, self.p)

    def test_budget(self):
        rows = d.csv_rows(d.DESIGN / 'workload.csv')
        sums = Counter()
        for row in rows:
            n = int(row['pLSCF'])
            sums[row['step']] += n
            self.assertEqual([int(row[k]) for k in ('LSFD_gate3', 'LSFD_gate4', 'LSFD_total')],
                             [n, n, n * 2])
        self.assertEqual(dict(sums), dict(E1a=3840, E1b=6144, E2=36, E3=12352,
                                         E4a=1920, E4b=0, E5a=0, E5b=8960))
        self.assertEqual(sum(int(x['pLSCF']) for x in rows if x['status']=='proposed'), 31332)
        self.assertEqual(sum(sums.values()), 33252)
        e = self.p['E4']
        blocks = e['parents'] * e['drives'] * e['hits']
        self.assertEqual(e['status'], 'WAIT_DATA')
        self.assertEqual(blocks * e['windows_per_hit'], 5120)
        self.assertEqual((5120 + 2 * blocks - 16) * e['N'] / e['fs_hz'], 1788)

    def test_forbid_extra_methods(self):
        for k, tag, new in [('E5', 'other_K3_methods', ['B11.s0']), ('E1', 'K', 2)]:
            p = d.read(d.HERE / 'protocol.json')
            p[k][tag] = new
            with self.assertRaises(ValueError):
                d.workload(p, d.check_edges(d.roles()), 6, 32, 864)


if __name__ == '__main__':
    unittest.main()
