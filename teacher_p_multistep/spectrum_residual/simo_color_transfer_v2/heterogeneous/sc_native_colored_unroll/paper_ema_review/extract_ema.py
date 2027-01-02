"""Read four sealed CSVs only. Recreate the paper supplements without refitting anything."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "validation_runs"
FROZEN = {
    'primary': ('v5c_closeout_20270101/fig1_primary.csv',
                'fdae5a1d15d93727da45403960d1f9add052d4f8af3bafde7d87141605fb5449'),
    'sim': ('v5c_closeout_20270101/fig1_simultaneous.csv',
            'a14c68ce15f08be3cc250efed1f0503314e75655e59de0669382e337b5c5f19f'),
    'transition': ('v01_d38d028d_20261231/results/transitions.csv',
                   'cfad3c785b1d23b6feaf7507c47b6c2aac17097ea7becf9542add99c28080254'),
    'repeat': ('v01_d38d028d_20261231/results/recovery_summary.csv',
               '415ba5b6fb6c98da89d61787395f96de9f9dd9816904864a44afbe5c58ce0a3a'),
}


def load(key):
    path, digest = FROZEN[key]
    data = (SRC / path).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != digest:
        # Some historical CSV writers used CRLF, including on Linux.
        original = (SRC / path).read_bytes()
        if hashlib.sha256(original).hexdigest() != digest:
            raise ValueError(f'Archive digest mismatch for {path}')
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def check(x, y, delta, lo, hi):
    x, y, delta, lo, hi = map(float, (x, y, delta, lo, hi))
    if not (math.isclose(x-y, delta, abs_tol=1e-9) and lo <= hi and
            all(map(math.isfinite, (x, y, delta, lo, hi)))):
        raise ValueError((x, y, delta, lo, hi))


def paired_tables():
    sim = {(r['condition'], r['metric']): r for r in load('sim')}
    assert set(sim) == {(c, m) for c in ('W5', 'H10') for m in ('f1', 'loh')}
    groups = {'f1': 'pp', 'loh': 'relative', 'J': 'count', 'U': 'count',
              'rejected': 'count', 'df_hz_Chit': 'Hz', 'dz_pp_Chit': 'pp',
              'mac_Cpair': 'MAC', 'mac_Chit': 'MAC', 'phase_common': 'degrees',
              'amp_common': 'dB'}
    rows = []
    for r in load('primary'):
        c, b = r['condition'], r['baseline']
        assert (r['candidate'], r['gate'], r['reference'], r['n_layouts']) == (
            'B11.s0', '3', 'R4_short', '16')
        for k, unit in groups.items():
            x, y, d, lo, hi = [r[k + '_' + j] for j in ('candidate','baseline','delta','lo','hi')]
            scope = 'pointwise'
            if b == 'Raw2' and (c, k) in sim:
                s = sim[c, k]
                assert s['baseline'] == b and abs(float(s['delta'])-float(d)) < 1e-10
                lo, hi, scope = s['sim_lo'], s['sim_hi'], 'simultaneous_4'
            check(x, y, d, lo, hi)
            rows.append(dict(condition=c, reference=r['reference'], gate=3, candidate='B11.s0',
                             baseline=b, metric=k, candidate_value=x, baseline_value=y,
                             value_unit='%' if k == 'f1' else unit, delta=d, delta_unit=unit,
                             lo95=lo, hi95=hi, interval=scope, n_layouts=16,
                             Cpair=r['Cpair'], Chit=r['Chit'], common_ratios=r['common_ratios']))
    assert len({(r['condition'], r['baseline'], r['metric']) for r in rows}) == len(rows) == 132
    return sorted(rows, key=lambda r: (('H5','W5','H10').index(r['condition']), r['baseline']))


def by_mode():
    rows = []
    for r in load('transition'):
        if (r['gate'], r['arm']) != ('3','B11.s0'):
            continue
        if r['input'] != 'fresh4_mean' and not (r['input']=='native' and r['base']=='Raw'):
            continue
        if r['base'] not in ('Raw','Raw2','Wsingle','W-EBP','SC-Tune.s0'):
            continue
        # First digit is candidate, second is comparator. 0 absent, 1 rejected, 2 hit.
        t = [[int(r[f't{i}{j}']) for j in range(3)] for i in range(3)]
        n = int(r['ref_instances'])
        a, b = [sum(v) for v in t], [sum(v) for v in zip(*t)]
        assert sum(a) == sum(b) == n > 0
        assert a[2]-b[2] == t[2][0]+t[2][1]-t[0][2]-t[1][2]
        condition = 'H5' if r['input']=='fresh4_mean' else 'native'
        rows.append(dict(condition=condition, reference=r['reference'], gate=3, candidate='B11.s0',
                         baseline='Raw1' if r['base']=='Raw' else r['base'], center_Hz=r['center'],
                         repeated_opportunities=n, candidate_missed=a[0], candidate_reject=a[1],
                         candidate_hit=a[2], baseline_missed=b[0], baseline_reject=b[1],
                         baseline_hit=b[2], both_hit=t[2][2], candidate_hit_pct=100*a[2]/n,
                         baseline_hit_pct=100*b[2]/n, delta_pp=100*(a[2]-b[2])/n,
                         net_hits=a[2]-b[2]))
    assert len({(r['condition'], r['reference'], r['baseline'], r['center_Hz'])
                for r in rows}) == len(rows) == 60
    raw = {r['center_Hz']: r for r in rows if r['reference']=='R4_short' and r['baseline']=='Raw2'}
    total = raw.pop('all')['net_hits']
    assert total == 236988 and len(raw)==4
    outside = total - sum(r['net_hits'] for r in raw.values())
    print(f'Net hits outside the four primary modes: {outside}/{total} ({100*outside/total:.2f}%)')
    return rows


def same_hit():
    rows = []
    for r in load('repeat'):
        if (r['method'],r['K'],r['gate']) != ('B11.s0','1','3') or r['exposure'] not in (
                'native','fresh4_mean'):
            continue
        check(*(r[k] for k in ('candidate','raw_same_K','delta','lo','hi')))
        assert (r['valid_tests'], r['layouts']) == ('32','16')
        m = r['metric']
        if m.startswith(('wave','front','fit_', 'h1_')):
            kind = 'native_change' if r['exposure']=='native' else 'recovery_to_pre_addition'
        else:
            kind = 'repeatability'
        rows.append(dict(condition='H5' if r['exposure']=='fresh4_mean' else 'native',
                         family=kind, baseline='Raw1', interval='pointwise', **r))
    assert len({(r['condition'],r['metric']) for r in rows}) == len(rows) == 74
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New or empty output folder")
    dest = parser.parse_args().out.resolve()
    if dest == SRC or SRC in dest.parents:
        raise ValueError('Use a directory outside validation_runs')
    tables = {'ema_paired.csv': paired_tables(), 'h5_by_mode.csv': by_mode(),
              'recovery_repeatability.csv': same_hit()}
    dest.mkdir(exist_ok=True, parents=True)
    if any(dest.iterdir()):
        raise ValueError('Output folder must be empty')
    for name, rows in tables.items():
        with (dest / name).open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))


if __name__ == '__main__':
    main()
