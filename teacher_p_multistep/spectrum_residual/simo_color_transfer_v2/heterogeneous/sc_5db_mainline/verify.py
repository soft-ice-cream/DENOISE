from pathlib import Path
import hashlib
import json
import os
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
D = ROOT / 'results'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main(stage):
    required = ['method_ledger.csv', 'root_delta.csv', 'residual_features.csv',
                'spectrum_summary.csv', 'snr_status.csv', 'inputs.json', 'decision.json']
    for name in required:
        assert (D / name).exists(), name
    ledger = pd.read_csv(D / 'method_ledger.csv')
    assert 'score_root_comparable' in ledger and 'residual_available' in ledger
    root_delta = pd.read_csv(D / 'root_delta.csv')
    assert 'gate' in root_delta.columns
    direct = root_delta[root_delta.panel != 'contrast']
    counts = direct.groupby('gate').size().to_dict()
    assert set(counts) >= {3, 4} and counts[3] == counts[4]
    main = ledger[(ledger.gate == 3) & (ledger.panel == 'T') & (ledger.spectrum.isin(['W', 'Mx', 'X']))]
    a = main[main.method == 'SC-A'].groupby('spectrum').f1.mean()
    w = main[main.method == 'Wsingle'].groupby('spectrum').f1.mean()
    expected_by_spectrum = {s: float(a[s] - w[s]) for s in ['W', 'Mx', 'X']}
    expected = float(np.mean(list(expected_by_spectrum.values())))
    d = json.loads((D / 'decision.json').read_text())
    assert np.isclose(float(d['T_SC_A_minus_Wsingle']), expected, atol=1e-10)
    assert all(np.isclose(float(d['T_SC_A_minus_Wsingle_by_spectrum'][s]), expected_by_spectrum[s], atol=1e-10) for s in expected_by_spectrum)
    assert 'appendix_R_T_SC_A_minus_Wsingle' in d
    assert ledger.score_root_comparable.any()
    assert pd.read_csv(D / 'spectrum_summary.csv').shape[0] > 0
    snr = pd.read_csv(D / 'snr_status.csv')
    assert set(snr.db) == {10, 20, 30}
    d = json.loads((D / 'decision.json').read_text())
    assert d['branch'] in {'route_A_plus_B', 'route_A_candidate', 'route_B_candidate', 'unresolved'}
    assert d['evidence_scope'] == 'root_delta_and_score_only'
    if stage == 'release':
        seal = ROOT / 'SEAL.json'
        if seal.exists():
            seal.unlink()
        files = {str(p.relative_to(D)): sha(p) for p in D.iterdir() if p.is_file()}
        code = {name: sha(ROOT / name) for name in ['PLAN.md', 'audit.py', 'verify.py']}
        seal.write_text(json.dumps(dict(run=os.environ['GITHUB_RUN_ID'], commit=os.environ['GITHUB_SHA'],
            teacher=0, forward=0, training=0, h1=0, plscf=0, lsfd=0,
            files=files, code=code, checks=dict(rows=len(ledger), branch=d['branch'],
            residual_available=bool(ledger.residual_available.any()))), ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    else:
        s = json.loads((ROOT / 'SEAL.json').read_text())
        assert s['checks']['rows'] == len(ledger)

if __name__ == '__main__':
    import sys
    main(sys.argv[1])


