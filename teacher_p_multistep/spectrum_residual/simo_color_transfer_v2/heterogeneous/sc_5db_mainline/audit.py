from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
UP = ROOT.parent / 'sc_joint_ema'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
PANELS = ['Q', 'T', 'F']
SPECTRA = ['W', 'Mx', 'X', 'R']
METHODS = {'SC-MC': 'C', 'SC-A': 'SA', 'NoRetreat': 'Head', 'SC-Tune': 'ST', 'Wsingle': 'Ws'}
REVERSE = {v: k for k, v in METHODS.items()}
METRICS = ['f1', 'P', 'unmatched', 'extra', 'weak_pct', 'forecast', 'energy']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(name):
    return pd.read_csv(UP / 'summary' / name, low_memory=False)


def numeric(v):
    return pd.notna(v) and np.isfinite(float(v))


def main():
    cond = read_csv('conditions.csv')
    cond = cond[(cond['kind'] == 'Added') & (cond['db'].astype(str) == '5') &
                (cond['cal'] == 'L4') & cond['panel'].isin(PANELS) &
                cond['model'].isin(REVERSE)].copy()
    cond['method'] = cond['model'].map(REVERSE)
    cond['score_root_comparable'] = cond[['f1', 'P', 'unmatched', 'extra']].notna().all(axis=1)
    cond['residual_available'] = False
    cond['residual_reason'] = 'not_archived_in_summary_checkout'
    cond['status_flags'] = np.where(cond['score_root_comparable'], 'score_root_comparable', 'score_fields_missing')
    ledger_cols = ['panel', 'spectrum', 'gate', 'model', 'method', 'db', 'cal', 'n'] + METRICS + [
        'score_root_comparable', 'residual_available', 'residual_reason', 'status_flags']
    ledger = cond[[c for c in ledger_cols if c in cond.columns]].copy()
    ledger.to_csv(OUT / 'method_ledger.csv', index=False, float_format='%.15g')

    core = cond[cond['score_root_comparable']].copy()
    core.to_csv(OUT / 'spectrum_summary.csv', index=False, float_format='%.15g')
    group_cols = ['panel', 'spectrum', 'gate', 'method']
    agg = core.groupby(group_cols, as_index=False)[METRICS].mean()

    def value(panel, spectrum, method, metric, gate=3):
        q = agg[(agg.panel == panel) & (agg.spectrum == spectrum) & (agg.gate == gate) & (agg.method == method)]
        if len(q) == 0 or metric not in q:
            return np.nan
        return float(q.iloc[0][metric])

    rows = []
    contrasts = [
        ('delta_base', 'SC-A', 'SC-MC'),
        ('delta_guard', 'SC-Tune', 'SC-A'),
        ('delta_head', 'NoRetreat', 'SC-A'),
        ('delta_tune_vs_head', 'SC-Tune', 'NoRetreat'),
        ('delta_vs_wsingle', 'SC-A', 'Wsingle'),
        ('delta_tune_vs_wsingle', 'SC-Tune', 'Wsingle'),
    ]
    for gate in sorted(core.gate.dropna().unique()):
        for panel in PANELS:
            for spectrum in SPECTRA:
                for name, left, right in contrasts:
                    for metric in ['f1', 'unmatched', 'extra', 'weak_pct', 'forecast', 'energy']:
                        a, b = value(panel, spectrum, left, metric, gate), value(panel, spectrum, right, metric, gate)
                        rows.append(dict(gate=int(gate), panel=panel, spectrum=spectrum, contrast=name, metric=metric,
                                         left=left, right=right, left_value=a, right_value=b,
                                         delta=a - b if np.isfinite(a) and np.isfinite(b) else np.nan,
                                         comparable=bool(np.isfinite(a) and np.isfinite(b))))
    root_delta = pd.DataFrame(rows)

    for method in ['SC-MC', 'SC-A', 'SC-Tune']:
        for metric in ['f1', 'unmatched', 'extra', 'weak_pct']:
            qmx = value('Q', 'Mx', method, metric)
            qx = value('Q', 'X', method, metric)
            qw = value('Q', 'W', method, metric)
            tw = value('T', 'W', method, metric)
            fw = value('F', 'W', method, metric)
            wqmx = value('Q', 'Mx', 'Wsingle', metric)
            wqx = value('Q', 'X', 'Wsingle', metric)
            wqw = value('Q', 'W', 'Wsingle', metric)
            wtw = value('T', 'W', 'Wsingle', metric)
            wfw = value('F', 'W', 'Wsingle', metric)
            color = ((qmx - wqmx) - (qw - wqw)) if np.isfinite([qmx, wqmx, qw, wqw]).all() else np.nan
            color_x = ((qx - wqx) - (qw - wqw)) if np.isfinite([qx, wqx, qw, wqw]).all() else np.nan
            structure = ((tw - wtw) - (qw - wqw)) if np.isfinite([tw, wtw, qw, wqw]).all() else np.nan
            window = ((fw - wfw) - (qw - wqw)) if np.isfinite([fw, wfw, qw, wqw]).all() else np.nan
            for name, delta in [('delta_color_Mx', color), ('delta_color_X', color_x),
                                ('delta_structure_T', structure), ('delta_window_F', window)]:
                root_delta = pd.concat([root_delta, pd.DataFrame([dict(
                    gate=3, panel='contrast', spectrum=name, contrast=method, metric=metric,
                    left=method, right='Wsingle', left_value=np.nan, right_value=np.nan,
                    delta=delta, comparable=np.isfinite(delta))])], ignore_index=True)
    root_delta.to_csv(OUT / 'root_delta.csv', index=False, float_format='%.15g')

    # The archived sparse checkout exposes summary tables only. Keep this explicit so
    # missing residual arrays cannot remove the score and root comparison.
    residual = []
    for panel in PANELS:
        for spectrum in SPECTRA:
            for method in METHODS:
                q = core[(core.panel == panel) & (core.spectrum == spectrum) & (core.method == method)]
                residual.append(dict(panel=panel, spectrum=spectrum, method=method,
                                     residual_available=False, reason='not_archived_in_summary_checkout',
                                     n=int(len(q)), rms=np.nan, spectral_flatness=np.nan,
                                     psd_slope=np.nan, acf_lags='[1,2,4,8,16]'))
    pd.DataFrame(residual).to_csv(OUT / 'residual_features.csv', index=False, float_format='%.15g')

    snr = []
    for db in [10, 20, 30]:
        q = read_csv('conditions.csv')
        q = q[(q['kind'] == 'Added') & (q['db'].astype(str) == str(db))]
        snr.append(dict(db=db, status='archived' if len(q) else 'not_archived', rows=int(len(q))))
    pd.DataFrame(snr).to_csv(OUT / 'snr_status.csv', index=False)

    def mean_delta(panel, spectrum, method, metric):
        return value(panel, spectrum, method, metric) - value(panel, spectrum, 'Wsingle', metric)

    route_a_rows = []
    for panel in PANELS:
        for spectrum in SPECTRA:
            du = value(panel, spectrum, 'SC-Tune', 'unmatched') - value(panel, spectrum, 'SC-A', 'unmatched')
            de = value(panel, spectrum, 'SC-Tune', 'extra') - value(panel, spectrum, 'SC-A', 'extra')
            route_a_rows.append(dict(panel=panel, spectrum=spectrum, unmatched_delta=du, extra_delta=de,
                                     root_delta_evidence=bool(np.isfinite([du, de]).all() and du > 0 and de > 0)))
    route_a = pd.DataFrame(route_a_rows)
    route_a_candidate = bool(route_a.root_delta_evidence.any())
    main_spectra = ['W', 'Mx', 'X']
    t_gaps = {s: mean_delta('T', s, 'SC-A', 'f1') for s in main_spectra}
    r_gap = mean_delta('T', 'R', 'SC-A', 'f1')
    finite_t = [v for v in t_gaps.values() if np.isfinite(v)]
    t_gap = float(np.mean(finite_t)) if finite_t else np.nan
    color_vals = root_delta[(root_delta.panel == 'contrast') &
                            (root_delta.metric == 'f1') &
                            (root_delta.spectrum.str.startswith(('delta_color_', 'delta_structure_', 'delta_window_')))]
    route_b_evidence = color_vals['delta'].dropna().lt(0).any() if len(color_vals) else False
    route_b = bool(np.isfinite(t_gap) and t_gap < 0 and route_b_evidence)
    if route_a_candidate and route_b:
        branch = 'route_A_plus_B'
    elif route_a_candidate:
        branch = 'route_A_candidate'
    elif route_b:
        branch = 'route_B_candidate'
    else:
        branch = 'unresolved'
    decision = dict(branch=branch, evidence_scope='root_delta_and_score_only', residual_available=False,
                    route_a_candidate=route_a_candidate, route_b_candidate=route_b,
                    T_SC_A_minus_Wsingle=t_gap, T_SC_A_minus_Wsingle_by_spectrum=t_gaps, appendix_R_T_SC_A_minus_Wsingle=r_gap,
                    route_a_root_rows=route_a.to_dict(orient='records'),
                    snr_status=snr)
    (OUT / 'decision.json').write_text(json.dumps(decision, ensure_ascii=False, indent=2) + '\n')

    inputs = {}
    for p in [UP / 'MANIFEST.json', UP / 'INPUTS.json', UP / 'summary' / 'conditions.csv',
              UP / 'summary' / 'intervals.csv', UP / 'summary' / 'flat.csv', UP / 'summary' / 'guard.csv']:
        if p.exists():
            inputs[str(p.relative_to(ROOT.parent.parent.parent.parent.parent))] = sha(p)
    (OUT / 'inputs.json').write_text(json.dumps(inputs, ensure_ascii=False, indent=2) + '\n')
    print('::notice::ledger_rows=' + str(len(ledger)), flush=True)
    print('::notice::core_rows=' + str(len(core)), flush=True)
    print('::notice::decision=' + branch, flush=True)


if __name__ == '__main__':
    main()

