"""Read-only audit of the frozen 14000 model's noise argument.

The historical OOD files are never modified. This script deliberately stops
before any continuation when the external inference wrapper is wrong.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as la

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
OLD = ROOT / 'diagnostics/weak_prior_ood_level2_level3_v1'
W = ROOT / 'diagnostics/wiener_lmmse_score_benchmark_v1'
L = ROOT / 'diagnostics/linear_covariance_convergence_v1'
sys.path.insert(0, str(W))
import bench_common as B
sys.path.insert(0, str(OLD))
import physics as P
import frozen_score_inference as S

SOURCE_SHA = '0eecb653ab26c762b813ef6d025e8cfa9ccde34bb19a33e5c158f21a91455192'
EMA_SHA = '73d304e3721d56f166ac27f6aa1f5f1aa51a6b98d99999a250d7319009dbb85e'
MODAL_SHA = '68848f8954b5606a3f88b396e72b61d9cc704554e04e873d07aa5bc54e6f3311'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, obj):
    B.write(D / name, obj)


def main():
    D.mkdir(exist_ok=True)
    assert sha(B.SOURCE) == SOURCE_SHA
    assert sha(ROOT / 'diagnostics/pure_v2_modal_identification/modal.py') == MODAL_SHA
    z = B.source()
    assert B.O.B.B.L.R.parameter_hash(z['ema']['EUCLID']) == EMA_SHA
    assert z['step'] == 14000 and z['stream']['updates'] == 2000
    cal = B.read(L / 'CALIBRATION_COMPLETE.json')
    assert sha(L / 'MOMENTS_32768.npz') == cal['prefix_sha256']['32768']
    old = B.read(OLD / 'INFERENCE_COMPLETE.json')
    for path, digest in old['prediction_sha256'].items():
        assert sha(OLD / path) == digest
    manifest = B.read(OLD / 'RNG_AND_CONDITION_PARENT_MANIFEST.json')
    for path, digest in manifest['sha256'].items():
        assert sha(OLD / path) == digest
    save('SOURCE_IDENTITIES.json', {'source': str(B.SOURCE), 'source_sha256': SOURCE_SHA,
        'ema_parameter_sha256': EMA_SHA, 'modal_evaluator_sha256': MODAL_SHA,
        'historical_inference_source': str(W / 'frozen_score_inference.py'),
        'historical_inference_source_sha256': sha(W / 'frozen_score_inference.py'),
        'calibration_sha256': sha(L / 'MOMENTS_32768.npz'),
        'historical_seal_sha256': sha(OLD / 'RNG_AND_CONDITION_PARENT_MANIFEST.json')})

    half = np.load(OLD / 'SEALED_ID_AND_OOD_INPUTS/L3_NOISE_HALF.npz', allow_pickle=False)
    double = np.load(OLD / 'SEALED_ID_AND_OOD_INPUTS/L3_NOISE_DOUBLE.npz', allow_pickle=False)
    with np.load(OLD / 'SEALED_ID_AND_OOD_INPUTS/L3_PARENTS.npz', allow_pickle=False) as p:
        parent_x = p['x'].copy()
    parent_max_abs_difference = float(np.max(np.abs(parent_x.astype(np.float64)-half['x'].astype(np.float64))))
    parent_identical = np.array_equal(half['x'], double['x']) and parent_max_abs_difference < 1e-9
    noise_identical = np.array_equal(half['noise'], double['noise'])
    assert parent_identical and noise_identical
    assert np.array_equal(half['parent_id'], double['parent_id'])

    import inspect
    wrapper = inspect.getsource(S.denoise)
    hardcoded = 'C.TAU' in wrapper
    assert hardcoded and B.TAU == .05
    net = S.load()
    assert B.O.B.parameter_hash(net) == EMA_SHA
    rows = []
    # Two replay records per historical domain, six total inference records.
    for name in ('ID_ANCHOR', 'L3_NOISE_HALF', 'L3_NOISE_DOUBLE'):
        with np.load(OLD / 'SEALED_ID_AND_OOD_INPUTS' / f'{name}.npz', allow_pickle=False) as data, \
             np.load(OLD / 'BASELINE_AND_SCORE_FULL_PREDICTIONS' / f'{name}.npz', allow_pickle=False) as pred:
            tau = float(data['tau'])
            u = data['z'][:2, 0, :].copy()
            historical = pred['SCORE_EDM_14000'][:2, 0, :].copy()
            _, _, replay_old, _ = B.O.B.inference(net, u, .05, batch=2)
            _, _, replay_true, _ = B.O.B.inference(net, u, tau, batch=2)
            for i in range(2):
                rows.append({'domain': name, 'record': i, 'tau_true': tau, 'sigma_historical': .05,
                    'sigma_corrected': tau, 'input_sha256': B.arrsha(u[i]),
                    'historical_replay_rms': float(np.sqrt(np.mean((replay_old[i]-historical[i])**2))),
                    'corrected_minus_historical_rms': float(np.sqrt(np.mean((replay_true[i]-historical[i])**2))),
                    'historical_MSE': float(np.mean((historical[i]-data['x'][i])**2)),
                    'corrected_MSE': float(np.mean((replay_true[i]-data['x'][i])**2))})
    assert max(x['historical_replay_rms'] for x in rows) < 1e-5
    assert all(x['corrected_minus_historical_rms'] > 0 for x in rows if x['tau_true'] != .05)
    with (D / 'SIGMA_ARGUMENT_AUDIT.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    save('EXECUTION_STATUS_AND_REUSE.json', {'state':'external_sigma_argument_error_confirmed',
        'branch': 'frozen_14000_validation_only', 'training_updates': 0,
        'historical_predictions_untouched': True, 'historical_replay_records': len(rows),
        'same_parent_clean_and_noise': parent_identical and noise_identical,
        'parent_archive_clean_max_abs_difference': parent_max_abs_difference,
        'reason': 'frozen_score_inference.denoise hardcodes C.TAU=0.05 for all domains'})
    save('COMPUTE_ACCOUNTING.json', {'training_updates':0, 'audit_score_forward_records':12,
        'audit_forward_cap':650, 'planned_continuation_steps':0,
        'corrected_full_eval_not_yet_complete':True})
    print(json.dumps({'audit':'confirmed', 'replay_records':len(rows), 'no_training':True,
        'max_replay_rms':max(x['historical_replay_rms'] for x in rows)}), flush=True)


if __name__ == '__main__':
    main()
