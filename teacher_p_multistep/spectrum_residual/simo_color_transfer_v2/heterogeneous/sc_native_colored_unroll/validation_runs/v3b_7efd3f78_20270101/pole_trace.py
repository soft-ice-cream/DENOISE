"""V3b observation of the frozen ETH solver during a single native K=1 fit.

The archives use zero-based track and prediction ids and one-based positions
within a track. Candidate bands use damped frequency. Reported modal bands use
the solver's physical, de-biased natural frequency. Neither is a reference match.
"""
from __future__ import annotations

import sys
import numpy as np
import eth_ref_check as ref


def _check(ok, message):
    if not ok:
        raise RuntimeError(f'pole trace: {message}')


def _observe(h, f, alpha):
    """Read the IDs assigned by identify itself, without re-solving or re-pairing."""
    snapshots, last, legacy = [], {}, []
    solver, pole_fn = ref.identify.__code__, ref.poles.__code__

    def observe(frame, event, result):
        # On entry to poles, identify still has the previous iteration's arrays.
        # These arrays/lists are replaced each order, so snapshots stay immutable.
        if event == 'call' and frame.f_code is pole_fn and frame.f_back.f_code is solver:
            parent = frame.f_back.f_locals
            if 'ids' in parent:
                snapshots.append((parent['z'], parent['ids'], parent['matches']))
        elif event == 'return' and frame.f_code is solver and result is not None:
            state = frame.f_locals
            snapshots.append((state['z'], state['ids'], state['matches']))
            last.update({key: state[key] for key in ('tracks', 'decisions', 'kept')})

    before = (ref.CALLS['pLSCF'], ref.CALLS['LSFD'])
    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        answers = ref.identify(h, f, alpha, gates=(3, 4), trace=legacy)
    finally:
        sys.setprofile(previous)
    _check((ref.CALLS['pLSCF'] - before[0], ref.CALLS['LSFD'] - before[1]) == (1, 2),
           'expected one identification with two regular LSFD solves')
    _check([x['order'] for x in legacy] == list(range(8, 41, 2))
           and len(legacy) == len(snapshots), 'incomplete order capture')
    return answers, snapshots, last, legacy


def _tracks(state, answers, alpha):
    """Use the actual median tie resolution, filter decision and order of roots."""
    tracks, decisions = state['tracks'], state['decisions']
    kept_ids = [k for k, (_, _, reason) in decisions.items() if reason is None]
    _check(set(decisions) == {k for k, tr in enumerate(tracks) if len(tr) >= 3},
           'missing representative decision')
    records = []
    for k, tr in enumerate(tracks):
        pos, re, reason = decisions.get(k, (None, None, 'track_len<3'))
        root = tr[pos - 1] + alpha if pos else None
        _check(root is None or root.real == re, ('de-bias', k))
        records.append(dict(track_id=k, length=len(tr), representative=pos, reason=reason,
                            debiased_real=float(re) if pos else None,
                            natural_hz=float(abs(root) / (2*np.pi)) if pos else None,
                            pred_id_g3=None, pred_id_g4=None))
    kept = [(tracks[k][decisions[k][0]-1], len(tracks[k])) for k in kept_ids]
    _check(kept == state['kept'], 'retained track order')
    for gate in (3, 4):
        ids = [k for k in kept_ids if len(tracks[k]) >= gate]
        ids.sort(key=lambda k: records[k]['natural_hz'])
        modes = answers[gate][0]
        _check(len(modes) == len(ids), ('mode count', gate))
        for i, k in enumerate(ids):
            item, mode = records[k], modes[i]
            root = tracks[k][item['representative']-1] + alpha
            _check(mode['f'] == item['natural_hz'] and mode['z'] == -root.real / abs(root)
                   and mode['orders'] == len(tracks[k]), ('final mode', gate, k, i))
            item[f'pred_id_g{gate}'] = i
    return records


def _orders(snapshots, state, legacy, alpha):
    tracks = state['tracks']
    seen, prior, output = [0] * len(tracks), [], []
    for (z, ids, links), standard in zip(snapshots, legacy, strict=True):
        order = standard['order']
        _check(len(z) == len(ids) == len(set(ids)) and np.isfinite(z).all(),
               ('invalid candidates', order))
        candidates, check = [], []
        for j, (v, k) in enumerate(zip(z, ids, strict=True)):
            continued = j in links
            _check(tracks[k][seen[k]] == v and continued == (seen[k] > 0)
                   and (not continued or prior[links[j]] == k), ('track assignment', order, k))
            seen[k] += 1
            hz = float(v.imag / (2*np.pi))
            candidates.append(dict(track_id=k, position=seen[k], continued=continued,
                                   hz=hz, real=float(v.real), debiased_real=float(v.real + alpha)))
            if 1.55 <= hz <= 1.85:
                check.append((k, seen[k], hz, continued))
        _check(check == [(c['track_id'], c['position'], c['hz'], c['continued'])
                         for c in standard['candidates']], ('original trace disagreement', order))
        output.append(dict(order=order, candidates=candidates))
        prior = ids
    _check(seen == [len(t) for t in tracks], 'candidate coverage')
    return output


def identify(h, f, alpha):
    """Return unmodified solver output, full external trace, and four center counts.

    A track touching a band counts once in that band, including if it later drifts
    out. in_band_g* counts all final modes in the band, regardless of track history.
    Missing orders have no candidate in that band. Unmatched and MAC-rejected
    reference labels come only from scoring, never from these counts.
    """
    answers, snapshots, state, legacy = _observe(h, f, alpha)
    tracks = _tracks(state, answers, alpha)
    orders = _orders(snapshots, state, legacy, alpha)
    rows = []
    width = 2 * ref.DF
    for center in map(float, ref.CENTERS):
        groups = [[c['track_id'] for c in step['candidates'] if abs(c['hz']-center) <= width]
                  for step in orders]
        ids = set(k for group in groups for k in group)
        reasons = [tracks[k]['reason'] for k in ids]
        row = dict(center_hz=center, orders=len(orders), orders_empty=sum(not g for g in groups),
                   candidates=sum(map(len, groups)), tracks=len(ids),
                   short_tracks=reasons.count('track_len<3'),
                   debiased_rejected=reasons.count('debiased_nonpositive'),
                   dedup_merged=reasons.count('dedup_merged'))
        for gate in (3, 4):
            row[f'retained_g{gate}'] = sum(tracks[k][f'pred_id_g{gate}'] is not None for k in ids)
            row[f'in_band_g{gate}'] = sum(bool(abs(m['f'] - center) <= width) for m in answers[gate][0])
        _check(row['tracks'] == row['short_tracks'] + row['debiased_rejected']
               + row['dedup_merged'] + row['retained_g3'], ('partition', center))
        rows.append(row)
    return answers, dict(alpha=float(alpha), half_width_hz=float(width),
                         orders=orders, tracks=tracks), rows
