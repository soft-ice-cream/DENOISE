"""D431 event-level V3b scoring, using only short references and native single holds.

All arrays use zero-based IDs. In the atomic file the fit-row dimension follows
Txx.json in fits. A row has 35 legal reference positions and three holds per
position. A free root with position -2 is padding, -1 means no assignment.
A V1 Raw2 edge is only an indexing duplicate here, never a scoring arm.
"""
from __future__ import annotations

from boundary import CACHE, OLD, VARIANTS, require, read, packed, save, sha
import numpy as np
import d431 as d
from edge_stats import EDGE, mean, number
from geometry import modes, ratio
from references import principal
import eth_ref_check as ref
import eth_score
import score_fixed

KEYS = ('f1', 'loh', 'J', 'U', 'rejected', 'n_ref', 'n_pred', 'mac', 'phase', 'amp')
CENTERS = ('all', '1.70', '2.58', '4.17', '6.30')


def load_npz(path, names):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in names}


def roles(events):
    """Collapse exactly the two copies on the original nested K=1 vs K=2 edges."""
    ref_ids, held_ids, edges = [], [], []
    for s in d.EVENTS:
        refs = [a for a, hits in enumerate(d.A4) if s not in hits]
        held = [[h for h in d.REST[a] if h != s] for a in refs]
        lookup = {}
        for ix in np.flatnonzero(d.IS == s):
            lookup.setdefault((int(d.IA[ix]), int(d.IH[ix])), []).append(ix)
        require(len(lookup) == 105 and all(len(ix) == 2 for ix in lookup.values()),
                ('single roles', s))
        edges.append([[lookup[a, h] for h in hs] for a, hs in zip(refs, held, strict=True)])
        ref_ids.append(refs)
        held_ids.append(held)
    a, h, e = (np.asarray(x)[events] for x in (ref_ids, held_ids, edges))
    require(a.shape == (len(events), 35) and h.shape == (len(events), 35, 3) and
            (d.IA[e] == a[..., None, None]).all() and
            (d.IH[e] == h[..., None]).all() and
            (d.IS[e] == events[:, None, None, None]).all(), 'single role keys')
    return a, h, e


def load_inputs(i):
    key = f'T{i:02}'
    rows = read(CACHE/'fits'/(key+'.json'))
    expected = {(variant, method, event) for variant, methods in VARIANTS.items()
                for method in methods for event in range(2 if variant == 'A' else 1, 9)}
    require(len(rows) == len(expected) == 107 and
            {(r['variant'], r['method'], r['event']) for r in rows} == expected, ('fit keys', i))
    obs = load_npz(CACHE/'fits'/(key+'.npz'), ('H', 'fit', 'held', 'f'))
    old = load_npz(OLD/'fits'/(key+'_native.npz'), ('held', 'f'))
    require(all(np.array_equal(obs[k], old[k]) for k in old), ('native holds', i))
    nf = len(obs['f'])
    require(obs['H'].shape == (107, 6, nf) and obs['fit'].shape == (2, 107, 6, nf) and
            obs['held'].shape == (8, 6, nf) and all(np.isfinite(z).all() for z in obs.values()),
            ('fit shapes', i))
    records = read(OLD/'references'/(key+'_R4_short.json'))
    require([r['A'] for r in records] == [d.event_key(a) for a in d.A4], ('reference order', i))
    refs = [modes(r['modes']) for r in records]
    require(all(refs), ('empty short reference', i))
    return rows, obs, records, refs


def assign(rows, refs, shapes, rfreq, ref_ids, held_ids, fits, held, gate):
    """Frozen one-to-one frequency assignment, MAC check and complex ratios."""
    pred = [modes(row['modes'][str(gate)]) for row in rows]
    count = np.array([len(p) for p in pred])
    shape = (*ref_ids.shape, shapes.shape[1])
    pos = np.full(shape, -2, np.int16)
    mac = np.full(shape, np.nan)
    nearest = np.full(shape, np.nan)
    eligible = np.zeros(shape, np.int16)
    pp = np.zeros((*shape, 6), complex)
    for j, p in enumerate(pred):
        if p:
            distance = abs(rfreq[ref_ids[j], :, None]-np.array([z['f'] for z in p]))
            nearest[j] = distance.min(-1)
            eligible[j] = (distance <= 2*ref.DF).sum(-1)
        for t, a in enumerate(ref_ids[j]):
            r = refs[a]
            pos[j, t, :len(r)] = -1
            links = ref.compare(r, p)
            require(len(links) == len({z['k'] for z in links}) == len({z['i'] for z in links}),
                    ('duplicate assignment', j, a))
            for link in links:
                k = link['i']
                pos[j, t, k] = link['k']
                mac[j, t, k] = link['mac']
                pp[j, t, k] = p[link['k']]['shape']
    pair = pos >= 0
    hit = pair & (mac >= .8)
    require(np.array_equal(np.isfinite(mac), pair) and (eligible[pair] > 0).all(),
            ('pair/MAC validity', gate))
    phase, amp = [np.full((*shape, 4), np.nan) for _ in range(2)]
    if pair.any():
        phase[pair], amp[pair], _ = ratio(shapes[ref_ids][pair], pp[pair])
    n_ref = (pos != -2).sum(-1)
    n_pred = np.broadcast_to(count[:, None], n_ref.shape)
    J = hit.sum(-1)
    rejected = pair.sum(-1)-J
    U = n_pred-pair.sum(-1)
    require((U >= 0).all() and np.array_equal(n_pred, J+U+rejected), 'prediction accounting')
    norms = np.linalg.norm(held, axis=(1, 2))
    require((norms > 0).all(), 'empty native hold')
    error = np.stack([np.linalg.norm(fits-h, axis=(1, 2))/z
                      for h, z in zip(held, norms, strict=True)], axis=1)
    loh = error[np.arange(len(rows))[:, None, None], held_ids]
    require(np.isfinite(loh).all(), ('LOH', gate))
    data = dict(f1=200*J/(n_ref+n_pred), loh=loh, J=J, U=U, rejected=rejected, n_ref=n_ref,
                n_pred=n_pred, mac=mean(mac), phase=mean(phase, (-1, -2)), amp=mean(amp, (-1, -2)))
    # Each row has one independent cached-free metric cross-check. metric() never fits.
    for j, p in enumerate(pred):
        r, h = refs[ref_ids[j, 0]], held_ids[j, 0, 0]
        z, samples, _ = eth_score.metric(r, p, fits[j], held[[h]])
        for name, value in z.items():
            require(abs(data[name][j].flat[0]-value) < 1e-10, ('free metric', gate, j, name))
        for name, src in (('mac', 'mac'), ('phase', 'phase_deg'), ('amp', 'amp_db')):
            actual = data[name][j, 0]
            require(abs(actual-np.mean(samples[src])) < 1e-9 if samples[src] else np.isnan(actual),
                    ('free ratios', gate, j, name))
    return data, dict(pos=pos, hit=hit, mac=mac, phase=phase, amp=amp,
                      nearest_hz=nearest, eligible=eligible)


def controls(i, rows, gate, ref_ids, edges):
    """Take both controls from sealed V1 atom arrays, dropping only duplicate edges."""
    keys = ('pos', 'hit', 'mac', 'phase', 'amp')
    f = OLD/'free'/f'T{i:02}_native_{gate}_R4_short.npz'
    old = load_npz(f, ['edge', *KEYS, *['root_'+k for k in keys]])
    require(np.array_equal(old['edge'], EDGE), ('V1 edge identity', i, gate))
    out = {}
    for base in ('S', 'Raw'):
        method = [r['method'] if base == 'S' else 'Raw' for r in rows]
        ix = np.array([d.ARMS.index(m) for m in method])
        loc = np.array([d.fit_id(m, (r['event']-1,)) for m, r in zip(method, rows, strict=True)])
        atom = {k: old['root_'+k][ref_ids, loc[:, None]] for k in keys}
        data = {}
        for k in KEYS:
            x = old[k][ix[:, None, None, None], edges]
            require(np.array_equal(x[..., 0], x[..., 1], equal_nan=True),
                    ('ambiguous nested role', i, gate, base, k))
            data[k] = x[..., 0]
        require(np.array_equal(data['J'][..., 0], atom['hit'].sum(-1)),
                ('V1 hit support', i, gate, base))
        out[base] = data, atom
    return out


def record(out, name, x, optional=True):
    """Thirty-five per-reference summaries each have three equivalent roles."""
    require(not np.isinf(x).any(), ('infinite score', name))
    valid = int(np.isfinite(x).sum())*(3 if x.size == 35 else 1)
    require(x.size in (35, 105) and (optional or valid == 105), ('missing score', name, valid))
    out[name] = number(mean(x.ravel()))
    if optional:
        out[name+'_n'] = valid


def common(out, tag, x, y):
    xp, yp = x['pos'] >= 0, y['pos'] >= 0
    cp = xp & yp
    ch = x['hit'] & y['hit']
    a, b = np.isfinite(x['phase']), np.isfinite(y['phase'])
    joint = a & b
    for name, v in (('Cpair', cp), ('Chit', ch), ('common_ratios', joint),
                    ('x_ratios', a), ('y_ratios', b)):
        out[tag+name] = 3*int(v.sum())
    for label, mask in (('Cpair', cp), ('Chit', ch)):
        delta = mean(np.where(mask, x['mac']-y['mac'], np.nan))
        record(out, tag+'mac_'+label+'_delta', delta)
        for key in ('phase', 'amp'):
            name = key+('_common' if label == 'Cpair' else '_Chit')
            delta = mean(np.where(joint & mask[..., None], x[key]-y[key], np.nan), (-1, -2))
            record(out, tag+name+'_delta', delta)


def transitions(identity, x, s, raw, centers):
    """Each rater contributes one state per reference. Missing references stay absent."""
    valid = x['pos'] != -2
    require(all(np.array_equal(valid, a['pos'] != -2) for a in (s, raw)), 'reference support')
    def states(a):
        return (a['pos'] >= 0).astype(np.int8)+a['hit']
    masked = {'all': valid}
    for k, center in enumerate(CENTERS[1:]):
        masked[center] = valid & (np.arange(valid.shape[1])[None, :] == centers[:, k, None])
    misses = raw['hit'] & ~s['hit']
    rescued = misses & x['hit']
    lost = s['hit'] & ~x['hit']
    outside = (x['pos'] == -1) & (x['eligible'] == 0)
    competition = (x['pos'] == -1) & (x['eligible'] > 0)
    rejected = (x['pos'] >= 0) & ~x['hit']
    require(np.array_equal(valid, outside | competition | rejected | x['hit']), 'root causes')
    for base, old in (('S', s), ('Raw', raw)):
        codes = 3*states(x)+states(old)
        for center, mask in masked.items():
            t = 3*np.bincount(codes[mask], minlength=9)
            require(t.sum() == 3*int(mask.sum()), 'transition closure')
            out = dict(**identity, base=base, center=center, ref_instances=int(t.sum()))
            out.update({f't{j//3}{j%3}': int(v) for j, v in enumerate(t)})
            for key, v in (('raw_to_s_misses', misses), ('rescued', rescued),
                           ('lost_from_s', lost), ('unmatched_outside', outside),
                           ('unmatched_competition', competition), ('mac_rejected', rejected)):
                out[key] = 3*int((mask & v).sum())
            yield out


def summarize(i, gate, rows, centers, data, atom, prior):
    scores, changes = [], []
    for j, row in enumerate(rows):
        ident = dict(test=i, event=row['event'], variant=row['variant'], method=row['method'],
                     gate=gate)
        out = dict(**ident, n_roles=105)
        x, s, raw = [{k: a[j] for k, a in z.items()} for z in
                     (atom, prior['S'][1], prior['Raw'][1])]
        for tag, source in (('', data), ('s_', prior['S'][0]), ('raw_', prior['Raw'][0])):
            for key in KEYS:
                record(out, tag+key, source[key][j], key in ('mac', 'phase', 'amp'))
        common(out, 's_', x, s)
        common(out, 'raw_', x, raw)
        scores.append(out)
        changes.extend(transitions(ident, x, s, raw, centers[j]))
    return scores, changes


def run(i):
    """One new event-scoring shard. The controller handles gating and failures."""
    require(i in d.TESTS, ('test', i))
    key = f'T{i:02}'
    previous = ref.CALLS.copy()
    rows, obs, records, refs = load_inputs(i)
    events = np.array([r['event']-1 for r in rows], int)
    ref_ids, held_ids, edges = roles(events)
    old_fixed, root_args = score_fixed.prepare(i, records, refs)
    width = max(map(len, refs))
    shapes = np.full((70, width, 6), np.nan+0j)
    freq = np.full((70, width), np.nan)
    for a, roots in enumerate(refs):
        shapes[a, :len(roots)] = [m['shape'] for m in roots]
        freq[a, :len(roots)] = [m['f'] for m in roots]
    centers = np.array([[-1 if z is None else z for z in principal(r)] for r in refs], int)
    atoms = dict(fit_event=events, ref_ids=ref_ids, held_ids=held_ids,
                 v1_edge_ids=edges, center_ids=centers)
    result = dict(free=[], transitions=[], fixed=[])
    for g, gate in enumerate((3, 4)):
        source = controls(i, rows, gate, ref_ids, edges)
        data, atom = assign(rows, refs, shapes, freq, ref_ids, held_ids,
                            obs['fit'][g], obs['held'], gate)
        free, trans = summarize(i, gate, rows, centers[ref_ids], data, atom, source)
        result['free'].extend(free)
        result['transitions'].extend(trans)
        atoms.update({f'g{gate}_root_{k}': x for k, x in atom.items()})
        atoms.update({f'g{gate}_{k}': x for k, x in data.items()})
    fixed = score_fixed.fit_changed(rows, ref_ids, held_ids, obs['f'], obs['H'], obs['held'],
                                    old_fixed, root_args, shapes)
    result['fixed'] = score_fixed.summarize(i, rows, ref_ids, held_ids, old_fixed, fixed)
    atoms.update({'fixed_'+k: x for k, x in fixed.items()})
    require(len(result['free']) == 214 and len(result['transitions']) == 2140 and
            len(result['fixed']) == 94, ('event counts', i))
    require(ref.CALLS['pLSCF'] == previous['pLSCF'] and
            ref.CALLS['LSFD']-previous['LSFD'] == 1645, ('score budget', i))
    files = [CACHE/'scores'/(key+suffix) for suffix in ('.json', '.npz')]
    save(files[0], result)
    packed(files[1], **atoms)
    return dict(test=i, pLSCF=0, fixed_LSFD=1645, free_events=214,
                fixed_pairs=94, transitions=2140, metric_checks=214,
                files={f.name: sha(f) for f in files})
