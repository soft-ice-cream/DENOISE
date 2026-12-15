"""Offline checks for the white-to-colored reference. Never imports release code or loads checkpoints."""
import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
RUN = PILOT / 'run01'
ZIP_SHA = 'e382184636c14d93f709f5355c5401bdaf4f13edd42aa370f16bd469331195f3'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(name):
    return json.loads((RUN / name).read_text(encoding='utf-8'))


def check_archive(path):
    assert sha(path.read_bytes()) == ZIP_SHA
    with zipfile.ZipFile(path) as z:
        assert len(z.infolist()) == 11 and z.testzip() is None
        return {p.filename: sha(z.read(p)) for p in z.infolist()}


def gaussian_check():
    """Noncommuting prior/noise; includes a singular low-anchor residual."""
    P = np.array([[1., .37], [.37, .24]])
    K = np.array([[.51, -.11], [-.11, .18]])
    I = np.eye(2)
    y = np.array([.38, -.92])
    lam, Q = np.linalg.eigh(K)
    assert np.linalg.norm(P @ K - K @ P) > .01
    ref = -np.linalg.solve(P + K, y)
    b = lam.min()
    L = Q * np.sqrt(lam - b)
    H = -np.linalg.solve(P + b * I, I)
    mw = np.linalg.solve(I - L.T @ H @ L, -L.T @ H @ y)
    mz = y - L @ mw
    a = H @ mz
    m = mz + b * a
    bh = lam.max()
    J = -np.linalg.solve(P + bh * I, I)
    approx = np.linalg.solve(I + J @ (bh * I - K), J @ y)
    errs = dict(low_anchor_score=np.linalg.norm(a - ref),
                low_anchor_mean=np.linalg.norm(m - (y + K @ ref)),
                high_anchor_moment_score=np.linalg.norm(approx - ref))
    assert max(errs.values()) < 1e-12
    return errs


def apply(x, eig):
    return np.fft.irfft(np.fft.rfft(x, norm='ortho') * eig, norm='ortho')


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def summary(x):
    return dict(zip(('min', 'median', 'max'), np.quantile(x, [0, .5, 1]).tolist()))


def template(d):
    # Count the two real dimensions of each complex interior frequency.
    g = np.r_[d, d[-2:0:-1]]
    assert len(g) == 2048 and abs(g.mean() - 1.) < 1e-12 and min(g) > 0
    c = np.sort(g - g.min())[::-1]
    nz = c[c > 1e-12 * c.max()]
    mass = np.cumsum(c) / c.sum()
    return dict(lambda_max_over_min=g.max()/g.min(), residual_rank=len(nz),
                residual_positive_condition=nz[0]/nz[-1],
                top256_trace_fraction=mass[255], rank95=int(np.searchsorted(mass, .95) + 1))


def replay(name, d, D, sigma, parents, panel, seeds, cache, inputs):
    # Rebuild only latent *inputs* from the archived teacher outputs and original random streams.
    ids = [k for k, m in parents.items() if m['st'] < 5 and m['draw'] < 2]
    diag = [m for m in panel if m['spec'] == name]
    assert [m['pid'] for m in diag] == ids and D.shape == (64, 8, 4, 2048)
    records, disturbances = {}, {}
    for f in sorted((RUN / 'waves').glob('*_' + name + '_fixed_*.npz')):
        inputs['waves/' + f.name] = sha(f.read_bytes())
        assert inputs['waves/' + f.name] == cache[f.name]
        with np.load(f, allow_pickle=False) as a:
            for raw, text, noise in zip(a['raw'], a['meta'], a['noise'], strict=True):
                m = json.loads(text)
                if m['rep'] == 0 and m['pid'] in ids:
                    assert m['sigma'] == sigma and m['spec'] == name
                    assert sha(raw.tobytes()) == m['raw_sha']
                    records[m['pid']] = raw
                    disturbances[m['pid']] = noise
    y = np.stack([records[k] for k in ids]).astype(float)
    tau = sigma * np.sqrt(d.min())
    eig = np.sqrt(np.maximum(0, sigma**2 * d - tau**2))
    h = .5/(1 + (eig.max()/tau)**2)/np.tile([1, 1, 2, 2], 8)[:, None]
    streams = [np.random.default_rng(np.random.SeedSequence(
        [20261215, 1, 8, parents[k]['st'], parents[k]['draw'], 0, 100*seeds + j]))
        for k in ids for j in range(4)]

    def draw():
        return np.stack([s.normal(size=2048) for s in streams])

    w = draw()
    D = D.astype(float)
    Y = np.repeat(y, 4, axis=0)
    # Translated point-prior control: X is exactly zero, Y is the archived noise.
    # For every input the white conditional mean and true colored mean are both zero.
    null_y = np.stack([disturbances[k] for k in ids])
    null_Y = np.repeat(null_y, 4, axis=0)
    null_w = w.copy()
    null_scores = np.empty_like(D)
    identity_errors = []
    query = np.empty_like(D)
    max_step_difference = 0.
    for j, m in enumerate(diag):
        assert np.isclose(m['step_h'], h[0, 0]) and np.isclose(m['tau'], tau)
        means = D[32:, j].mean(0)
        first, second = means[:2].mean(0), means[2:].mean(0)
        max_step_difference = max(max_step_difference, abs(rms(first-second)/rms(second)-m['steps_rel']))
    assert max_step_difference < 1e-10
    for t, output in enumerate(D):
        if t % 32 == 0:
            start = w.copy()
            innovation = np.zeros_like(w)
        z = Y - apply(w, eig)
        query[t] = z.reshape(8, 4, 2048)
        noise_step = np.sqrt(2*h)*draw()
        innovation += noise_step
        w += h * (-w - apply((output.reshape(32, 2048)-z)/tau**2, eig)) + noise_step
        null_score = -(null_Y - apply(null_w, eig))/tau**2
        null_scores[t] = null_score.reshape(8, 4, 2048)
        null_w += h * (-null_w - apply(null_score, eig)) + noise_step
        if t % 32 == 31:
            sl = slice(t-31, t+1)
            direct = D[sl].mean((0, 2)) - y - apply(
                ((D[sl]-query[sl])/tau**2).mean((0, 2)), sigma**2*d)
            telescoped = apply(((w-start-innovation)/(h*32)).reshape(8, 4, 2048).mean(1), eig)
            identity_errors.append(float(abs(direct-telescoped).max()))
    assert max(identity_errors) < 1e-10
    assert np.isfinite(query).all()
    # Follow the chain's FP64 update convention, then check sensitivity to network input casting.
    kval = d*sigma**2
    metrics = {}
    for label, sl in [('first32', slice(0, 32)), ('last32', slice(32, 64))]:
        mean_d = D[sl].mean((0, 2))
        def discrepancy(z):
            mean_s = ((D[sl] - z) / tau**2).mean((0, 2))
            gap = mean_d - y - apply(mean_s, kval)
            return rms(apply(gap, 1/np.sqrt(kval)))
        dist = discrepancy(query[sl])
        dist32 = discrepancy(query[sl].astype('f4').astype(float))
        control = rms(apply(null_y + apply(null_scores[sl].mean((0, 2)), kval), 1/np.sqrt(kval)))
        metrics[label] = dict(per_record=dict(zip(ids, dist.tolist())), rms_noise_units=summary(dist),
                              exact_zero_prior_control=summary(control),
                              exact_zero_prior_per_record=dict(zip(ids, control.tolist())),
                              input_rounding_delta_max=float(abs(dist32-dist).max()))
    return dict(fixed_tau=tau, max_archived_steps_rel_diff=float(max_step_difference),
                max_path_identity_abs=max(identity_errors),
                consistency=metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = check_archive(args.archive)
    checks = read('VERIFY.json')
    assert checks['status'] == 'verified'
    for key in ('core.py', 'chains.py', 'pilot_teacher.py', 'run_dev.py'):
        assert sha((PILOT/key).read_bytes()) == checks['source'][key]
    paths = ['VERIFY.json', 'SPECTRAL_TEMPLATES.npz', 'protocol.json', 'P4_S_LOCAL.npz',
             'parents.json', 'P4_S_DIAGNOSTICS.json', 'CACHE_SHA.json']
    inputs = {k: sha((RUN/k).read_bytes()) for k in paths}
    result = dict(archive_sha256=ZIP_SHA, members=source, inputs=inputs,
                  gaussian_abs_error=gaussian_check(), teacher_forward_calls=0, spectra={})
    cfg = read('protocol.json')
    assert cfg['seed'] == 20261215 and not cfg['confirmation']
    with np.load(RUN/'SPECTRAL_TEMPLATES.npz') as ds, np.load(RUN/'P4_S_LOCAL.npz') as chain:
        for name in ('D-PSD', 'L-PSD'):
            spectral = template(ds[name])
            spectral.update(replay(name, ds[name], chain[name], cfg['fixed_sigma'],
                                   read('parents.json'), read('P4_S_DIAGNOSTICS.json'),
                                   ds.files.index(name)+1, read('CACHE_SHA.json'), inputs))
            result['spectra'][name] = spectral
    with args.output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
