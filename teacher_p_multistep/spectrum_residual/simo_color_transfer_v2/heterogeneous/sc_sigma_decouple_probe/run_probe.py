"""Replay the frozen benchmarks, then run the registered two-stage experiment."""
import os
from contextlib import nullcontext
import numpy as np
import pandas as pd
from inspect_teacher import inspect_inputs
from runtime import (H, PRIMARY, RESULTS, VARIANTS, odd_control, read, save, sha)
from audit import aggregate, baseline_errors, stage_one

COLUMNS = ("panel uid spectrum batch case holdout method gate f1 matched unmatched "
           "loh_err weak weak_hit waveforms raw force Y S output H1").split()


def decouple(net, u, k, init, counts):
    eff = np.sqrt(np.median(k, axis=1, keepdims=True))
    c = eff / .05
    assert (c > 0).all()
    y = np.fft.rfft(u, norm="ortho")
    z = init.copy()
    for step in range(4):
        sigma = eff * .25**(step/3)
        level = sigma/c
        clipped = np.clip(level, .003, 1.)
        counts["sigma_steps"] += level.size
        counts["clipped"] += int(np.count_nonzero(clipped != level))
        assert not counts["clipped"] and np.allclose(level, level[0], rtol=1e-14, atol=0)
        x = c * odd_control(net, z/c, float(clipped[0, 0]), counts)
        var = sigma**2
        eps = 1e-12 * np.maximum(var, 1e-30)
        z = np.fft.irfft((var*y + k*np.fft.rfft(x, norm="ortho"))/(var+k+eps),
                         n=2048, norm="ortho")
        assert np.isfinite(z).all()
    return z, x


def denoise(net, u, k, baseline, counts):
    from adapter import wiener
    assert np.isfinite(k).all() and np.isfinite(u).all() and k.min() > 0
    s = np.sqrt((2*k.sum(1)-k[:, 0]-k[:, -1])/2048)
    d = k/s[:, None]**2
    d[np.max(abs(d-1), axis=1) < 1e-12] = 1.
    ws = wiener(u, s, d)
    if baseline:
        sc = odd_control(net, .03*u/s[:, None], .03, counts)*s[:, None]/.03
        return {"Wsingle": ws, "SC-MC": sc}
    return dict(zip(VARIANTS, (*decouple(net, u, k, u, counts),
                               *decouple(net, u, k, ws, counts)), strict=True))


def observe(b, part, item):
    pn, uid, site, x, force, modal, ck = item
    block = b.OLD/"artifacts"/part
    assert sha(block/"OK.json") == read(b.OLD/"MANIFEST.json")["blocks"][part]
    files = read(block/"OK.json")["files"]
    old = block/str(uid)
    simulated = pn == "Q"
    names = ["ledger.json", "calls.csv.gz"] + ([] if simulated else ["complex.npz"])
    for name in names:
        assert sha(old/name) == files[f"{uid}/{name}"], (part, uid, name)
    ledger = read(old/"ledger.json")
    ps = b.ps
    assert ledger["raw"] == ps.digest(x) and ledger["force"] == ps.digest(force)
    if simulated:
        src = read(b.OLD/"sources.json")["parents"][uid-645600]
        assert all(src[key] == ck[key] for key in ("clean", "force", "eigen", "shape"))
    calls = b.load(old, "calls")
    previous = b.load(H/"sc_joint_ema/artifacts"/part/str(uid), "calls")
    for w in PRIMARY + ([] if pn == "T" else ["R"]):
        for batch in "OV":
            jobs, log = b.shots(pn, uid, site, x, batch, 5, w)
            obs = np.stack([v for v, _ in jobs])
            S = b.quiet(pn, uid, batch, jobs, log)["L4"]
            def record(df):
                r, = df[(df.spectrum == w) & (df.batch == batch) & (df.db == 5)
                        & (df.cal == "L4") & (df.kind == "Added")].to_dict("records")
                return r
            r, sc = record(calls), record(previous)
            assert ps.digest(obs) == r["Y"] == sc["Y"], (part, uid, w, batch, "Y")
            assert ps.digest(S) == sc["S"] and r["case"] == sc["case"], (part, uid, w, batch, "S")
            assert S.shape == (*obs.shape[:-1], 1025)
            tag = dict(panel=pn, uid=uid, spectrum=w, batch=batch, case=int(r["case"]),
                       raw=ledger["raw"], force=ledger["force"], Y=r["Y"], S=sc["S"],
                       waveforms=obs.size//2048)
            yield (tag, obs.reshape(-1, 2048), S.reshape(-1, 1025), item, old)


def evaluate(b, net, data, baseline, counts, rows):
    tag, u, k, item, old = data
    pn, uid, _, x, force, modal, _ = item
    sim = pn == "Q"
    ps = b.ps
    signals = denoise(net, u, k, baseline, counts)
    bins = ps.grid(pn)
    freq = bins*(.25 if pn == "F" else 4.)
    X, F = ps.tx(x, bins), ps.tx(force, bins)
    base = x[:, :2] if sim else x
    with (nullcontext() if sim else np.load(old/"complex.npz")) as archive:
        for method, output in signals.items():
            assert np.isfinite(output).all()
            spectra = ps.tx(output.reshape(base.shape), bins)
            for i, j, h in (ps.p.folds[:1] if sim else ps.p.folds):
                a = ps.p.weighted(spectra, F, [i, j])
                counts["h1"] += 1
                peaks, _ = b.trace(a, freq, pn == "F")
                counts["plscf"] += 1
                for gate in (3, 4):
                    modes = peaks if gate == 3 else [v for v in peaks if v["orders"] >= 4]
                    fit, _, resolved = b.estimate_modes(modes, freq, a)
                    counts["lsfd"] += 1
                    if sim:
                        ref = modal[0]
                    else:
                        key = f"{tag['case']}_{h}_held"
                        ref = [dict(f=f, z=z, shape=v) for (f, z), v in
                               zip(archive[key+"_p"], archive[key+"_v"], strict=True)]
                    score, _, _, hits = b.grade(ref, resolved, .5 if pn == "F" else 8.)
                    weak = {n for n, v in enumerate(ref) if v.get("weak")}
                    rows.append(dict(tag, method=method, holdout=h, gate=gate,
                        f1=100*score["f1"], matched=score["J"], unmatched=score["unmatched"],
                        loh_err=b.err(fit*F[:, h, None, :], X[:, h]), weak=len(weak),
                        weak_hit=len(weak & hits), output=ps.digest(output), H1=ps.digest(a)))


def run():
    assert __debug__ and os.environ.get("GITHUB_ACTIONS") == "true"
    net, b, t0 = inspect_inputs()
    interface = read(RESULTS/"teacher_interface.json")
    counts = dict(forward=interface["forward"], h1=0, plscf=0, lsfd=0, clipped=0, sigma_steps=0,
                  training=0, teacher_updates=0, strict_single_channel=True)
    rows = []

    def finish(status):
        counts["status"] = status
        counts["clip_ratio"] = counts["clipped"]/counts["sigma_steps"] if counts["sigma_steps"] else None
        df = pd.DataFrame(rows, columns=COLUMNS)
        df.to_csv(RESULTS/"fold_scores.csv", index=False, lineterminator="\n")
        aggregate(df).to_csv(RESULTS/"probe_scores.csv", index=False, lineterminator="\n")
        save(RESULTS/"probe_status.json", counts)
        print(counts, flush=True)

    if net is None:
        return finish("blocked_missing_inputs")
    cache = []
    for part, items in [("T0", t0), ("T1", b.preparation("T1"))]:
        assert len(items) == 3
        for item in items:
            print("Baseline", part, item[1], flush=True)
            for data in observe(b, part, item):
                evaluate(b, net, data, True, counts, rows)
                cache.append(data)
    scores = aggregate(pd.DataFrame(rows))
    errors = baseline_errors(scores)
    print("Gate 3 replay", errors, flush=True)
    counts.update(errors)
    if max(errors.values()) >= .05:
        return finish("blocked_baseline_mismatch")
    for data in cache:
        print("Stage 1", data[0]["uid"], data[0]["spectrum"], data[0]["batch"], flush=True)
        evaluate(b, net, data, False, counts, rows)
    if not stage_one(aggregate(pd.DataFrame(rows))):
        return finish("completed_stage1_stop_b2")
    for part in [f"Q{i:02}" for i in range(12)] + [f"F{i}" for i in range(4)]:
        print("Stage 2", part, flush=True)
        items = ([b.parent(80700+int(part[1:]), i) for i in range(8)]
                 if part.startswith("Q") else b.preparation(part))
        assert len(items) == (8 if part.startswith("Q") else 4)
        for item in items:
            for data in observe(b, part, item):
                evaluate(b, net, data, False, counts, rows)
    finish("completed_full")


if __name__ == "__main__":
    run()
