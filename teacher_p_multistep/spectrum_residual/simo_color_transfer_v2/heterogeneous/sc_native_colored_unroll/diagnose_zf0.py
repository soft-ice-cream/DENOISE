"""T-only evaluation. Reference spectra enter diagnostics after inference, never denoising."""
import os
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
from probe3k import csv, LOG, OUT
from runtime import read, save, sha, PRIMARY
from audit import aggregate, baseline_errors

D = OUT/"ablation3k"
BASE = "B2-Base_outZ"
METHODS = ("Wsingle", "SC-MC", "zf0_only", BASE)
KEY = ["uid", "spectrum", "batch", "holdout", "gate"]


def tail():
    log = csv(LOG)
    result = {}
    for arm, weight in (("B2-Base", 0.), ("B2-Full", .05)):
        rows = log[(log.arm==arm) & (log.step>2900)]
        assert list(rows.step)==list(range(2901, 3001))
        avg = rows[["L_wave","L_stft","L_ripple","grad_norm","loss"]].mean()
        result[arm] = dict(avg.to_dict(), weighted_ripple=weight*avg.L_ripple,
                           fraction_of_mean_loss=weight*avg.L_ripple/avg.loss)
    return result


def hard_entry(y, psd):
    from model import scale, spectrum, wave
    sigma = scale(psd)
    yf = spectrum(y/sigma)
    noise = psd/sigma.square()
    power = yf.abs().square()
    return sigma*wave(yf*((power-noise).relu()/(power+1e-8)))


def describe(values):
    amp, normalized = np.concatenate(values, axis=1)
    a, b = np.quantile(amp,[.5,.99])
    m, h = np.quantile(normalized,[.5,.99])
    return dict(n=len(amp), raw_p50=a, raw_p99=b, raw_ratio=b/a if a>0 else None,
                p50=m, p99=h, p99_p50=h/m if m>1e-6 else None,
                near_zero_fraction=float(np.mean(normalized<=1e-6)))


def validate(folds):
    assert folds.panel.eq("T").all() and len(folds)==864
    assert set(folds.method)==set(METHODS)
    old = csv(OUT/"probe3k/folds.csv")
    fields = ["raw","force","Y","S","case"]
    for method in METHODS:
        ref = "Wsingle" if method=="zf0_only" else method
        old_rows = old[old.method==ref].set_index(KEY).sort_index()
        rows = folds[folds.method==method].set_index(KEY).sort_index()
        assert rows.index.is_unique and len(rows)==216
        pd.testing.assert_frame_equal(rows[fields],old_rows[fields])
        if method!="zf0_only":
            np.testing.assert_allclose(rows[["f1","matched","unmatched","loh_err"]],
                                       old_rows[["f1","matched","unmatched","loh_err"]],atol=1e-8,rtol=0)
    scores = aggregate(folds).drop(columns="weak_pct")
    assert scores.n.eq(36).all() and np.isfinite(scores.select_dtypes("number")).all().all()
    errors = baseline_errors(scores)
    assert max(errors.values())<.05
    return scores, errors


def run():
    import torch
    import eval_ema as e
    from model import NativeColoredUnrollNet
    assert os.environ["GITHUB_ACTIONS"]=="true"
    b = e.runtime.backend()
    b.ps.cases = lru_cache(maxsize=2)(b.ps.cases)
    teacher = e.runtime.frozen()
    basefile = e.PROBE/"B2-Base-ema-s0-step3000.pt"
    assert sha(basefile)==read(e.PROBE/"B2-Base.json")["sha256"]
    net = NativeColoredUnrollNet()
    net.load_state_dict(torch.load(basefile, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False)
    bins = b.ps.grid("T")
    samples = {w:{m:[] for m in METHODS} for w in PRIMARY}
    counts = dict(forward=0,h1=0,plscf=0,lsfd=0)
    rows = []
    original = e.run_probe.denoise

    @torch.inference_mode()
    def predict(teacher, u, k, baseline, counts):
        outputs = original(teacher,u,k,True,counts)
        y, noise = torch.tensor(u,dtype=torch.float32), torch.tensor(k,dtype=torch.float32)
        outputs["zf0_only"] = hard_entry(y,noise).double().numpy()
        outputs[BASE] = torch.cat([net(a,s) for a,s in zip(y.split(8),noise.split(8),strict=True)]).double().numpy()
        return outputs

    for part in ("T0","T1"):
        for item in b.preparation(part):
            for data in e.observe(b,part,item):
                tag,u,k,_,_ = data
                out = predict(teacher,u,k,True,counts)
                # A common weak-response mask on pre-addition T records. No choice uses a model output.
                reference = item[3].reshape(u.shape)
                clean = np.fft.rfft(reference,norm="ortho")[:,bins]
                power = k[:,bins]
                mask = abs(clean)**2 < .05*power
                for name,signal in out.items():
                    amp = abs(np.fft.rfft(signal,norm="ortho")[:,bins])[mask]
                    samples[tag["spectrum"]][name].append(np.stack([amp,amp/np.sqrt(power[mask])]))
                try:
                    e.run_probe.denoise = lambda signals,*unused: signals
                    e.evaluate(b,out,data,True,counts,rows)
                finally:
                    e.run_probe.denoise = original
            print(part,item[1],counts,flush=True)
    df = pd.DataFrame(rows,columns=e.COLUMNS)
    scores,errors = validate(df)
    background = {w:{m:describe(samples[w][m]) for m in METHODS} for w in PRIMARY}
    background["pooled"] = {m:describe([x for w in PRIMARY for x in samples[w][m]]) for m in METHODS}
    D.mkdir(exist_ok=True)
    df.to_csv(D/"diagnostic_folds.csv",index=False,lineterminator="\n")
    save(D/"zf0_diag.json",dict(training=0, source=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"],
         counts=counts, errors=errors, scores=scores.to_dict("records"), background=background,
         background_rule="T grid, abs(ortho FFT of pre-addition x)^2 < 0.05 * L4. Pool bins once per waveform. p50/p99 are amplitudes divided by sqrt(L4); ratio null for p50 <= 1e-6.",
         grid=[int(i) for i in bins],last_100=tail(),base_ema_sha256=sha(basefile),
         log_sha256=sha(LOG),folds_sha256=sha(D/"diagnostic_folds.csv")))
    print(scores.to_string(index=False),background["pooled"],tail(),flush=True)


def verify():
    diag=read(D/"zf0_diag.json")
    scores,errors=validate(csv(D/"diagnostic_folds.csv"))
    pd.testing.assert_frame_equal(scores,pd.DataFrame(diag["scores"])[scores.columns])
    assert diag["training"]==0 and diag["errors"]==errors and diag["last_100"]==tail()
    assert diag["folds_sha256"]==sha(D/"diagnostic_folds.csv")
    assert diag["log_sha256"]==sha(LOG)
    assert diag["counts"]==dict(forward=2592,h1=432,plscf=432,lsfd=864)
    for w in PRIMARY+["pooled"]:
        stats=diag["background"][w]
        assert len({stats[m]["n"] for m in METHODS})==1
        assert all(0<=v["p50"]<=v["p99"] and v["n"]>0 for v in stats.values())
    print("Verified diagnostic",errors,flush=True)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Assertions required")
    if sys.argv[1]=="diagnose": run()
    verify()
