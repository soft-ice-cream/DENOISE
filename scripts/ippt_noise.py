"""Cache-only IPPT measurement consistency and conditional pretrigger budget. No model, no simulated noise."""
from pathlib import Path
import numpy as np, csv, hashlib, json
p=Path("outputs/ippt"); dest=p/'noise'
lab=p/'predict/lab.npz'
sha=hashlib.sha256(lab.read_bytes()).hexdigest()
assert sha=="ac017da65856ae4b2f76f4491f1d32cd8b17cd76b5a34cdd077960550802c142"
data=np.load(lab,allow_pickle=False)
meta=json.loads((p/'predict/manifest.json').read_text())
assert sha==meta['hash']
g=meta['groups']
assert list(data['names'])==[f'E{i}Z_{o}_Test_{r}.txt' for r in [1,2,3] for i in range(1,5) for o in g[0]+g[1]]
def read(t):
    with (p/t).open() as h:return list(csv.DictReader(h))
def write(t,rows):
    with (dest/t).open('w') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
archived=read('unified/comparisons.csv')
def go(key):return data[key].reshape(3,4,21,2048)
Y=go('raw'); N=Y.shape[-1];S=data['noise'].reshape(Y.shape[:-1])
snr=20*np.log10(Y.std(axis=-1)/S)
np.testing.assert_allclose(snr.flatten(),[-20*np.log10(float(t['pre_ratio'])) for t in read('predict/input.csv')],atol=1e-9,rtol=0)
def q(x):return np.percentile(x,[0,25,50,75,100]).tolist()
def fft(z):return np.fft.rfft(z)[...,40:301]
F=fft(go('force'))
mtd=['raw','P1','P4','PC']
H={k:fft(go(k))/F for k in mtd}
norm=np.linalg.norm
rows=[];changes=[];bands=[]
ff=np.arange(160,1201,4)
for i in range(3):
    other=np.arange(3)!=i
    power=abs(F)**2
    W=power[other]/power[other].sum(0)
    ref=(W*H['raw'][other]).sum(0)
    # Error in FRF difference: a_test/F_test - sum_j a_j * F_j^*/sum |F|^2 .
    coef=np.empty_like(power)
    coef[i]=1/abs(F[i])
    coef[other]=abs(F[other])/power[other].sum(0)
    expected=N*((coef*S[...,None])**2).sum(0)
    # Deterministic worst-case bound if every record's RMS error <= pretrigger std.
    # Positive interior frequencies only. For each channel sum the three bounds first.
    upper=(N/np.sqrt(2)*S*coef.max(-1)).sum(0)
    for j in range(4):
        for a,b in [(0,12),(12,21)]:
            k=(j,slice(a,b)); n=b-a
            assert np.all(F[i][k]==F[i][k][0])
            sig=snr[i][k]
            r=ref[k];h=H['raw'][i][k];e=h-r;d=norm(r)
            head=dict(test=i+1,excitation=j+1,channels=n)
            rawerr=norm(e)/d
            scale=np.vdot(r,h).real/d**2
            rows.append(dict(**head,snr_median=np.median(sig),raw=rawerr,
                white=np.sqrt(expected[k].sum())/d,any_spectrum_bound=norm(upper[k])/d,
                magnitude_fraction=norm(abs(h)-abs(r))**2/norm(e)**2,
                phase_fraction=1-norm(abs(h)-abs(r))**2/norm(e)**2,
                scale=scale,scale_energy=(scale-1)**2/rawerr**2,after_scale=norm(h-scale*r)/d,
                last_fifth_rms_ratio=norm(Y[i][k][:,-410:])/norm(Y[i][k])*np.sqrt(N/410)))
            for lo,hi in [(160,400),(400,800),(800,1204)]:
                ix=(ff>=lo)&(ff<hi)
                bands.append(dict(**head,lo=lo,hi=hi-4,ref_energy=norm(r[:,ix])**2/d**2,
                    diff_energy=norm(e[:,ix])**2/d**2,normalized=norm(e[:,ix])/norm(r[:,ix]),
                    share=norm(e[:,ix])**2/norm(e)**2))
            for arm in mtd:
                mod=H[arm][i][k]
                err=norm(mod-r)/d
                old=[t for t in archived if t['kind']=='SIMO'+str(n) and t['fold']==str(i+1) and t['input']==str(j+1) and t['arm']==arm and t['Hz']=='8']
                assert len(old)==1 and abs(err-float(old[0]['err']))<1e-10
                if arm=='raw':continue
                delta=mod-h; cap=norm(delta)/d
                alignment=np.vdot(-e,delta).real/(norm(e)*norm(delta))
                assert abs(err**2-(rawerr**2+cap**2-2*alignment*cap*rawerr))<1e-10
                changes.append(dict(**head,arm=arm,raw=rawerr,actual=err,reduction=rawerr-err,
                    max_reduction_bound=cap,step_over_gap=cap/rawerr,alignment=alignment))
write('budget.csv',rows);write('movement.csv',changes);write('frequency.csv',bands)
def avg(a,k):return float(np.mean([t[k] for t in a]))
def means(a,keys):return {k:avg(a,k) for k in keys.split()}
stats=dict(sha=sha,snr_min_q1_med_q3_max=q(snr),n=len(rows),
    means=means(rows,'raw white any_spectrum_bound magnitude_fraction phase_fraction scale_energy after_scale last_fifth_rms_ratio'),
    max_bound_over_gap=max(t['any_spectrum_bound']/t['raw'] for t in rows),
    bound_over_gap=q([t['any_spectrum_bound']/t['raw'] for t in rows]),
    change={},bands={},excitation={})
for m in mtd[1:]:
    z=[r for r in changes if r['arm']==m]
    stats['change'][m]=dict(**means(z,'actual reduction max_reduction_bound step_over_gap alignment'),
        better=int(sum(t['reduction']>0 for t in z)))
for lo in (160,400,800):
    stats['bands'][lo]=means([t for t in bands if t['lo']==lo],'share normalized ref_energy')
for j in range(1,5):
    stats['excitation'][j]=means([t for t in rows if t['excitation']==j],'raw white any_spectrum_bound')
assert len(rows)==24 and len(changes)==72 and abs(sum(d['share'] for d in stats['bands'].values())-1)<1e-10
assert all(np.isfinite(list(d.values())).all() for d in rows+bands)
text=json.dumps(stats,indent=2,allow_nan=False)
print(text)
(dest/'stats.json').write_text(text)
pcts=lambda v:f'{v*100:.5f}%'
s=stats['means']
report=f"""# IPPT | Measurement floor and repeatability

All results are post hoc on [the same 252 accelerance records](../predict/manifest.json) and the [unified modal run](../unified/summary.csv). No inference, no injected noise. Input archive SHA-256 {sha}.

**The measured pretrigger scale is too small to explain the repeat gap if it persists unchanged.** Median full-window response SD / pretrigger SD = {np.median(snr):.2f} dB. The pretrigger was only 192/65536 s, resampled separately to 24 values and demeaned. It does not cover low frequencies well and does not measure impact-time disturbances. Do not call this a calibrated SNR.

Mean relative complex FRF gap = {pcts(s['raw'])}. The mean white-noise RMS contribution under the fixed-force model is {pcts(s['white'])}. Even allowing arbitrary spectra and dependence, the mean upper bound conditional on RMS no larger than the pretrigger estimate in each record is {pcts(s['any_spectrum_bound'])}. The largest bound/gap over 24 groups is {pcts(stats['max_bound_over_gap'])}. These bounds do not cover force errors or changes in vibration conditions.

## Frozen assumptions and definitions

Use 24 groups (4 excitation DOFs, 3 held-out tests, 2 shared-force groups of 9 or 12 outputs) and the same 261 positive frequencies from 160 to 1200 Hz. Each group counts once. Three-fold references overlap. All 96 group/method gaps reproduce the archive to absolute tolerance 1e-10. Frequency bands are exploratory.

* H = Y/F for the test strike. R = sum(Y_j conj(F_j)) / sum(|F_j|²) using the two other raw tests. All matrix norms below are Frobenius. Gap = ||H-R||/||R||. No clean truth.
* The error multiplier magnitudes c at each bin are 1/|F| for the test and |F_j|/sum(|F_j|²) for each reference strike. For independent white output errors with respective pretrigger SDs s_j and fixed forces, expected squared error per bin = N sum(c_j² s_j²), N=2048. Sum over channels and bins, take the square root, divide by observed ||R||. This plug-in scale is not the expectation of a random ratio.
* For arbitrary real output error sequences whose individual whole-record RMS does not exceed s_j, Parseval bounds the positive non-DC/non-Nyquist norm by N s_j / sqrt(2). Multiply by the maximum c_j over the band, sum over the three strikes per channel, combine channels in quadrature and divide by observed ||R||. The bound concerns only the output noise term in the difference.
* The exact squared complex gap equals the squared magnitude difference plus 2|H||R|(1-cos(phase difference)), summed over bins and outputs. The latter accounts for {pcts(s['phase_fraction'])} on average. This is a geometric split, not a diagnosis of phase errors.
* In budget.csv, scale is the best common real gain fitting H by scale times R. scale_energy is its explained fraction of squared discrepancy, not a causal estimate. The mean fraction is {pcts(s['scale_energy'])}. The last fifth RMS relative to whole-record RMS averages {pcts(s['last_fifth_rms_ratio'])}, with no separation of vibration and noise.
* In frequency.csv, share is each band's fraction of group squared discrepancy. normalized is relative to the band's reference norm. In movement.csv, alignment is the real cosine of the complex correction with R-H. The reverse triangle inequality caps the possible gap reduction at ||H_processed-H||/||R||. This constrains the observed step size only, not the best possible denoiser.

|Method|Mean gap|Change magnitude / reference|Actual reduction in pp|Groups improving|
|---|---:|---:|---:|---:|
"""
for m,d in stats['change'].items():
    report+=f"|{m}|{pcts(d['actual'])}|{pcts(d['max_reduction_bound'])}|{100*d['reduction']:+.6f}|{d['better']}/24|\n"
(dest/'README.md').write_text(report)
