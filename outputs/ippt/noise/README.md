# IPPT | Measurement floor and repeatability

All results are post hoc on [the same 252 accelerance records](../predict/manifest.json) and the [unified modal run](../unified/summary.csv). No inference, no injected noise. Input archive SHA-256 ac017da65856ae4b2f76f4491f1d32cd8b17cd76b5a34cdd077960550802c142.

**The measured pretrigger scale is too small to explain the repeat gap if it persists unchanged.** Median full-window response SD / pretrigger SD = 74.31 dB. The pretrigger was only 192/65536 s, resampled separately to 24 values and demeaned. It does not cover low frequencies well and does not measure impact-time disturbances. Do not call this a calibrated SNR.

Mean relative complex FRF gap = 20.56700%. The mean white-noise RMS contribution under the fixed-force model is 0.02342%. Even allowing arbitrary spectra and dependence, the mean upper bound conditional on RMS no larger than the pretrigger estimate in each record is 0.11538%. The largest bound/gap over 24 groups is 2.28300%. These bounds do not cover force errors or changes in vibration conditions.

## Frozen assumptions and definitions

Use 24 groups (4 excitation DOFs, 3 held-out tests, 2 shared-force groups of 9 or 12 outputs) and the same 261 positive frequencies from 160 to 1200 Hz. Each group counts once. Three-fold references overlap. All 96 group/method gaps reproduce the archive to absolute tolerance 1e-10. Frequency bands are exploratory.

* H = Y/F for the test strike. R = sum(Y_j conj(F_j)) / sum(|F_j|²) using the two other raw tests. All matrix norms below are Frobenius. Gap = ||H-R||/||R||. No clean truth.
* The error multiplier magnitudes c at each bin are 1/|F| for the test and |F_j|/sum(|F_j|²) for each reference strike. For independent white output errors with respective pretrigger SDs s_j and fixed forces, expected squared error per bin = N sum(c_j² s_j²), N=2048. Sum over channels and bins, take the square root, divide by observed ||R||. This plug-in scale is not the expectation of a random ratio.
* For arbitrary real output error sequences whose individual whole-record RMS does not exceed s_j, Parseval bounds the positive non-DC/non-Nyquist norm by N s_j / sqrt(2). Multiply by the maximum c_j over the band, sum over the three strikes per channel, combine channels in quadrature and divide by observed ||R||. The bound concerns only the output noise term in the difference.
* The exact squared complex gap equals the squared magnitude difference plus 2|H||R|(1-cos(phase difference)), summed over bins and outputs. The latter accounts for 45.57766% on average. This is a geometric split, not a diagnosis of phase errors.
* In budget.csv, scale is the best common real gain fitting H by scale times R. scale_energy is its explained fraction of squared discrepancy, not a causal estimate. The mean fraction is 4.23979%. The last fifth RMS relative to whole-record RMS averages 33.49620%, with no separation of vibration and noise.
* In frequency.csv, share is each band's fraction of group squared discrepancy. normalized is relative to the band's reference norm. In movement.csv, alignment is the real cosine of the complex correction with R-H. The reverse triangle inequality caps the possible gap reduction at ||H_processed-H||/||R||. This constrains the observed step size only, not the best possible denoiser.

|Method|Mean gap|Change magnitude / reference|Actual reduction in pp|Groups improving|
|---|---:|---:|---:|---:|
|P1|20.56397%|0.06991%|+0.003038|17/24|
|P4|20.56669%|0.07275%|+0.000317|14/24|
|PC|20.56556%|0.09681%|+0.001448|12/24|
