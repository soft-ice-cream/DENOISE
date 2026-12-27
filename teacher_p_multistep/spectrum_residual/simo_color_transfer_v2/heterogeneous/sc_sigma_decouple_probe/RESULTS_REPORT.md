# Sigma decouple probe report

## Result

Phase 0 passed the orthonormal-FFT Parseval unit test and the single-channel operator smoke test. The native Teacher P interface exposes arbitrary legal sigma values and the published four-step sampler. The probe is still blocked because the sealed `sc_joint_ema` checkout contains calls, scores and pole vectors but no recoverable single-channel waveforms or quiet-segment `S_nn(f)` arrays.

All four variants are therefore sealed as `blocked_missing_waveforms`. No F1, root count, or LOH score is invented. The exact `S_nn(f)` update is implemented and smoke-tested in `run_probe.py`.

## Decision

The automatic decision is `unresolved` with a blocking data-recovery action. B1 versus B2 cannot be selected without the missing waveforms and quiet spectra. No weights are trained and no performance gain is claimed.

The main comparison remains restricted to gate 3 and `W/Mx/X`. `R` is stored only as an appendix. Gate 4 remains a diagnostic column.
