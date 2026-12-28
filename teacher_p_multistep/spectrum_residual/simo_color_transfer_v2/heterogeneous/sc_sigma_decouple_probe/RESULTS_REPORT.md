# Sigma decouple probe report

## Result

Phase 0 passed the orthonormal-FFT Parseval unit test and the single-channel operator smoke test. The probe uses the relative epsilon rule, a static sigma anchor of 0.05, and records the clip sentinel. The probe remains blocked because no Actions input channel supplied recoverable single-channel waveforms, quiet-segment `S_nn(f)` arrays, or H1 waveforms.

All four variants are therefore sealed as `blocked_missing_waveforms`. No F1, root count, or LOH score is invented. The exact `S_nn(f)` update is implemented and smoke-tested in `run_probe.py`.

The SC-MC and Wsingle repro fields remain unset until the same reconstructed input package is available. The current data channel is `none`.

## Decision

The automatic decision is `unresolved` with a blocking data-recovery action. B1 versus B2 cannot be selected without the missing waveforms and quiet spectra. No weights are trained and no performance gain is claimed.

The main comparison remains restricted to gate 3 and `W/Mx/X`. `R` is stored only as an appendix. Gate 4 remains a diagnostic column.
