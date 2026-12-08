# Teacher P four-step inference

This package adds the locked v1.0.3 four-step sampler to the original frozen `teacher_p` model. It reuses the EMA, physical heads and template bank from that package.

| Setting | Value |
|---|---:|
| Acquisition grid | 512 Hz, 2048 samples |
| Sampler | VE, full-length isotropic Gaussian innovations |
| Steps per trajectory | 4 |
| Schedule exponent | 1 |
| Normalized stopping sigma | 0.015 |
| Stochasticity η | 0.5 |
| Independent trajectories averaged | 4 |
| Observation anchor | 0 |

Run from the repository root with NumPy and PyTorch installed. The confirmation run used CUDA FP32 with TF32 and autocast disabled. Load the original teacher with its existing loader.

```python
from teacher_p import ACCELERATION_SCALE, load_model
from teacher_p_multistep import predict

model = load_model(device="cuda")
estimated, nfe = predict(
    model,
    acceleration / ACCELERATION_SCALE,
    noise_std / ACCELERATION_SCALE,
    rng_index=0,
    return_nfe=True,
)
denoised_acceleration = estimated * ACCELERATION_SCALE
```

The acceleration input can be a single `(2048,)` record or a `(B, 2048)` batch. Supply a positive scalar noise standard deviation or a `(B,)` array. The output has the same shape and normalized units as the input.

The network runs zero times when normalized σ is outside `[0.003, 1]`. It returns the input waveform in that case. For `0.003 ≤ σ ≤ 0.015`, it uses one call to the original one-step teacher. The four-step route uses 16 network calls per active record.

The seed schedule uses `(202601, rng_index, draw_index)`. Preserve record order, grouping and `rng_index` when reproducing a run. The confirmation run used `rng_index = 1000 + 2 * shard_index + level_index`, with level indices `0` for 10 dB and `1` for 20 dB.

The locked configuration improved 10 dB near-mode recovery on the 2,048-record synthetic confirmation slice from 957 to 1,231 records. The paired increase was 13.38 percentage points (95% CI 10.89–15.82). The evaluated scope was offline inference on the stated acquisition grid.
