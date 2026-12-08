"""Publish the fixed Stage 3 Teacher P VE sampler as a waveform-only API."""

from operator import index

import numpy as np
import torch

from teacher_p.model import SAMPLES, SIGMA_MAX, SIGMA_MIN, TeacherP, _inference_context


STEPS = 4
RHO = 1
STOP = 0.015
ETA = 0.5
DRAWS = 4
SEED = 202601
BATCH = 32


def predict(model: TeacherP, y, sigma, *, rng_index=0, return_nfe=False):
    """Denoise normalized acceleration with the locked full-length four-step sampler.

    Accept one waveform or a batch, and one positive normalized sigma per waveform
    or a scalar sigma. The optional NFE counts actual Teacher P forward calls.
    """
    raw, noise = np.asarray(y), np.asarray(sigma)
    if np.iscomplexobj(raw) or np.iscomplexobj(noise):
        raise ValueError("Expected real acceleration and noise standard deviations")
    single = raw.ndim == 1
    if single:
        raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[1] != SAMPLES or not len(raw):
        raise ValueError("Expected a 2048-sample record or a nonempty batch")
    raw = raw.astype(np.float32, copy=False)
    noise = np.full(len(raw), noise, dtype=np.float32) if noise.ndim == 0 else noise.astype(np.float32)
    if noise.shape != (len(raw),) or not np.isfinite(raw).all() or not np.all(np.isfinite(noise) & (noise > 0)):
        raise ValueError("Expected finite normalized waveforms and one positive sigma per record")
    rng_index = index(rng_index)
    if rng_index < 0:
        raise ValueError("rng_index must be nonnegative")
    if model.templates.dtype != torch.float32 or model.training:
        raise ValueError("Expected the published teacher in FP32 evaluation mode")

    valid = (noise >= SIGMA_MIN) & (noise <= SIGMA_MAX)
    one_step = valid & (noise <= STOP)
    active = np.flatnonzero(valid & ~one_step)
    output = raw.copy()
    nfe = np.zeros(len(raw), dtype=np.int16)
    if one_step.any():
        output[one_step] = model.predict(raw[one_step], noise[one_step])
        nfe[one_step] = 1
    if len(active):
        output[active] = _sample(model, raw, noise, active, rng_index)
        nfe[active] = STEPS * DRAWS
    if not np.isfinite(output).all():
        raise ArithmeticError("Nonfinite frozen teacher prediction")
    if single:
        return (output[0], int(nfe[0])) if return_nfe else output[0]
    return (output, nfe) if return_nfe else output


def _sample(model, raw, noise, active, rng_index):
    device = model.templates.device
    average = np.zeros((len(active), SAMPLES), dtype=np.float64)

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    with _inference_context(device):
        ramp = torch.linspace(0, 1, STEPS, device=device, dtype=torch.float32)[:, None]
        for draw in range(DRAWS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, rng_index, draw]))
            innovations = rng.standard_normal((STEPS - 1, len(active), SAMPLES), dtype=np.float32)
            for start in range(0, len(active), BATCH):
                end = min(start + BATCH, len(active))
                rows = active[start:end]
                state = tensor(raw[rows])
                initial = tensor(noise[rows])
                roots = initial.pow(1 / RHO)
                schedule = (roots + ramp * (STOP ** (1 / RHO) - roots)).pow(RHO)
                schedule[0], schedule[-1] = initial, STOP
                for step, sd in enumerate(schedule):
                    prediction = model(state, sd)[-1]
                    if step == STEPS - 1:
                        average[start:end] += prediction.cpu().numpy()
                        break
                    next_sd = schedule[step + 1]
                    ratio = next_sd / sd
                    tau = ETA * next_sd * (1 - ratio.square()).clamp_min(0).sqrt()
                    residual = (next_sd.square() - tau.square()).clamp_min(0).sqrt() / sd
                    innovation = tensor(innovations[step, start:end])
                    state = prediction + residual[:, None] * (state - prediction) + tau[:, None] * innovation
    return average / DRAWS
