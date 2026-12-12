"""Unconditional, noise-level-conditioned score learning for modal waveforms.

Original reference implementation accompanying the Chinese training guide.
It trains a denoiser/score only; no posterior or generative sampler is included.
Dependencies: Python 3.10+, NumPy, PyTorch 2.4+. Only trusted checkpoints may be loaded.
"""
from __future__ import annotations
import argparse
import copy
import errno
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize before touching the destination; reject NaN/Infinity explicitly.
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except OSError as exc:
                # Windows readers can briefly deny replacement of the destination.
                transient = (getattr(exc, "winerror", None) in (5, 32, 33)
                             or (getattr(exc, "winerror", None) is None
                                 and exc.errno in (errno.EACCES, errno.EBUSY)))
                if not transient or attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def update_status(root: Path, **changes: Any) -> None:
    path = root / "status.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    state.update(changes)
    state["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, state)


def record_failure(root: Path, exc: Exception, total_steps: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    detail = {"type": type(exc).__name__, "message": str(exc),
              "traceback": traceback.format_exc(),
              "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    # Each diagnostic is best effort; secondary write failures cannot replace the
    # original training exception, which the caller re-raises with its traceback.
    for label, action in (
        ("error.json", lambda: write_json(root / "error.json", detail)),
        ("status.json", lambda: update_status(root, state="failed", pid=os.getpid(),
                                               total_steps=total_steps, error=detail)),
    ):
        try:
            action()
        except Exception as secondary:
            print(f"Failed to write {label} while handling {type(exc).__name__}: {secondary}",
                  file=sys.stderr, flush=True)
    try:
        from summarize_run import summarize
        summarize(root)
    except Exception as secondary:
        print(f"Failed to write summary.json while handling {type(exc).__name__}: {secondary}",
              file=sys.stderr, flush=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_config(c: dict) -> None:
    d, n, t = c["data"], c["noise"], c["train"]
    if d["n"] % (2 ** (len(c["model"]["multipliers"]) - 1)):
        raise ValueError("data.n must be divisible by the total downsampling factor")
    if not (0 < n["min"] < n["max"] and n["log_std"] > 0):
        raise ValueError("Invalid noise range")
    if not (0 < n["uniform_fraction"] < 1):
        raise ValueError("uniform_fraction must lie strictly between 0 and 1")
    if min(t["micro_batch"], t["accumulation"], t["steps"]) < 1:
        raise ValueError("Batch sizes and steps must be positive")
    if not all(n["min"] <= s <= n["max"] for s in c["eval"]["sigmas"]):
        raise ValueError("Evaluation sigmas must lie in the trained range")
    if not (0 < d["f_min"] < d["f_max"] < 0.5 * d["fs"]):
        raise ValueError("Frequencies must lie below Nyquist")
    if not 0 <= d["null_probability"] < 1:
        raise ValueError("Invalid null_probability")
    if d["kind"] not in ("modal", "gaussian"):
        raise ValueError("data.kind must be modal or gaussian")
    if t.get("target_mode", "dsm") not in ("dsm", "oracle_target"):
        raise ValueError("train.target_mode must be dsm or oracle_target")
    if t.get("target_mode") == "oracle_target" and d["kind"] != "gaussian":
        raise ValueError("oracle_target requires data.kind=gaussian")
    if t.get("init_from_ema") and d["kind"] != "gaussian":
        raise ValueError("EMA initialization here is restricted to the Gaussian diagnostic")
    if not (0 < d["zeta_min"] < d["zeta_max"] < 1):
        raise ValueError("This implementation assumes underdamped modes")

    # Reject misspelled / invalid settings before allocating models or training.
    def positive(value, name):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    def positive_int(value, name):
        positive(value, name)
        if int(value) != value:
            raise ValueError(f"{name} must be an integer")
    for key in ("n", "m_min", "m_max", "normalization_samples"):
        positive_int(d[key], "data." + key)
    if d["m_min"] > d["m_max"]:
        raise ValueError("m_min must not exceed m_max")
    for key in ("fs", "decay_span_min", "decay_span_max", "amplitude_min", "amplitude_max", "relative_amplitude_min"):
        positive(d[key], "data." + key)
    if d["decay_span_min"] >= d["decay_span_max"] or d["amplitude_min"] >= d["amplitude_max"]:
        raise ValueError("Invalid decay-span or amplitude bounds")
    if d["relative_amplitude_min"] > 1:
        raise ValueError("relative_amplitude_min must not exceed 1")
    for key in ("close_pair_probability", "weak_mode_probability"):
        if not 0 <= d[key] <= 1:
            raise ValueError(f"{key} must lie in [0,1]")
    for split in ("train", "val", "test"):
        positive_int(d["families"][split], "data.families." + split)
    if t["precision"] not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be exactly fp32, bf16, or fp16")
    for key in ("steps", "micro_batch", "accumulation", "eval_every", "log_every"):
        positive_int(t[key], "train." + key)
    for key in ("lr", "clip_grad", "ema_half_life_samples"):
        positive(t[key], "train." + key)
    if not math.isfinite(t["weight_decay"]) or t["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if not (0 < t["lr_final_fraction"] <= 1):
        raise ValueError("lr_final_fraction must lie in (0,1]")
    if not isinstance(t["warmup"], int) or not 0 <= t["warmup"] <= t["steps"]:
        raise ValueError("warmup must be an integer between 0 and steps")
    if t["min_snr_gamma"] is not None:
        positive(t["min_snr_gamma"], "train.min_snr_gamma")
    for key in ("samples", "batch"):
        positive_int(c["eval"][key], "eval." + key)
    if not c["eval"]["sigmas"]:
        raise ValueError("eval.sigmas must not be empty")
    m = c["model"]
    positive_int(m["base"], "model.base")
    positive_int(m["embedding"], "model.embedding")
    if m["embedding"] % 2:
        raise ValueError("model.embedding must be even")
    if not m["multipliers"]:
        raise ValueError("model.multipliers must not be empty")
    for value in m["multipliers"]:
        positive_int(value, "model.multipliers")
    positive_int(m["attention_heads"], "model.attention_heads")
    if m["attention"] and (m["base"] * m["multipliers"][-1]) % m["attention_heads"]:
        raise ValueError("Bottleneck channels must be divisible by attention_heads")
    if not 0 <= m["dropout"] < 1:
        raise ValueError("dropout must lie in [0,1)")
    if d["kind"] == "gaussian":
        freqs, decays = d["oracle_frequencies"], d["oracle_decays"]
        if not freqs or len(freqs) != len(decays):
            raise ValueError("Oracle frequencies/decays must have equal nonzero length")
        if not all(math.isfinite(f) and 0 < f < d["fs"] / 2 for f in freqs):
            raise ValueError("Oracle frequencies must lie strictly below Nyquist")
        if not all(math.isfinite(a) and a >= 0 for a in decays):
            raise ValueError("Oracle decays must be finite and nonnegative")
        if not math.isfinite(d["oracle_residual_std"]) or d["oracle_residual_std"] < 0:
            raise ValueError("oracle_residual_std must be finite and nonnegative")
        if d["n"] <= 2 * len(freqs):
            raise ValueError("Gaussian directional metrics require n > 2 * number of modes")
        if len(set(zip(freqs, decays))) != len(freqs):
            raise ValueError("Duplicate oracle basis functions make directional metrics invalid")


def modal_bank(d: dict, count: int, seed: int) -> list[dict]:
    """A family fixes frequencies/decay rates; draws vary amplitudes and phases."""
    rng = np.random.default_rng(seed)
    duration = d["n"] / d["fs"]
    bank: list[dict] = []
    for family in range(count):
        m = int(rng.integers(d["m_min"], d["m_max"] + 1))
        close = bool(m >= 2 and rng.random() < d["close_pair_probability"])
        for _ in range(10000):
            # A declared 50:50 mixture, not a physical law.
            f = np.where(rng.random(m) < 0.5,
                         rng.uniform(d["f_min"], d["f_max"], m),
                         np.exp(rng.uniform(np.log(d["f_min"]), np.log(d["f_max"]), m)))
            f.sort()
            if m == 1 or np.min(np.diff(f)) >= 4.0 / duration:
                break
        else:
            raise ValueError("Unable to draw separated modal frequencies; widen frequency range")
        if close:
            idx = int(rng.integers(0, m - 1))
            gap = rng.uniform(0.5 / duration, 4.0 / duration)
            f[idx + 1] = f[idx] + gap
            if f[idx + 1] >= d["f_max"]:
                # Resample a feasible pair instead of clipping onto a boundary.
                anchor_f = rng.uniform(d["f_min"], d["f_max"] - gap)
                f[idx], f[idx + 1] = anchor_f, anchor_f + gap
            f.sort()
        omega = 2 * np.pi * f
        lower = np.maximum(d["decay_span_min"] / duration, d["zeta_min"] * omega)
        upper = np.minimum(d["decay_span_max"] / duration, d["zeta_max"] * omega)
        if np.any(lower >= upper):
            raise ValueError("Incompatible frequency, damping and decay-span bounds")
        decay = np.exp(rng.uniform(np.log(lower), np.log(upper)))
        bank.append({"family": family, "f_n": f.tolist(), "decay": decay.tolist(),
                     "close_pair": close})
    return bank


def raw_modal(d: dict, bank: list[dict], rng: np.random.Generator,
              batch: int) -> tuple[np.ndarray, list[dict]]:
    t = np.arange(d["n"], dtype=np.float64) / d["fs"]
    x = np.zeros((batch, d["n"]), dtype=np.float32)
    info = []
    for b in range(batch):
        fam = bank[int(rng.integers(len(bank)))]
        if rng.random() < d["null_probability"]:
            info.append({"family": fam["family"], "null": True})
            continue
        fn = np.array(fam["f_n"])
        decay = np.array(fam["decay"])
        wd = np.sqrt((2 * np.pi * fn) ** 2 - decay ** 2)
        m = len(fn)
        global_amp = np.exp(rng.uniform(np.log(d["amplitude_min"]),
                                       np.log(d["amplitude_max"])))
        relative = np.exp(rng.uniform(np.log(d["relative_amplitude_min"]), 0.0, m))
        anchor = int(rng.integers(m))
        relative[anchor] = 1.0
        weak = bool(m >= 2 and rng.random() < d["weak_mode_probability"])
        if weak:
            candidates = [j for j in range(m) if j != anchor]
            j = int(rng.choice(candidates))
            relative[j] = np.exp(rng.uniform(np.log(0.005), np.log(0.05)))
        phase = rng.uniform(0.0, 2 * np.pi, m)
        amp = global_amp * relative
        terms = amp[:, None] * np.exp(-decay[:, None] * t) * np.sin(wd[:, None] * t + phase[:, None])
        x[b] = terms.sum(axis=0).astype(np.float32)
        info.append({"family": fam["family"], "null": False, "weak": weak,
                     "amplitudes": amp.tolist(), "phases": phase.tolist()})
    return x, info


def gaussian_components(d: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Known low-rank-plus-isotropic Gaussian model for score accuracy audits."""
    t = np.arange(d["n"], dtype=np.float64) / d["fs"]
    frequencies = np.asarray(d["oracle_frequencies"], dtype=np.float64)
    decays = np.asarray(d["oracle_decays"], dtype=np.float64)
    if len(frequencies) != len(decays):
        raise ValueError("oracle_frequencies and oracle_decays must have equal length")
    h = []
    for f, a in zip(frequencies, decays):
        h += [np.exp(-a * t) * np.cos(2*np.pi*f*t),
              np.exp(-a * t) * np.sin(2*np.pi*f*t)]
    h = np.stack(h, axis=1)
    std = np.repeat(np.linspace(1.0, 0.4, len(frequencies)), 2)
    return h, std, float(d["oracle_residual_std"])


def raw_gaussian(d: dict, rng: np.random.Generator, batch: int) -> np.ndarray:
    h, std, residual = gaussian_components(d)
    a = rng.standard_normal((batch, len(std))) * std
    return (a @ h.T + residual * rng.standard_normal((batch, d["n"]))).astype(np.float32)


def dataset_fingerprint(c: dict) -> str:
    encoded = json.dumps(c["data"], sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare(c: dict, root: Path) -> dict:
    """Persist group split and TRAIN-ONLY amplitude normalization."""
    root.mkdir(parents=True, exist_ok=True)
    dst = root / "data_meta.json"
    fingerprint = dataset_fingerprint(c)
    if dst.exists():
        meta = json.loads(dst.read_text(encoding="utf-8"))
        if meta["fingerprint"] != fingerprint:
            raise ValueError("Existing dataset configuration differs. Use a new output directory.")
        return meta
    d = c["data"]
    banks = {}
    if d["kind"] == "modal":
        for offset, split in enumerate(("train", "val", "test")):
            banks[split] = modal_bank(d, d["families"][split], d["bank_seed"] + 100000 * offset)
            for item in banks[split]:
                item["family"] = f"{split}:{item['family']}"
    rng = np.random.default_rng(d["normalization_seed"])
    sq_sum, count = 0.0, 0
    for start in range(0, d["normalization_samples"], 32):
        b = min(32, d["normalization_samples"] - start)
        raw = raw_modal(d, banks["train"], rng, b)[0] if banks else raw_gaussian(d, rng, b)
        sq_sum += float(np.square(raw.astype(np.float64)).sum())
        count += raw.size
    scale = math.sqrt(sq_sum / count)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid TRAIN-only scale estimate")
    meta = {"fingerprint": fingerprint, "scale": scale, "sigma_data": 1.0,
            "banks": banks, "normalization": "fixed RMS from train-only draws; no per-record centering"}
    write_json(dst, meta)
    return meta


def draw_clean(c: dict, meta: dict, split: str, rng: np.random.Generator, batch: int) -> np.ndarray:
    d = c["data"]
    raw = raw_modal(d, meta["banks"][split], rng, batch)[0] if d["kind"] == "modal" else raw_gaussian(d, rng, batch)
    return raw / np.float32(meta["scale"])


def groups(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class NoiseEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("frequencies", torch.logspace(0, 2, dim // 2))
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        phase = (sigma.float().log() / 4)[:, None] * self.frequencies[None, :] * (2 * math.pi)
        return self.net(torch.cat((phase.sin(), phase.cos()), dim=-1))


class ResidualBlock(nn.Module):
    def __init__(self, inc: int, outc: int, emb: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups(inc), inc)
        self.conv1 = nn.Conv1d(inc, outc, 5, padding=2)
        self.norm2 = nn.GroupNorm(groups(outc), outc)
        self.affine = nn.Linear(emb, 2 * outc)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(outc, outc, 5, padding=2)
        self.skip = nn.Conv1d(inc, outc, 1) if inc != outc else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gain, bias = self.affine(F.silu(e)).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + gain[..., None]) + bias[..., None]
        h = self.conv2(self.dropout(F.silu(h)))
        return (self.skip(x) + h) / math.sqrt(2)


class GlobalAttention(nn.Module):
    def __init__(self, channels: int, heads: int):
        super().__init__()
        if channels % heads:
            raise ValueError("Bottleneck channels must be divisible by heads")
        self.heads = heads
        self.norm = nn.GroupNorm(groups(channels), channels)
        self.qkv = nn.Conv1d(channels, 3*channels, 1)
        self.out = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        def split(z):
            return z.reshape(b, self.heads, c // self.heads, n).transpose(-2, -1).contiguous()
        h = F.scaled_dot_product_attention(split(q), split(k), split(v), dropout_p=0.0)
        h = h.transpose(-2, -1).contiguous().reshape(b, c, n)
        return (x + self.out(h)) / math.sqrt(2)


class FilteredDown(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filt", torch.tensor([1, 3, 3, 1], dtype=torch.float32).reshape(1,1,4) / 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        f = self.filt.to(x.dtype).expand(c,1,4)
        return F.conv1d(F.pad(x, (1,2), mode="replicate"), f, stride=2, groups=c)


class WaveUNet(nn.Module):
    """Reference 1D U-Net. Not an exact reproduction of EDM, EDM2 or DiffWave."""
    def __init__(self, c: dict):
        super().__init__()
        m = c["model"]
        dims = [m["base"] * v for v in m["multipliers"]]
        emb = m["embedding"]
        self.use_position = m["position_channel"]
        self.embedding = NoiseEmbedding(emb)
        self.stem = nn.Conv1d(2 if self.use_position else 1, dims[0], 5, padding=2)
        self.encoder = nn.ModuleList()
        inc = dims[0]
        for out in dims:
            self.encoder.append(nn.ModuleList([ResidualBlock(inc, out, emb, m["dropout"]),
                                               ResidualBlock(out, out, emb, m["dropout"])]))
            inc = out
        self.down = FilteredDown()
        self.mid = ResidualBlock(dims[-1], dims[-1], emb, m["dropout"])
        self.attn = GlobalAttention(dims[-1], m["attention_heads"]) if m["attention"] else nn.Identity()
        self.decoder = nn.ModuleList()
        for out in reversed(dims[:-1]):
            self.decoder.append(nn.ModuleList([ResidualBlock(inc+out, out, emb, m["dropout"]),
                                               ResidualBlock(out, out, emb, m["dropout"])]))
            inc = out
        self.final_norm = nn.GroupNorm(groups(dims[0]), dims[0])
        self.final = nn.Conv1d(dims[0], 1, 5, padding=2)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        e = self.embedding(sigma)
        if self.use_position:
            coord = torch.linspace(-1, 1, x.shape[-1], device=x.device, dtype=x.dtype)
            x = torch.cat((x, coord[None,None,:].expand(x.shape[0],1,-1)), dim=1)
        h = self.stem(x)
        skips = []
        for j, blocks in enumerate(self.encoder):
            if j:
                h = self.down(h)
            for block in blocks:
                h = block(h, e)
            skips.append(h)
        h = self.attn(self.mid(h, e))
        for blocks, skip in zip(self.decoder, reversed(skips[:-1])):
            h = F.interpolate(h, size=skip.shape[-1], mode="linear", align_corners=False)
            h = torch.cat((h, skip), dim=1)
            for block in blocks:
                h = block(h, e)
        return self.final(F.silu(self.final_norm(h)))


class PreconditionedScore(nn.Module):
    def __init__(self, c: dict, sigma_data: float = 1.0):
        super().__init__()
        self.backbone = WaveUNet(c)
        self.sigma_data = float(sigma_data)

    def raw(self, u: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        den = (sigma.float().square() + self.sigma_data**2).sqrt()[:,None,None]
        return self.backbone(u.float() / den, sigma).float()

    def from_raw(self, u: torch.Tensor, sigma: torch.Tensor,
                 f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = sigma.float()[:,None,None]
        sd = self.sigma_data
        a = s.square() + sd**2
        denoised = (sd**2/a)*u.float() + (s*sd/a.sqrt())*f.float()
        # Stable score: avoids subtracting two nearly equal denoised/noisy vectors.
        score = -u.float()/a + sd/(s*a.sqrt())*f.float()
        return denoised, score

    def forward(self, u: torch.Tensor, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.from_raw(u, sigma, self.raw(u, sigma))


def stable_target(x: torch.Tensor, eps: torch.Tensor, sigma: torch.Tensor, sd: float) -> torch.Tensor:
    s = sigma[:,None,None].float()
    den = (s.square() + sd**2).sqrt()
    return s/(sd*den)*x.float() - sd/den*eps.float()


def sample_sigmas(c: dict, batch: int, device: torch.device) -> torch.Tensor:
    n = c["noise"]
    # Stratify over the entire effective batch, then permute independently of clean samples.
    u = (torch.arange(batch, device=device, dtype=torch.float32) + torch.rand(batch, device=device)) / batch
    u = u[torch.randperm(batch, device=device)]
    mix = n["uniform_fraction"]
    lo, hi = math.log(n["min"]), math.log(n["max"])
    mu, std = n["log_mean"], n["log_std"]
    cdf = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    a, b = cdf((lo-mu)/std), cdf((hi-mu)/std)
    p = (a + (b-a) * ((u-mix)/(1-mix)).clamp(0,1)).clamp(1e-7, 1-1e-7)
    logn = mu + std * math.sqrt(2) * torch.erfinv(2*p-1)
    logu = lo + (hi-lo) * (u/mix)
    return torch.where(u < mix, logu, logn).exp()


def loss_multiplier(c: dict, sigma: torch.Tensor, sd: float) -> torch.Tensor:
    gamma = c["train"]["min_snr_gamma"]
    if gamma is None:
        return torch.ones_like(sigma)
    snr = (sd / sigma).square()
    return snr.clamp(max=float(gamma)) / snr


def lr_value(step: int, c: dict) -> float:
    t = c["train"]
    warm = min(1.0, step / max(t["warmup"], 1))
    phase = min(1.0, max(0.0, (step-t["warmup"])/max(1, t["steps"]-t["warmup"])))
    ratio = t["lr_final_fraction"] + (1-t["lr_final_fraction"]) * (1+math.cos(math.pi*phase))/2
    return t["lr"] * warm * ratio


@torch.no_grad()
def update_ema(ema: nn.Module, net: nn.Module, seen: int, batch: int, half_life: float) -> float:
    half = max(batch, min(half_life, 0.05 * seen))
    beta = 2 ** (-batch / half)
    for a, b in zip(ema.parameters(), net.parameters()):
        a.lerp_(b, 1-beta)
    for a, b in zip(ema.buffers(), net.buffers()):
        a.copy_(b)
    return beta


def oracle_covariance(c: dict, meta: dict, device: torch.device) -> torch.Tensor:
    h, std, residual = gaussian_components(c["data"])
    cov = (h*std) @ (h*std).T + residual**2 * np.eye(c["data"]["n"])
    return torch.tensor(cov/meta["scale"]**2, device=device, dtype=torch.float64)


@torch.no_grad()
def oracle_target(u: torch.Tensor, sigma: torch.Tensor, eigenvalues: torch.Tensor,
                  eigenvectors: torch.Tensor, sigma_data: float) -> torch.Tensor:
    """Exact Gaussian conditional-mean label in EDM raw coordinates (diagnostic only)."""
    z = u[:, 0, :].to(torch.float64)
    s = sigma.to(torch.float64)[:, None]
    coefficients = z @ eigenvectors
    score = -((coefficients / (eigenvalues[None, :] + s.square())) @ eigenvectors.T)
    a = s.square() + sigma_data**2
    target = s * a.sqrt() / sigma_data * (score + z / a)
    return target[:, None, :].to(torch.float32)


@torch.no_grad()
def evaluate(c: dict, meta: dict, model: PreconditionedScore, device: torch.device,
             split: str = "val") -> dict:
    model.eval()
    seed = c["eval"]["seed"] + (100000 if split == "test" else 0)
    rng = np.random.default_rng(seed)
    clean = draw_clean(c, meta, split, rng, c["eval"]["samples"])
    eps_all = rng.standard_normal(clean.shape).astype(np.float32)
    cov = oracle_covariance(c, meta, device) if c["data"]["kind"] == "gaussian" else None
    q_basis = None
    if cov is not None:
        h, _, _ = gaussian_components(c["data"])
        q_basis = torch.linalg.qr(torch.tensor(h, device=device, dtype=torch.float64), mode="reduced")[0]
    values = []
    for sig in c["eval"]["sigmas"]:
        sums = {"edm_loss": 0., "scaled_dsm": 0., "identity_scaled_dsm": 0.,
                "early_mse": 0., "middle_mse": 0., "late_mse": 0.}
        if cov is not None:
            sums.update({"true_scaled_score_mse": 0., "true_score_cosine": 0.,
                         "true_tangent_scaled_mse": 0., "true_normal_scaled_mse": 0.})
            chol = torch.linalg.cholesky(cov + sig**2 * torch.eye(cov.shape[0], device=device, dtype=torch.float64))
        total = 0
        for start in range(0, len(clean), c["eval"]["batch"]):
            x = torch.from_numpy(clean[start:start+c["eval"]["batch"]]).to(device)[:,None,:]
            eps = torch.from_numpy(eps_all[start:start+c["eval"]["batch"]]).to(device)[:,None,:]
            s = torch.full((len(x),), sig, device=device)
            u = x + sig * eps
            f = model.raw(u, s)
            den, score = model.from_raw(u, s, f)
            for label, tensor in (("raw output", f), ("denoised", den), ("score", score)):
                if not bool(torch.isfinite(tensor).all()):
                    raise FloatingPointError(f"Non-finite validation {label}: split={split}, sigma={sig}, batch_start={start}")
            target = stable_target(x, eps, s, model.sigma_data)
            err = (den-x).square()
            b = len(x)
            sums["edm_loss"] += float((f-target).square().mean())*b
            sums["scaled_dsm"] += float((sig*score+eps).square().mean())*b
            sums["identity_scaled_dsm"] += float(eps.square().mean())*b
            for key, segment in zip(("early_mse","middle_mse","late_mse"), torch.tensor_split(err,3,dim=-1)):
                sums[key] += float(segment.mean())*b
            if cov is not None:
                truth = -torch.cholesky_solve(u[:,0,:].double().T, chol).T
                pred = score[:,0,:].double()
                sums["true_scaled_score_mse"] += float((sig*(pred-truth)).square().mean())*b
                sums["true_score_cosine"] += float(F.cosine_similarity(pred, truth, dim=1).mean())*b
                error = pred - truth
                tangent_coordinates = error @ q_basis
                normal_error = error - tangent_coordinates @ q_basis.T
                r = q_basis.shape[1]
                sums["true_tangent_scaled_mse"] += float((sig*tangent_coordinates).square().sum(dim=1).mean()/r)*b
                sums["true_normal_scaled_mse"] += float((sig*normal_error).square().sum(dim=1).mean()/(error.shape[1]-r))*b
            total += b
        if total == 0:
            raise ValueError("Validation set is empty")
        row = {"sigma": sig, **{k:v/total for k,v in sums.items()}}
        if not all(math.isfinite(v) for v in row.values()):
            raise FloatingPointError(f"Non-finite validation metric: split={split}, sigma={sig}")
        values.append(row)
    key = "true_scaled_score_mse" if cov is not None else "scaled_dsm"
    return {"split": split, "selection_metric": key,
            "selection_value": float(np.mean([r[key] for r in values])), "per_sigma": values}


def save_checkpoint(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train(c: dict, root: Path, device: torch.device, resume: bool) -> None:
    seed_all(c["train"]["seed"])
    meta = prepare(c, root)
    old_config = root / "config.json"
    if resume and old_config.exists():
        previous = json.loads(old_config.read_text(encoding="utf-8"))
        if previous != c:
            raise ValueError("Exact resume requires unchanged config, including planned total steps")
    elif (root / "last.pt").exists():
        raise ValueError("Checkpoint exists. Use --resume or a new output directory")
    write_json(old_config, c)
    write_json(root / "environment.json", {"python": sys.version, "numpy": np.__version__,
               "torch": torch.__version__, "platform": platform.platform(), "device": str(device),
               "cuda": torch.version.cuda, "num_threads": torch.get_num_threads()})
    net = PreconditionedScore(c, meta["sigma_data"]).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    tr = c["train"]
    optimizer = torch.optim.AdamW(net.parameters(), lr=tr["lr"], betas=(0.9,0.99), weight_decay=tr["weight_decay"])
    precision = tr["precision"]
    amp_on = device.type == "cuda" and precision in ("bf16","fp16")
    if amp_on and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unavailable on this GPU; select fp32 or fp16 explicitly")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on and precision == "fp16")
    data_rng = np.random.default_rng(tr["seed"] + 7000)
    start, best, seen = 0, float("inf"), 0
    reference_validation = None
    if tr.get("init_from_ema"):
        source = Path(tr["init_from_ema"])
        source_ck = torch.load(source, map_location="cpu", weights_only=False)
        if (source_ck["config"]["data"] != c["data"] or
            source_ck["config"]["model"] != c["model"] or source_ck["meta"] != meta):
            raise ValueError("EMA source data, model, or normalization differs")
        reference_path = source.parent / f"val_{source_ck['step']:07d}.json"
        reference_validation = json.loads(reference_path.read_text(encoding="utf-8"))
        if [r["sigma"] for r in reference_validation["per_sigma"]] != c["eval"]["sigmas"]:
            raise ValueError("EMA source validation scales differ")
        if not resume:
            net.load_state_dict(source_ck["ema"], strict=True)
            ema.load_state_dict(source_ck["ema"], strict=True)
            write_json(root / "initialization.json", {
                "source": str(source.resolve()), "source_step": source_ck["step"],
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "network": "source EMA", "ema": "copy of source EMA",
                "optimizer": "fresh AdamW with empty state", "scaler": "fresh",
                "step": 0, "seen": 0, "rng": "new run seed and data generator",
                "reference_validation": str(reference_path.resolve())})
    eig = None
    if tr.get("target_mode", "dsm") == "oracle_target":
        eig = torch.linalg.eigh(oracle_covariance(c, meta, device))
    if resume:
        ck = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if ck["config"] != c or ck["meta"] != meta:
            raise ValueError("Checkpoint configuration/metadata differ from current run; exact resume refused")
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        for state in optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value) and name != "step":
                    state[name] = value.to(device)
        scaler.load_state_dict(ck["scaler"])
        start, best, seen = ck["step"], ck["best"], ck["seen"]
        data_rng.bit_generator.state = ck["data_rng"]
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
    effective = tr["micro_batch"] * tr["accumulation"]
    update_status(root, state="running", pid=os.getpid(), step=start,
                  total_steps=tr["steps"], latest_loss=None,
                  latest_validation=None, checkpoint=str(root / "last.pt") if start else None,
                  planned_steps_completed=False, quality_accepted=False, error=None)
    print(json.dumps({"parameters": sum(p.numel() for p in net.parameters()),
                      "scale": meta["scale"], "effective_batch": effective, "device": str(device)}), flush=True)
    for step in range(start+1, tr["steps"]+1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        x_all = torch.from_numpy(draw_clean(c, meta, "train", data_rng, effective)).to(device)[:,None,:]
        if not bool(torch.isfinite(x_all).all()):
            raise FloatingPointError(f"Non-finite training data at step {step}")
        sigmas = sample_sigmas(c, effective, device)
        eps_all = torch.randn_like(x_all)
        lr = lr_value(step, c)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch_loss = 0.0
        for offset in range(0, effective, tr["micro_batch"]):
            sl = slice(offset, offset+tr["micro_batch"])
            x, eps, sigma = x_all[sl], eps_all[sl], sigmas[sl]
            u = x + sigma[:,None,None]*eps
            target = (oracle_target(u, sigma, eig[0], eig[1], net.sigma_data)
                      if eig is not None else stable_target(x, eps, sigma, net.sigma_data))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                pred = net.raw(u, sigma)
            per_item = (pred.float()-target).square().mean(dim=(1,2))
            loss = (per_item*loss_multiplier(c,sigma,net.sigma_data)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at optimizer step {step}")
            scaler.scale(loss / tr["accumulation"]).backward()
            batch_loss += float(loss.detach()) / tr["accumulation"]
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(net.parameters(), tr["clip_grad"], error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):
            raise FloatingPointError(f"Non-finite model parameters after step {step}")
        seen += effective
        beta = update_ema(ema, net, seen, effective, tr["ema_half_life_samples"])
        update_status(root, step=step, latest_loss=batch_loss)
        if step == 1 or step % tr["log_every"] == 0:
            record = {"step":step, "seen":seen, "loss":batch_loss, "lr":lr,
                      "grad_norm_before_clip":float(norm), "ema_beta":beta,
                      "sigma_min_batch":float(sigmas.min()), "sigma_max_batch":float(sigmas.max())}
            with (root / "train.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(record)+"\n")
            print(json.dumps({"step":step,"loss":batch_loss}), flush=True)
        if step % tr["eval_every"] == 0 or step == tr["steps"]:
            result = evaluate(c,meta,ema,device)
            if reference_validation is not None:
                keys = ("true_scaled_score_mse", "true_tangent_scaled_mse", "true_normal_scaled_mse")
                result["primary_score_mse"] = result["selection_value"]
                result["directional_means"] = {k: float(np.mean([row[k] for row in result["per_sigma"]])) for k in keys}
                ratios = [row[k] / baseline[k]
                          for row, baseline in zip(result["per_sigma"], reference_validation["per_sigma"])
                          for k in keys]
                result["selection_metric"] = "worst_relative_score_error_vs_source_validation"
                result["selection_value"] = float(max(ratios))
                result["selection_reference_step"] = source_ck["step"]
            improved = result["selection_value"] < best
            best = min(best,result["selection_value"])
            result.update({"step":step,"best":best})
            write_json(root / f"val_{step:07d}.json",result)
            print(json.dumps({"validation_step":step,"metric":result["selection_metric"],"value":result["selection_value"]}),flush=True)
            payload = {"config":c,"meta":meta,"model":net.state_dict(),"ema":ema.state_dict(),
                       "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
                       "step":step,"best":best,"seen":seen,"data_rng":data_rng.bit_generator.state,
                       "python_rng":random.getstate(),"numpy_rng":np.random.get_state(),
                       "torch_rng":torch.get_rng_state(),
                       "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
            save_checkpoint(root/"last.pt",payload)
            if improved:
                save_checkpoint(root/"best.pt",payload)
            update_status(root, step=step, latest_loss=batch_loss,
                          latest_validation=result, checkpoint=str(root / "last.pt"))
    update_status(root, state="completed", step=tr["steps"],
                  planned_steps_completed=True)


def selftest(c: dict, device: torch.device | None = None) -> dict:
    device = torch.device("cpu") if device is None else device
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for selftest but CUDA is unavailable")
    seed_all(314159)
    cc = copy.deepcopy(c)
    cc["model"].update({"base":8,"multipliers":[1,2,2],"embedding":32,"attention_heads":2})
    cc["data"]["n"] = 128
    model = PreconditionedScore(cc).to(device)
    x, eps = torch.randn(3,1,128,device=device), torch.randn(3,1,128,device=device)
    sigma = torch.tensor([0.01,0.2,2.0],device=device)
    u = x + sigma[:,None,None]*eps
    f = model.raw(u,sigma)
    target = stable_target(x,eps,sigma,1.0)
    den,score = model.from_raw(u,sigma,f)
    s = sigma[:,None,None]
    w = (s*s+1)/(s*s)
    error_loss = float(((f-target).square() - w*(den-x).square()).abs().max().detach())
    error_score = float((score-(den-u)/(s*s)).abs().max().detach())
    assert error_loss < 2e-4, error_loss
    assert error_score < 0.01, error_score
    loss = (f-target).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    opt.step()
    b = modal_bank(c["data"],10,42)
    d,_ = raw_modal(c["data"],b,np.random.default_rng(43),4)
    assert d.shape==(4,c["data"]["n"]) and np.isfinite(d).all()
    sig = sample_sigmas(c,1024,device)
    assert float(sig.min()) >= c["noise"]["min"]*.999
    assert float(sig.max()) <= c["noise"]["max"]*1.001
    # Independent finite-difference check of a known Gaussian log density.
    cov = torch.tensor([[2.0,0.4],[0.4,0.8]],dtype=torch.float64)
    point = torch.tensor([0.2,-0.8],dtype=torch.float64)
    truth = -torch.linalg.solve(cov,point)
    delta=1e-5
    numerical=[]
    for i in range(2):
        direction=torch.zeros_like(point);direction[i]=delta
        logp=lambda z: -0.5*torch.dot(z,torch.linalg.solve(cov,z))
        numerical.append((logp(point+direction)-logp(point-direction))/(2*delta))
    assert torch.allclose(truth,torch.stack(numerical),atol=1e-8)
    return {"status":"passed","device":str(device),"precision":"fp32", "note":"This selftest does not test CUDA autocast; run a separate GPU training smoke test.","edm_loss_identity_max_abs_error":error_loss,
            "score_identity_max_abs_error":error_score,"finite_backward":True,
            "modal_generation_shape":list(d.shape),"gaussian_finite_difference":"passed"}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["prepare","train","evaluate","selftest"])
    p.add_argument("--config",default="config_modal.json")
    p.add_argument("--out",default="runs/modal_v1")
    p.add_argument("--device",default="auto")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--checkpoint",default="best.pt")
    p.add_argument("--split",choices=["val","test"],default="test")
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    c=json.loads(Path(a.config).read_text(encoding="utf-8"))
    validate_config(c)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu") if a.device=="auto" else torch.device(a.device)
    root=Path(a.out)
    if a.command != "prepare" and device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but CUDA is unavailable; check the installed PyTorch build and driver")
    if a.command=="prepare":
        meta=prepare(c,root); print(json.dumps({"scale":meta["scale"],"fingerprint":meta["fingerprint"]}))
    elif a.command=="selftest":
        result=selftest(c,device); print(json.dumps(result,indent=2));write_json(root/"selftest.json",result)
    elif a.command=="train":
        try:
            train(c,root,device,a.resume)
        except Exception as exc:
            record_failure(root, exc, c["train"]["steps"])
            raise
        from summarize_run import summarize
        summarize(root)
    else:
        ck=torch.load(root/a.checkpoint,map_location="cpu",weights_only=False)
        if ck["config"]!=c:
            raise ValueError("Evaluation config must match checkpoint config")
        model=PreconditionedScore(c,ck["meta"]["sigma_data"]).to(device)
        model.load_state_dict(ck["ema"])
        result=evaluate(c,ck["meta"],model,device,a.split)
        write_json(root/f"{a.split}_metrics.json",result)
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

