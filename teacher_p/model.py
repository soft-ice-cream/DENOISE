"""Load the frozen C EMA and the two physical heads used by teacher P."""

from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .backbone import PreconditionedScore


ACCELERATION_SCALE = 69332.40595134764
SAMPLES = 2048
BINS = 841
BAND = slice(40, 881)  # 10 to 220 Hz at 512 Hz and 2048 samples
SIGMA_MIN, SIGMA_MAX = np.float32(0.003), np.float32(1.0)
STAGES = ("C", "physical_input", "physical_synthesis")
C_CONFIG = {
    "model": {
        "base": 16, "multipliers": (1, 2, 4), "embedding": 64, "dropout": 0.0,
        "attention": True, "attention_heads": 4, "position_channel": True,
    },
}
_cuda_lock = RLock()


@contextmanager
def _inference_context(device):
    with torch.inference_mode(), torch.autocast(device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
        if device.type == "cpu":
            yield
            return
        with _cuda_lock, torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                                   deterministic=True, allow_tf32=False):
            previous = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous


def _add_band(base, sigma, correction):
    spectrum = correction.new_zeros((len(base), SAMPLES // 2 + 1))
    spectrum[:, BAND] = correction * sigma[:, None]
    return base + torch.fft.irfft(spectrum, n=SAMPLES, norm="ortho")


class PhysicalInputHead(nn.Module):
    """The frozen spectral input head and its matched-template input channels."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(8, 24, 5, padding=2), nn.SiLU(),
            nn.Conv1d(24, 24, 5, dilation=2, padding=4), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv1d(24, 2, 1),
        )
        self.extra = nn.Conv1d(4, 24, 5, padding=2, bias=False)

    def forward(self, raw, sigma, control, templates):
        raw_band = torch.fft.rfft(raw, norm="ortho")[:, BAND]
        control_band = torch.fft.rfft(control, norm="ortho")[:, BAND]
        raw_scaled, control_scaled = raw_band / sigma[:, None], control_band / sigma[:, None]
        channels = []
        for band in (raw_scaled, control_scaled, raw_scaled - control_scaled):
            channels.extend((band.real.asinh(), band.imag.asinh()))
        freq = torch.linspace(-1.0, 1.0, BINS, device=raw.device).expand(len(raw), -1)
        channels.extend((freq, sigma.log()[:, None].expand_as(freq)))
        spectral_input = torch.stack(channels, dim=1)
        packed = torch.cat((raw_band.real, raw_band.imag), dim=1) * math.sqrt(2.0)
        dictionary_input = (packed @ templates.T).reshape(len(raw), 4, BINS) / sigma[:, None, None]

        layers = list(self.net.children())
        hidden = layers[0](spectral_input) + self.extra(dictionary_input.asinh())
        for layer in layers[1:-1]:
            hidden = layer(hidden)
        residual = layers[-1](hidden)
        correction = torch.complex(residual[:, 0], residual[:, 1])
        return hidden, _add_band(control, sigma, correction)


class TeacherP(nn.Module):
    """One-step FP32 teacher on its frozen 512 Hz grid."""

    def __init__(self, templates):
        super().__init__()
        self.backbone = PreconditionedScore(C_CONFIG, sigma_data=1.0)
        self.physical_input = PhysicalInputHead()
        self.synthesis = nn.Sequential(
            nn.Conv1d(24, 24, 5, padding=2), nn.SiLU(),
            nn.Conv1d(24, 16, 3, padding=1), nn.SiLU(),
            nn.Conv1d(16, 4, 1),
        )
        self.register_buffer("templates", templates, persistent=False)

    def _control(self, raw, sigma):
        variance = sigma[:, None].square() + self.backbone.sigma_data**2
        features = self.backbone.raw(raw[:, None], sigma)[:, 0]
        q = -sigma[:, None] * raw / variance + (self.backbone.sigma_data / variance.sqrt()) * features
        return raw + sigma[:, None] * q

    def forward(self, raw, sigma):
        # Match the original C batch size inside each 32-record head batch.
        control = torch.cat([self._control(obs, sd)
                             for obs, sd in zip(raw.split(16), sigma.split(16), strict=True)])
        hidden, physical_input = self.physical_input(raw, sigma, control, self.templates)
        packed = self.synthesis(hidden).flatten(1) @ self.templates
        real, imag = packed.split(BINS, dim=1)
        final = _add_band(physical_input, sigma, torch.complex(real, imag) / math.sqrt(2.0))
        return control, physical_input, final

    def predict_stages(self, y, sigma):
        """Return the three normalized waveforms for one record or a batch."""
        raw, noise = np.asarray(y), np.asarray(sigma)
        if np.iscomplexobj(raw) or np.iscomplexobj(noise):
            raise ValueError("Expected real acceleration and noise standard deviations")
        single = raw.ndim == 1
        raw = raw[None] if single else raw
        if raw.ndim != 2 or raw.shape[1] != SAMPLES or not len(raw):
            raise ValueError("Expected a 2048-sample record or a nonempty batch")
        raw = raw.astype(np.float32, copy=False)
        noise = np.full(len(raw), noise, dtype=np.float32) if noise.ndim == 0 else noise.astype(np.float32)
        if noise.shape != (len(raw),) or not np.isfinite(raw).all() or not np.all(np.isfinite(noise) & (noise > 0)):
            raise ValueError("Expected finite normalized waveforms and one positive sigma per record")

        indices = np.flatnonzero((noise >= SIGMA_MIN) & (noise <= SIGMA_MAX))
        outputs = {stage: raw.copy() for stage in STAGES}
        device = self.templates.device
        with _inference_context(device):
            for start in range(0, len(indices), 32):
                batch = indices[start:start + 32]
                obs = torch.from_numpy(raw[batch]).to(device)
                sd = torch.from_numpy(noise[batch]).to(device)
                for stage, result in zip(STAGES, self(obs, sd), strict=True):
                    outputs[stage][batch] = result.cpu().numpy()
        if not all(np.isfinite(values).all() for values in outputs.values()):
            raise ArithmeticError("Nonfinite frozen teacher prediction")
        return {key: value[0] for key, value in outputs.items()} if single else outputs

    def predict(self, y, sigma):
        """Return the final denoised waveform in the same normalized units as y."""
        return self.predict_stages(y, sigma)["physical_synthesis"]


def load_model(device="cpu", weights_dir=None):
    """Load the packaged teacher after checking the frozen inference assets."""
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Teacher P supports CPU and CUDA")
    root = Path(__file__).resolve().parent
    weights_root = Path(weights_dir).expanduser() if weights_dir is not None else root / "weights"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    def verified(role):
        spec = manifest["files"][role]
        relative = Path(spec["file"])
        path = weights_root / relative.name if relative.parts and relative.parts[0].lower() == "weights" else root / relative
        with path.open("rb") as stream:
            digest = sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"Teacher P SHA-256 mismatch for {path.name}")
        return path

    with np.load(verified("template_file"), allow_pickle=False) as source:
        bank = torch.from_numpy(source["physical"])
    if bank.shape != (4 * BINS, 2 * BINS) or bank.dtype != torch.float32:
        raise ValueError("Unexpected physical dictionary format")

    ema = torch.load(verified("C_ema"), map_location="cpu", weights_only=True)
    base = torch.load(verified("physical_input_checkpoint"), map_location="cpu", weights_only=True)
    synthesis = torch.load(verified("physical_synthesis_checkpoint"), map_location="cpu", weights_only=True)
    if base["arm"] != "physical" or synthesis["arm"] != "physical":
        raise ValueError("Expected the frozen physical heads")
    head = base["head"]
    identity = torch.arange(BINS)
    if not all(torch.equal(head[key], identity) for key in ("core.order", "core.restore")):
        raise ValueError("Teacher P expects the frozen ascending-frequency input head")

    with torch.random.fork_rng(devices=[]):
        model = TeacherP(bank)
    model.backbone.load_state_dict({key.removeprefix("net."): value for key, value in ema.items()})
    model.physical_input.load_state_dict({
        key.removeprefix("core."): value for key, value in head.items()
        if key not in ("core.order", "core.restore")
    })
    model.synthesis.load_state_dict(synthesis["head"])
    return model.to(device).eval().requires_grad_(False)
