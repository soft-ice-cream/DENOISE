"""Unmodified network definitions snapshotted from train_score.py for this frozen package."""
import math
import torch
from torch import nn
from torch.nn import functional as F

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


