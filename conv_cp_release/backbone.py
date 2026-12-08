"""The trained one-dimensional backbone used by the v13 and v14 models."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


def groups(channels):
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


class NoiseEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequencies", torch.logspace(0, 2, width // 2))
        self.net = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, sigma):
        phase = (sigma.log() / 4)[:, None] * self.frequencies * (2 * torch.pi)
        return self.net(torch.cat((phase.sin(), phase.cos()), -1))


class ResidualBlock(nn.Module):
    def __init__(self, inc, outc, embedding):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups(inc), inc)
        self.conv1 = nn.Conv1d(inc, outc, 5, padding=2)
        self.norm2 = nn.GroupNorm(groups(outc), outc)
        self.affine = nn.Linear(embedding, 2 * outc)
        self.dropout = nn.Dropout(0.)
        self.conv2 = nn.Conv1d(outc, outc, 5, padding=2)
        self.skip = nn.Conv1d(inc, outc, 1) if inc != outc else nn.Identity()

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        gain, bias = self.affine(F.silu(embedding)).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + gain[..., None]) + bias[..., None]
        h = self.conv2(self.dropout(F.silu(h)))
        return (self.skip(x) + h) / sqrt(2)


class SmoothAttention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(groups(channels), channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.out = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        batch, channels, length = x.shape
        width = channels // self.heads
        q, k, v = (part.reshape(batch, self.heads, width, length).transpose(-2, -1)
                   for part in self.qkv(self.norm(x)).chunk(3, dim=1))
        attention = (q @ k.transpose(-2, -1) / sqrt(width)).softmax(dim=-1)
        mixed = (attention @ v).transpose(-2, -1).reshape(batch, channels, length)
        return (x + self.out(mixed)) / sqrt(2)


class FixedDown(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("filt", torch.tensor([1, 3, 3, 1], dtype=torch.float32).reshape(1, 1, 4) / 8)

    def forward(self, x):
        channels = x.shape[1]
        padded = torch.cat((x[..., :1], x, x[..., -1:].expand(-1, -1, 2)), dim=-1)
        return F.conv1d(padded, self.filt.expand(channels, 1, 4), stride=2, groups=channels)


def interpolate_two(x):
    left = torch.cat((x[..., :1], x[..., :-1]), dim=-1)
    right = torch.cat((x[..., 1:], x[..., -1:]), dim=-1)
    return torch.stack((.75*x + .25*left, .75*x + .25*right), dim=-1).flatten(-2)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (16, 32, 64)
        width = 64
        self.embedding = NoiseEmbedding(width)
        self.stem = nn.Conv1d(2, channels[0], 5, padding=2)
        self.encoder = nn.ModuleList()
        inc = channels[0]
        for out in channels:
            self.encoder.append(nn.ModuleList([ResidualBlock(inc, out, width), ResidualBlock(out, out, width)]))
            inc = out
        self.down = FixedDown()
        self.mid = ResidualBlock(channels[-1], channels[-1], width)
        self.attn = SmoothAttention(channels[-1], 4)
        self.decoder = nn.ModuleList()
        for out in reversed(channels[:-1]):
            self.decoder.append(nn.ModuleList([ResidualBlock(inc+out, out, width), ResidualBlock(out, out, width)]))
            inc = out
        self.final_norm = nn.GroupNorm(groups(channels[0]), channels[0])
        self.final = nn.Conv1d(channels[0], 1, 5, padding=2)

    def forward(self, x, sigma):
        embedding = self.embedding(sigma)
        time = torch.linspace(-1, 1, x.shape[-1], dtype=x.dtype, device=x.device)
        h = self.stem(torch.cat((x, time.expand_as(x)), dim=1))
        skips = []
        for level, blocks in enumerate(self.encoder):
            if level:
                h = self.down(h)
            for block in blocks:
                h = block(h, embedding)
            skips.append(h)
        h = self.attn(self.mid(h, embedding))
        for blocks, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            h = torch.cat((interpolate_two(h), skip), dim=1)
            for block in blocks:
                h = block(h, embedding)
        return self.final(F.silu(self.final_norm(h)))
