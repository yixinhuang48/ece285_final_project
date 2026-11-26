import math

import torch
from torch import nn


def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, ch, emb_dim, dilation, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.emb = nn.Linear(emb_dim, ch)
        self.norm2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.act = nn.SiLU()

    def forward(self, h, e):
        y = self.conv1(self.act(self.norm1(h))) + self.emb(e)[:, :, None]
        y = self.conv2(self.drop(self.act(self.norm2(y))))
        return h + y


class EpsNet(nn.Module):
    def __init__(self, channels=64, dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16),
                 dropout=0.1, length=96):
        super().__init__()
        self.config = dict(channels=channels, dilations=list(dilations),
                           dropout=dropout, length=length)
        self.emb_dim = channels
        phase = 2 * math.pi * torch.arange(length) / length
        self.register_buffer("clock", torch.stack([phase.sin(), phase.cos()])[None])
        self.time_mlp = nn.Sequential(
            nn.Linear(channels, channels * 4), nn.SiLU(),
            nn.Linear(channels * 4, channels * 4), nn.SiLU())
        self.inp = nn.Conv1d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList(
            ResBlock(channels, channels * 4, d, dropout) for d in dilations)
        self.out = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv1d(channels, 1, 3, padding=1))

    def forward(self, x, t):
        e = self.time_mlp(sinusoidal_embedding(t, self.emb_dim))
        h = self.inp(torch.cat([x[:, None], self.clock.expand(len(x), -1, -1)], dim=1))
        for block in self.blocks:
            h = block(h, e)
        return self.out(h)[:, 0]
