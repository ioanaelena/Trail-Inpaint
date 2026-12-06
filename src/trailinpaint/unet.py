"""Small U-Net used both as the deterministic regression baseline (time_emb=False)
and as the noise-prediction network of the conditional diffusion model (time_emb=True)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout) if tdim else None
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None:
            h = h + self.t(temb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.o = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).unbind(1)
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(C), dim=-1)
        return x + self.o((v @ a.transpose(1, 2)).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, ch=(32, 64, 128), time_emb=True):
        super().__init__()
        self.tdim = ch[0] * 4 if time_emb else 0
        if time_emb:
            self.tmlp = nn.Sequential(nn.Linear(ch[0], self.tdim), nn.SiLU(), nn.Linear(self.tdim, self.tdim))
        self.inp = nn.Conv2d(in_ch, ch[0], 3, padding=1)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([ResBlock(c, co, self.tdim), ResBlock(co, co, self.tdim)]))
            c = co
            if i < len(ch) - 1:
                self.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.mid1, self.att, self.mid2 = ResBlock(c, c, self.tdim), Attention(c), ResBlock(c, c, self.tdim)
        self.up, self.ups = nn.ModuleList(), nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            self.up.append(nn.ModuleList([ResBlock(c + co, co, self.tdim), ResBlock(co, co, self.tdim)]))
            c = co
            if i > 0:
                self.ups.append(nn.ConvTranspose2d(c, c, 4, stride=2, padding=1))
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))

    def forward(self, x, t=None):
        temb = self.tmlp(timestep_embedding(t, self.inp.out_channels)) if self.tdim else None
        h = self.inp(x)
        skips = []
        for i, (r1, r2) in enumerate(self.down):
            h = r2(r1(h, temb), temb)
            skips.append(h)
            if i < len(self.pool):
                h = self.pool[i](h)
        h = self.mid2(self.att(self.mid1(h, temb)), temb)
        for i, (r1, r2) in enumerate(self.up):
            h = torch.cat([h, skips.pop()], 1)
            h = r2(r1(h, temb), temb)
            if i < len(self.ups):
                h = self.ups[i](h)
        return self.out(h)
