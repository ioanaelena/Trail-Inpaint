"""Palette-style conditional diffusion for inpainting.
Network input: [x_t, masked observation, mask]; it predicts the noise. Loss is weighted on the masked
pixels. Sampling uses DDIM; K independent samples per input give the predictive mean and spread."""
import math
import torch


def cosine_alphas_bar(T, s=0.008):
    t = torch.linspace(0, T, T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0])[1:]
    return ab.clamp(1e-5, 0.99999).float()


class ConditionalDiffusion:
    def __init__(self, model, T=1000):
        self.model, self.T = model, T
        self.ab = cosine_alphas_bar(T)

    def loss(self, x0, y, m, outside_weight=0.05):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,))
        eps = torch.randn_like(x0)
        ab = self.ab[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        pred = self.model(torch.cat([xt, y, m], 1), t)
        w = m + outside_weight * (1 - m)
        return ((pred - eps) ** 2 * w).sum() / w.sum()

    @torch.no_grad()
    def sample(self, y, m, steps=25, generator=None, t_start=850):
        """y: masked observation (B,1,H,W) with zeros (= local sky) inside the mask; m: mask.
        Sampling starts at t_start from the observation noised to that level (truncated / SDEdit-style
        start), not from pure noise at t = T. Starting at T gave wildly wrong samples: there the noise
        level is so high (alpha_bar = 1e-5) that tiny noise-prediction errors are amplified ~300x, and the
        clamped estimate pushed whole samples bright (RMSE ~285 sigma, hundreds of invented stars).
        At t = 850 the model's estimate of the clean image is unbiased. Returns x0 (B,1,H,W)."""
        ts = torch.linspace(t_start, 0, steps).long()
        ab0 = self.ab[ts[0]]
        x = ab0.sqrt() * y + (1 - ab0).sqrt() * torch.randn(y.shape, generator=generator)
        for i, t in enumerate(ts):
            ab = self.ab[t]
            tt = torch.full((y.shape[0],), int(t), dtype=torch.long)
            eps = self.model(torch.cat([x, y, m], 1), tt)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.0, 4.0)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()  # keep eps consistent with the clamped estimate
            if i == len(ts) - 1:
                x = x0
            else:
                ab_prev = self.ab[ts[i + 1]]
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps  # DDIM, eta = 0
        return y * (1 - m) + x * m  # keep observed pixels exactly, fill only the mask

    @torch.no_grad()
    def sample_k(self, y, m, k=8, steps=25, seed=0, batch=256):
        """K samples for every input. Returns (K, B, 1, H, W). Seeded, so results are reproducible."""
        g = torch.Generator().manual_seed(seed)
        B = y.shape[0]
        yk, mk = y.repeat(k, 1, 1, 1), m.repeat(k, 1, 1, 1)
        outs = [self.sample(yk[i:i + batch], mk[i:i + batch], steps, g) for i in range(0, yk.shape[0], batch)]
        return torch.cat(outs).reshape(k, B, *y.shape[1:])
