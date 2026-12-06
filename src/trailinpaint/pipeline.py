"""Builds (clean, observed, mask) examples and the normalised tensors the models consume."""
import numpy as np
import torch
from .data import Normalizer
from .trails import simulate_trail, apply_trail


def make_example(clean, rng, meta, **trail_kw):
    trail, mask, params = simulate_trail(clean.shape, rng, meta.psf_sigma, meta.sigma, meta.saturate,
                                         meta.gain, meta.sky, **trail_kw)
    observed = apply_trail(clean, trail, meta.saturate)
    return observed, mask, params


def local_sky(observed, mask):
    keep = mask < 0.5
    return float(np.median(observed[keep])) if keep.any() else float(np.median(observed))


def to_tensors(clean, observed, mask, norm: Normalizer):
    """Arrays (B,H,W) -> x0, y (masked observation), m, sky (B,)."""
    skies = np.array([local_sky(o, m) for o, m in zip(observed, mask)], dtype=np.float32)
    x0 = np.stack([norm.forward(c, s) for c, s in zip(clean, skies)])
    obs = np.stack([norm.forward(o, s) for o, s in zip(observed, skies)])
    y = obs * (1 - mask)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[:, None]
    return t(x0), t(y), t(mask), skies
