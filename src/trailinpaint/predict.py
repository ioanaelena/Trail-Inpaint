"""Runs every method on a prepared set and caches predictions (normalised space)."""
import sys, time
import numpy as np, torch
from .data import Normalizer
from .pipeline import to_tensors
from .unet import UNet
from .diffusion import ConditionalDiffusion
from .baselines import sky_fill, biharmonic


def load_model(path):
    ck = torch.load(path, weights_only=False)
    cfg = ck["config"]
    is_diff = cfg["model"] == "diffusion"
    net = UNet(3 if is_diff else 2, 1, tuple(cfg["ch"]), time_emb=is_diff)
    net.load_state_dict(ck["ema"]); net.eval()
    return net, ck


def run_methods(clean, observed, mask, meta, k=8, steps=25, seed=0, diff_path="checkpoints/diffusion.pt",
                unet_path="checkpoints/unet.pt", methods=("sky", "biharmonic", "unet", "diffusion")):
    norm = Normalizer(meta.sigma)
    x0, y, m, sky = to_tensors(clean, observed, mask, norm)
    out = {"x0": x0[:, 0].numpy(), "y": y[:, 0].numpy(), "m": m[:, 0].numpy(), "sky": sky}
    yn, mn = out["y"], out["m"]
    if "sky" in methods:
        out["pred_sky"] = sky_fill(yn, mn)
    if "biharmonic" in methods:
        out["pred_biharmonic"] = biharmonic(yn, mn)
    if "unet" in methods:
        net, ck = load_model(unet_path)
        with torch.no_grad():
            p = torch.cat([net(torch.cat([y[i:i + 256], m[i:i + 256]], 1)) for i in range(0, len(y), 256)])
        out["pred_unet"] = (y * (1 - m) + p * m)[:, 0].numpy()
        out["unet_version"] = ck["version"]
    if "diffusion" in methods:
        net, ck = load_model(diff_path)
        t0 = time.time()
        s = ConditionalDiffusion(net).sample_k(y, m, k=k, steps=steps, seed=seed)[:, :, 0].numpy()
        out["samples"] = s.astype(np.float16)
        out["pred_diffusion"] = s.mean(0)
        out["std_diffusion"] = s.std(0)
        out["diffusion_version"] = ck["version"]
        out["diffusion_seconds"] = time.time() - t0
    return out


def to_physical(n, sky, meta):
    """Normalised -> ADU, per patch."""
    norm = Normalizer(meta.sigma)
    return np.stack([norm.inverse(a, s) for a, s in zip(n, sky)])
