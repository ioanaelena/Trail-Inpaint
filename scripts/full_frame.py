"""Runs the model on a full ZTF frame crossed by a satellite trail and writes the transparent FITS product.
Default: a synthetic trail across the whole 2018 frame (truth known). --real: a frame with a real trail."""
import sys, json, argparse, hashlib
import numpy as np, torch
from scipy.ndimage import binary_dilation
sys.path.insert(0, "src")
from trailinpaint.data import load_frame, Normalizer, PATCH
from trailinpaint.predict import load_model
from trailinpaint.diffusion import ConditionalDiffusion
from trailinpaint.pipeline import local_sky
from trailinpaint.fits_out import write_product

ap = argparse.ArgumentParser()
ap.add_argument("--frame", default="data/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits")
ap.add_argument("--mask", default=None, help="npy mask of a real trail (otherwise a synthetic trail is added)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--out", default="results/inpainted_frame.fits")
a = ap.parse_args()
data, hd, meta = load_frame(a.frame)
norm = Normalizer(meta.sigma)
H, W = data.shape
rng = np.random.default_rng(123)
truth = None
if a.mask is None:  # synthetic trail across the full frame, so the truth is known
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    p0, p1 = np.array([0, 700.0]), np.array([W, 2350.0])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    t = (xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]
    perp = np.abs(-(xx - p0[0]) * d[1] + (yy - p0[1]) * d[0])
    w = 1.3 * meta.psf_sigma
    flux = 80 * meta.sigma * (1 + 0.25 * np.sin(t / 15.0)) * np.exp(-0.5 * (perp / w) ** 2)
    flux += rng.normal(0, 1, flux.shape) * np.sqrt(flux / meta.gain)
    truth = data.copy()
    observed = np.minimum(data + flux, meta.saturate).astype(np.float32)
    mask = binary_dilation(flux > 0.5 * meta.sigma, iterations=1)
    mask_source = "synthetic trail (80 sigma, known truth)"
else:
    observed, mask = data, np.load(a.mask) > 0
    mask_source = a.mask
# tiles of 64x64 covering every masked pixel (stride 32 over the bounding grid, keep tiles that touch the mask)
tiles = [(y, x) for y in range(0, H - PATCH + 1, 32) for x in range(0, W - PATCH + 1, 32)
         if mask[y:y + PATCH, x:x + PATCH].any()]
print(len(tiles), "tiles")
obs_t = np.stack([observed[y:y + PATCH, x:x + PATCH] for y, x in tiles])
m_t = np.stack([mask[y:y + PATCH, x:x + PATCH] for y, x in tiles]).astype(np.float32)
skies = np.array([local_sky(o, m) for o, m in zip(obs_t, m_t)], np.float32)
y_t = np.stack([norm.forward(o, s) for o, s in zip(obs_t, skies)]) * (1 - m_t)
net, ck = load_model("checkpoints/diffusion.pt")
samples = ConditionalDiffusion(net).sample_k(torch.from_numpy(y_t)[:, None], torch.from_numpy(m_t)[:, None],
                                             k=a.k, steps=a.steps, seed=a.seed)[:, :, 0].numpy()
# stitch each sample index separately with a tent window, then mean / std over samples
win = np.outer(np.hanning(PATCH + 2)[1:-1], np.hanning(PATCH + 2)[1:-1]).astype(np.float32)
acc = np.zeros((a.k, H, W), np.float32); wsum = np.zeros((H, W), np.float32)
for i, (y, x) in enumerate(tiles):
    wsum[y:y + PATCH, x:x + PATCH] += win
    for k in range(a.k):
        acc[k, y:y + PATCH, x:x + PATCH] += win * norm.inverse(samples[k, i], skies[i])
st = acc / np.maximum(wsum, 1e-6)
recon = observed.copy(); recon[mask] = st.mean(0)[mask]
sd = np.zeros_like(observed); sd[mask] = st.std(0)[mask]
q90 = json.load(open("results/metrics.json"))["calibration"]["q"][8]
qual, cards = write_product(a.out, hd, observed, recon, mask, sd, q90, meta.sigma,
                            {"version": ck["version"], "seed": a.seed, "k": a.k, "steps": a.steps, "mask_source": mask_source})
info = cards | {"sci_md5": hashlib.md5(recon.tobytes()).hexdigest(), "tiles": len(tiles)}
if truth is not None:
    info["rmse_in_mask_sigma"] = float(np.sqrt(np.mean(((recon - truth)[mask] / meta.sigma) ** 2)))
np.savez_compressed(a.out.replace(".fits", "_view.npz"), observed=observed, recon=recon, mask=mask, sd=sd, qual=qual,
                    truth=truth if truth is not None else np.zeros(1))
json.dump(info, open(a.out.replace(".fits", ".json"), "w"), indent=2, default=str)
print(json.dumps(info, indent=1, default=str))
