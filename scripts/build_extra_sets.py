"""Builds two extra evaluation sets:
- test_shift: the same held-out sky, degraded to look like another telescope (PSF 1.8x wider, noise 2x).
- phot: test patches with an injected star of known flux placed on the edge of the trail mask."""
import sys, json
import numpy as np
from scipy.ndimage import gaussian_filter, binary_erosion
sys.path.insert(0, "src")
from trailinpaint.data import load_frame, grid_patches, crowding, FrameMeta
from trailinpaint.pipeline import make_example

FRAME = sys.argv[1] if len(sys.argv) > 1 else "data/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits"
data, hd, meta = load_frame(FRAME)

# ---- distribution shift ("another telescope") ----
rng = np.random.default_rng(7)
extra = np.sqrt((1.8 * meta.psf_sigma) ** 2 - meta.psf_sigma ** 2)
blur = gaussian_filter(data - meta.sky, extra)
cur = 1.4826 * np.median(np.abs(blur - np.median(blur)))
noise = np.sqrt(max((2 * meta.sigma) ** 2 - cur ** 2, 0))
shifted = (blur + meta.sky + rng.normal(0, noise, data.shape)).astype(np.float32)
s_sigma = float(1.4826 * np.median(np.abs(shifted - np.median(shifted))))
meta_s = FrameMeta(sky=meta.sky, sigma=s_sigma, psf_sigma=1.8 * meta.psf_sigma, saturate=meta.saturate,
                   gain=meta.gain, name="shifted")
json.dump(meta_s.__dict__, open("data/frame_meta_shift.json", "w"), indent=2)
clean, pos = grid_patches(shifted, "test")
rng = np.random.default_rng(2028)
ex = [make_example(c, rng, meta_s) for c in clean]
np.savez_compressed("data/test_shift.npz", clean=clean, observed=np.stack([e[0] for e in ex]),
                    mask=np.stack([e[1] for e in ex]), crowding=np.array([crowding(c, meta_s.sky, meta_s.sigma) for c in clean]), pos=pos,
                    params=np.array([[e[2]["peak_sigmas"], e[2]["width_px"], e[2]["n_trails"]] for e in ex]))
print("shift: sigma %.2f -> %.2f, psf %.2f -> %.2f px" % (meta.sigma, s_sigma, meta.psf_sigma, meta_s.psf_sigma))

# ---- photometry: star of known flux on the mask edge ----
t = np.load("data/test.npz")
rng = np.random.default_rng(99)
yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
C, O, F, XY, COV = [], [], [], [], []
for c, o, m in zip(t["clean"], t["observed"], t["mask"]):
    edge = (m > 0) & ~binary_erosion(m > 0)
    ys, xs = np.where(edge[8:-8, 8:-8]); ys, xs = ys + 8, xs + 8
    j = rng.integers(len(ys))
    cx, cy = xs[j] + rng.uniform(-1.5, 1.5), ys[j] + rng.uniform(-1.5, 1.5)
    peak = float(np.exp(rng.uniform(np.log(10), np.log(500)))) * meta.sigma
    star = peak * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / meta.psf_sigma ** 2)
    star = star + rng.normal(0, 1, star.shape) * np.sqrt(star / meta.gain)
    C.append(c + star); O.append(np.minimum(o + star, meta.saturate))
    F.append(peak * 2 * np.pi * meta.psf_sigma ** 2); XY.append((cx, cy))
    COV.append(float((star * m).sum() / star.sum()))
np.savez_compressed("data/phot.npz", clean=np.stack(C).astype(np.float32), observed=np.stack(O).astype(np.float32),
                    mask=t["mask"], flux=np.array(F), xy=np.array(XY), covered=np.array(COV), crowding=t["crowding"], params=t["params"])
print("phot: covered fraction median %.2f" % np.median(COV))
