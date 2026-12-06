"""Builds the fixed calibration and test sets (seeded) from the held-out regions of the ZTF frame."""
import sys, json, argparse
import numpy as np
sys.path.insert(0, "src")
from trailinpaint.data import load_frame, grid_patches, crowding
from trailinpaint.pipeline import make_example

ap = argparse.ArgumentParser()
ap.add_argument("--frame", default="data/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits")
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()
data, hd, meta = load_frame(a.frame)
print(meta)
json.dump(meta.__dict__, open("data/frame_meta.json", "w"), indent=2)
for split, seed in [("cal", a.seed), ("test", a.seed + 1)]:
    rng = np.random.default_rng(seed)
    clean, pos = grid_patches(data, split)
    obs, masks, params = [], [], []
    for c in clean:
        o, m, p = make_example(c, rng, meta)
        obs.append(o); masks.append(m); params.append([p["peak_sigmas"], p["width_px"], p["n_trails"]])
    crowd = np.array([crowding(c, meta.sky, meta.sigma) for c in clean])
    np.savez_compressed(f"data/{split}.npz", clean=clean, observed=np.stack(obs), mask=np.stack(masks),
                        params=np.array(params), crowding=crowd, pos=pos)
    print(split, clean.shape, "mask frac %.3f" % np.stack(masks).mean(), "crowding pct", np.percentile(crowd, [33, 66]))
