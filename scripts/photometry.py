"""E3: photometric bias. Stars of known flux sit on the edge of the trail mask; we measure their
aperture flux on each reconstruction and compare with the truth."""
import sys, json, argparse
import numpy as np, pandas as pd
from photutils.aperture import CircularAperture, aperture_photometry
sys.path.insert(0, "src")
from trailinpaint.data import FrameMeta
from trailinpaint.predict import to_physical

ap_ = argparse.ArgumentParser(); ap_.add_argument("--suffix", default=""); a = ap_.parse_args()
meta = FrameMeta(**json.load(open("data/frame_meta.json")))
d = np.load("data/phot.npz"); p = dict(np.load(f"results/preds_phot{a.suffix}.npz", allow_pickle=True))
n = len(p["sky"]); r = 1.5 * 2.3548 * meta.psf_sigma
phys = lambda arr: to_physical(arr, p["sky"], meta)

def apflux(img, xy, sky):
    return float(aperture_photometry(img - sky, CircularAperture(xy, r))["aperture_sum"][0])

truth = np.array([apflux(d["clean"][i], d["xy"][i], p["sky"][i]) for i in range(n)])
rows = []
preds = {"Mask only (sky fill)": phys(p["pred_sky"]), "Biharmonic interpolation": phys(p["pred_biharmonic"]),
         "U-Net (deterministic)": phys(p["pred_unet"]), "Diffusion (mean of K)": phys(p["pred_diffusion"])}
for name, img in preds.items():
    f = np.array([apflux(img[i], d["xy"][i], p["sky"][i]) for i in range(n)])
    rows.append(pd.DataFrame({"method": name, "rel_err": (f - truth) / truth, "covered": d["covered"][:n]}))
samples = p["samples"].astype(np.float32)
sf = np.array([[apflux(to_physical(samples[k][i:i + 1], p["sky"][i:i + 1], meta)[0], d["xy"][i], p["sky"][i])
                for i in range(n)] for k in range(samples.shape[0])])
lo, hi = np.percentile(sf, 5, axis=0), np.percentile(sf, 95, axis=0)
df = pd.concat(rows)
df["covered_bin"] = pd.cut(df["covered"], [0, 0.25, 0.5, 0.75, 1.0], labels=["0-25%", "25-50%", "50-75%", "75-100%"])
tab = df.pivot_table(index="method", columns="covered_bin", values="rel_err", aggfunc="median", observed=False)
tab_abs = df.assign(a=df.rel_err.abs()).pivot_table(index="method", columns="covered_bin", values="a", aggfunc="median", observed=False)
out = {"median_rel_bias": tab.round(3).to_dict(), "median_abs_rel_err": tab_abs.round(3).to_dict(),
       "diffusion_90pct_interval_coverage": float(np.mean((truth >= lo) & (truth <= hi))),
       "diffusion_interval_rel_width_median": float(np.median((hi - lo) / truth))}
print(tab.round(3)); print(tab_abs.round(3)); print(out["diffusion_90pct_interval_coverage"])
df.to_csv(f"results/tables/photometry{a.suffix}.csv", index=False)
json.dump(out, open(f"results/photometry{a.suffix}.json", "w"), indent=2)
