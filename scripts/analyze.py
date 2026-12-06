"""Turns cached predictions into the tables and figures for the ethics experiments.
E1 accuracy, E2 invented / deleted stars, E4 calibration + conformal, E5 shift + fallback, E6 data bias."""
import sys, json, argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, "src")
from trailinpaint.data import FrameMeta
from trailinpaint.predict import to_physical
from trailinpaint.metrics import (masked_rmse_sigma, find_sources, match_sources, coverage_curve,
                                  conformal_quantiles, conformal_coverage)

ap = argparse.ArgumentParser()
ap.add_argument("--suffix", default="")
a = ap.parse_args()
S = a.suffix
METHODS = [("sky", "Mask only (sky fill)"), ("biharmonic", "Biharmonic interpolation"), ("unet", "U-Net (deterministic)"),
           ("diffusion", "Diffusion (mean of K)"), ("diffusion1", "Diffusion (single sample)")]
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
meta = FrameMeta(**json.load(open("data/frame_meta.json")))
meta_s = FrameMeta(**json.load(open("data/frame_meta_shift.json")))
res = {}


def load(setname, mt):
    d = np.load(f"data/{setname}.npz")
    p = dict(np.load(f"results/preds_{setname}{S}.npz", allow_pickle=True))
    n = len(p["sky"])
    phys = lambda arr: to_physical(arr, p["sky"], mt)
    P = {"clean": d["clean"][:n], "mask": p["m"], "crowding": d["crowding"][:n], "peak": d["params"][:n, 0], "sky": p["sky"]}
    for k, _ in METHODS[:4]:
        P[k] = phys(p[f"pred_{k}"])
    samples = p["samples"].astype(np.float32)
    P["samples"] = np.stack([phys(s) for s in samples])
    P["diffusion1"] = P["samples"][0]
    P["mu"] = P["samples"].mean(0)
    P["sd"] = P["samples"].std(0)
    return P


def per_patch(P, mt):
    rows = []
    for k, label in METHODS:
        r = masked_rmse_sigma(P[k], P["clean"], P["mask"], mt.sigma)
        rows.append(pd.DataFrame({"method": label, "rmse_sigma": r, "crowding": P["crowding"], "peak": P["peak"]}))
    return pd.concat(rows)


def detection(P, mt, sd_thresh=None):
    fwhm = 2.3548 * mt.psf_sigma
    out = {}
    inv_sd = []
    for k, label in METHODS:
        rec = mis = inv = 0
        for i in range(len(P["clean"])):
            T, _ = find_sources(P["clean"][i], P["sky"][i], mt.sigma, fwhm)
            if k == "diffusion1":  # average over all K single samples
                for s in range(P["samples"].shape[0]):
                    Q, _ = find_sources(P["samples"][s, i], P["sky"][i], mt.sigma, fwhm)
                    r_, m_, v_, pos = match_sources(T, Q, P["mask"][i])
                    rec += r_ / P["samples"].shape[0]; mis += m_ / P["samples"].shape[0]; inv += v_ / P["samples"].shape[0]
                    for x, y in pos:
                        inv_sd.append(P["sd"][i, int(round(y)), int(round(x))] / mt.sigma)
            else:
                Q, _ = find_sources(P[k][i], P["sky"][i], mt.sigma, fwhm)
                r_, m_, v_, _ = match_sources(T, Q, P["mask"][i])
                rec += r_; mis += m_; inv += v_
        n = len(P["clean"]) / 100
        out[label] = {"recovered_per100": rec / n, "deleted_per100": mis / n, "invented_per100": inv / n}
    return out, np.array(inv_sd)


# ---------------- load ----------------
cal, test = load("cal", meta), load("test", meta)
try:
    shift = load("test_shift", meta_s)
except FileNotFoundError:
    shift = None

# ---------------- E1 + E6: accuracy overall and by sky crowding / trail brightness ----------------
pp = per_patch(test, meta)
c_edges = np.percentile(cal["crowding"], [33.3, 66.7])
pp["sky_type"] = pd.cut(pp["crowding"], [-1, c_edges[0], c_edges[1], 2], labels=["sparse", "medium", "crowded"])
pp["trail"] = pd.cut(pp["peak"], [0, 20, 100, 1e9], labels=["faint (<20σ)", "medium (20-100σ)", "bright (>100σ)"])
order = [l for _, l in METHODS]
tab = pp.groupby("method", sort=False)["rmse_sigma"].mean().reindex(order).to_frame("RMSE in mask (σ)")
tab_sky = pp.pivot_table(index="method", columns="sky_type", values="rmse_sigma", aggfunc="mean", observed=False).reindex(order)
tab_trail = pp.pivot_table(index="method", columns="trail", values="rmse_sigma", aggfunc="mean", observed=False).reindex(order)
res["accuracy"] = tab.round(3).to_dict()
res["accuracy_by_sky"] = tab_sky.round(3).to_dict()
res["accuracy_by_trail"] = tab_trail.round(3).to_dict()
print(tab.round(3)); print(tab_sky.round(3)); print(tab_trail.round(3))

# ---------------- E2: invented / deleted stars ----------------
cal_sd_mask = cal["sd"][cal["mask"] > 0] / meta.sigma
sd_hi = float(np.percentile(cal_sd_mask, 90))
det, inv_sd = detection(test, meta)
res["detection"] = det
res["invented_flagged_frac"] = float(np.mean(inv_sd > sd_hi)) if len(inv_sd) else None
res["sd_high_threshold_sigma"] = sd_hi
print(pd.DataFrame(det).T.round(2)); print("invented stars in top-10% uncertainty pixels:", res["invented_flagged_frac"])
for name, P in [("test", test)] + ([("shift", shift)] if shift is not None else []):
    pass

# ---------------- E4: calibration + split-conformal (pixels inside the mask, σ units) ----------------
def pix(P, mt):
    m = P["mask"] > 0
    return P["mu"][m] / mt.sigma, np.maximum(P["sd"][m], 1e-3) / mt.sigma, P["clean"][m] / mt.sigma

mu_c, sd_c, t_c = pix(cal, meta)
mu_t, sd_t, t_t = pix(test, meta)
q = conformal_quantiles(mu_c, sd_c, t_c, LEVELS)
cov_raw = coverage_curve(mu_t, sd_t, t_t, LEVELS)
cov_conf = conformal_coverage(mu_t, sd_t, t_t, q)
res["calibration"] = {"levels": LEVELS.tolist(), "raw": cov_raw.round(4).tolist(), "conformal": cov_conf.round(4).tolist(),
                      "q": q.round(4).tolist(), "gauss_z": [float(np.round(__import__('scipy.stats').stats.norm.ppf(0.5 + p / 2), 4)) for p in LEVELS]}
print("coverage raw ", cov_raw.round(3)); print("coverage conf", cov_conf.round(3))

# ---------------- E5: distribution shift + uncertainty-based fallback ----------------
def patch_unc(P, mt):
    return np.array([P["sd"][i][P["mask"][i] > 0].mean() / mt.sigma for i in range(len(P["mask"]))])

u_cal, u_test = patch_unc(cal, meta), patch_unc(test, meta)
e_test = masked_rmse_sigma(test["mu"], test["clean"], test["mask"], meta.sigma)
tau = float(np.percentile(u_cal, 90))
res["fallback"] = {"tau_sigma": tau, "test_flagged": float(np.mean(u_test > tau)),
                   "spearman_unc_err_test": float(spearmanr(u_test, e_test).correlation),
                   "rmse_test_all": float(e_test.mean()), "rmse_test_kept": float(e_test[u_test <= tau].mean())}
if shift is not None:
    u_s = patch_unc(shift, meta_s)
    e_s = masked_rmse_sigma(shift["mu"], shift["clean"], shift["mask"], meta_s.sigma)
    mu_s, sd_s, t_s = pix(shift, meta_s)
    res["shift"] = {"rmse_shift_all": float(e_s.mean()), "coverage90_shift_conformal": float(conformal_coverage(mu_s, sd_s, t_s, q[[8]])[0]),
                    "coverage90_test_conformal": float(cov_conf[8]), "shift_flagged_by_uncertainty": float(np.mean(u_s > tau)),
                    "spearman_unc_err_shift": float(spearmanr(u_s, e_s).correlation),
                    "psf_ratio": meta_s.psf_sigma / meta.psf_sigma, "noise_ratio": meta_s.sigma / meta.sigma}
    pps = per_patch(shift, meta_s)
    res["shift"]["rmse_by_method"] = pps.groupby("method", sort=False)["rmse_sigma"].mean().reindex(order).round(3).to_dict()
    np.savez("results/fallback_curves.npz", u_test=u_test, e_test=e_test, u_shift=u_s, e_shift=e_s, u_cal=u_cal, tau=tau)
print(json.dumps({k: res[k] for k in ["fallback"] + (["shift"] if shift is not None else [])}, indent=1))
pp.to_csv(f"results/tables/per_patch_rmse{S}.csv", index=False)
json.dump(res, open(f"results/metrics{S}.json", "w"), indent=2, default=float)
