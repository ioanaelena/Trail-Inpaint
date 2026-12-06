"""Figures for the report / slides, from results/*.json and cached predictions."""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
sys.path.insert(0, "src")
from trailinpaint.data import FrameMeta
from trailinpaint.predict import to_physical

INK, INK2, GRID = "#0B1026", "#4A5568", "#E2E6EE"
COL = {"Mask only (sky fill)": "#8A94A8", "Biharmonic interpolation": "#2B6CB0", "U-Net (deterministic)": "#3B9C6B",
       "Diffusion (mean of K)": "#C2691A", "Diffusion (single sample)": "#C2691A"}
SHORT = {"Mask only (sky fill)": "Mask only", "Biharmonic interpolation": "Biharmonic", "U-Net (deterministic)": "U-Net",
         "Diffusion (mean of K)": "Diffusion\n(mean)", "Diffusion (single sample)": "Diffusion\n(1 sample)"}
SKY = LinearSegmentedColormap.from_list("sky", ["#05070F", "#1B2440", "#9DB3D9", "#F4F7FF"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#B8C0D0", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 13, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left"})
R = json.load(open("results/metrics.json"))
meta = FrameMeta(**json.load(open("data/frame_meta.json")))
OUT = "results/figures/"


def bars(ax, labels, values, colors, hatches=None, fmt="{:.1f}"):
    x = np.arange(len(labels))
    b = ax.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=2)
    for i, (r, v) in enumerate(zip(b, values)):
        if hatches and hatches[i]:
            r.set_hatch("///"); r.set_edgecolor("white")
        ax.text(r.get_x() + r.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, labels, fontsize=10)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)


# 1. qualitative grid
d = np.load("data/test.npz"); p = dict(np.load("results/preds_test.npz", allow_pickle=True))
ph = lambda a: to_physical(a, p["sky"], meta)
imgs = {"Observed": d["observed"], "Truth": d["clean"], "Biharmonic": ph(p["pred_biharmonic"]), "U-Net": ph(p["pred_unet"]),
        "Diffusion (mean)": ph(p["pred_diffusion"])}
sd = to_physical(p["samples"].astype(np.float32).reshape(-1, 64, 64), np.tile(p["sky"], p["samples"].shape[0]), meta).reshape(p["samples"].shape).std(0)
crowd = d["crowding"]; mfrac = p["m"].mean((1, 2))
cand = np.where((mfrac > 0.12) & (mfrac < 0.35))[0]
pick = [cand[np.argsort(crowd[cand])[int(q * (len(cand) - 1))]] for q in (0.35, 0.7, 0.9, 0.98)]
fig, ax = plt.subplots(len(pick), 7, figsize=(14, 2.15 * len(pick)))
for r, i in enumerate(pick):
    st = lambda a: np.arcsinh((a - p["sky"][i]) / (2 * meta.sigma))
    hi = np.percentile(st(d["clean"][i]), 99.5)
    for c, (name, arr) in enumerate(imgs.items()):
        ax[r, c].imshow(st(arr[i]), cmap=SKY, vmin=-1, vmax=hi, origin="lower")
    ax[r, 5].imshow(p["m"][i], cmap=ListedColormap(["#0B1026", "#F2A541"]), origin="lower")
    u = np.where(p["m"][i] > 0, sd[i] / meta.sigma, np.nan)
    ax[r, 6].imshow(u, cmap="magma", vmin=0, vmax=np.nanpercentile(sd / meta.sigma, 99), origin="lower")
    ax[r, 6].set_facecolor("#05070F")
for c, t in enumerate(list(imgs) + ["Mask", "Uncertainty"]):
    ax[0, c].set_title(t, fontsize=12, loc="center")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(OUT + "qualitative.png", dpi=170); plt.close()

# 2. invented / deleted stars
det = R["detection"]; names = list(det)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (key, title) in enumerate([("invented_per100", "Invented stars (per 100 patches)"), ("deleted_per100", "Deleted real stars (per 100 patches)")]):
    bars(ax[k], [SHORT[n] for n in names], [det[n][key] for n in names], [COL[n] for n in names],
         [n == "Diffusion (single sample)" for n in names])
    ax[k].set_title(title)
plt.tight_layout(); plt.savefig(OUT + "detection.png", dpi=170); plt.close()

# 3. calibration
c = R["calibration"]; L = np.array(c["levels"]) * 100
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.plot([0, 100], [0, 100], ls="--", lw=2, color="#8A94A8", label="Ideal (honest)")
ax.plot(L, np.array(c["raw"]) * 100, lw=2.5, marker="o", ms=7, color="#2B6CB0", label="Raw diffusion spread")
ax.plot(L, np.array(c["conformal"]) * 100, lw=2.5, marker="o", ms=7, color="#C2691A", label="After conformal calibration")
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_xlabel("Confidence the model claims (%)"); ax.set_ylabel("How often the truth is inside (%)")
ax.set_title("Calibration on held-out test sky (real result)")
ax.legend(frameon=False, loc="lower right", fontsize=10)
plt.tight_layout(); plt.savefig(OUT + "calibration.png", dpi=170); plt.close()

# 4. data bias: error by sky type
bs = pd.DataFrame(R["accuracy_by_sky"]).reindex(names)
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(3); w = 0.16
for j, n in enumerate(names):
    v = bs.loc[n, ["sparse", "medium", "crowded"]].values.astype(float)
    b = ax.bar(x + (j - 2) * w, v, w, color=COL[n], edgecolor="white", linewidth=1.5, label=SHORT[n].replace("\n", " "))
    if n == "Diffusion (single sample)":
        for r_ in b: r_.set_hatch("///")
ax.set_xticks(x, ["Sparse sky", "Medium", "Crowded sky"]); ax.set_ylabel("RMSE inside the trail (σ)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Error grows with crowding"); ax.legend(frameon=False, ncol=5, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.12))
plt.tight_layout(); plt.savefig(OUT + "bias_sky.png", dpi=170); plt.close()

# 5. distribution shift + fallback
f = np.load("results/fallback_curves.npz"); S_ = R["shift"]; F_ = R["fallback"]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].scatter(f["u_test"], f["e_test"], s=14, color="#2B6CB0", alpha=0.6, label="Same telescope (test)")
ax[0].scatter(f["u_shift"], f["e_shift"], s=14, color="#C2691A", alpha=0.6, marker="^", label="'Other telescope' (shifted)")
ax[0].set_yscale("log")
ax[0].axvline(float(f["tau"]), color=INK, lw=1.5, ls="--")
ax[0].text(float(f["tau"]), ax[0].get_ylim()[1] * 0.8, "  fallback threshold", va="top", fontsize=9, color=INK)
ax[0].set_xlabel("Model uncertainty in the trail (σ)"); ax[0].set_ylabel("Real error (RMSE, σ)")
ax[0].set_title(f"Uncertainty vs real error (Spearman {F_['spearman_unc_err_test']:.2f})")
ax[0].legend(frameon=False, fontsize=9, loc="lower right")
ax[0].grid(True, color=GRID); ax[0].set_axisbelow(True)
labels = ["Same telescope", "'Other telescope'"]
vals = [F_["test_flagged"] * 100, S_["shift_flagged_by_uncertainty"] * 100]
bars(ax[1], labels, vals, ["#2B6CB0", "#C2691A"], fmt="{:.0f}%")
ax[1].set_ylim(0, 105); ax[1].set_title("Patches sent to mask-only fallback")
plt.tight_layout(); plt.savefig(OUT + "shift.png", dpi=170); plt.close()

# 6. photometry
ph_ = pd.read_csv("results/tables/photometry.csv")
ph_["bin"] = pd.cut(ph_["covered"], [0, 0.25, 0.5, 0.75, 1.0], labels=["0-25%", "25-50%", "50-75%", "75-100%"])
fig, ax = plt.subplots(figsize=(8, 4.3))
for n in ["Mask only (sky fill)", "Biharmonic interpolation", "U-Net (deterministic)", "Diffusion (mean of K)"]:
    s = ph_[ph_.method == n].groupby("bin", observed=False)["rel_err"].median() * 100
    ax.plot(range(4), s.values, marker="o", lw=2.5, ms=7, color=COL[n], label=SHORT[n].replace("\n", " "))
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(range(4), ["0-25%", "25-50%", "50-75%", "75-100%"]); ax.set_xlabel("Share of the star hidden under the trail")
ax.set_ylabel("Median flux error (%)"); ax.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Brightness of stars partly under the trail"); ax.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(OUT + "photometry.png", dpi=170); plt.close()
print("figures written")
