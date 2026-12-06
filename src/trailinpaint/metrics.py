"""Metrics used in the ethics experiments: masked error, source detection matching, calibration."""
import numpy as np
from scipy.stats import norm as gauss
from photutils.detection import DAOStarFinder
import warnings
warnings.filterwarnings("ignore")


def masked_rmse_sigma(pred_phys, clean_phys, mask, sigma):
    r = (pred_phys - clean_phys) / sigma
    return np.array([np.sqrt(np.mean(ri[mi > 0] ** 2)) if mi.any() else np.nan for ri, mi in zip(r, mask)])


def find_sources(img_phys, sky, sigma, fwhm, thresh=5.0):
    f = DAOStarFinder(fwhm=fwhm, threshold=thresh * sigma, exclude_border=True)
    t = f(img_phys - sky)
    if t is None:
        return np.zeros((0, 2)), np.zeros(0)
    return np.stack([t["xcentroid"], t["ycentroid"]], 1), np.array(t["flux"])


def match_sources(truth_xy, pred_xy, mask, radius=2.0):
    """Counts only sources whose position falls inside the mask (the reconstructed area)."""
    def inside(xy):
        if len(xy) == 0:
            return np.zeros(0, bool)
        xi = np.clip(np.round(xy[:, 0]).astype(int), 0, mask.shape[1] - 1)
        yi = np.clip(np.round(xy[:, 1]).astype(int), 0, mask.shape[0] - 1)
        return mask[yi, xi] > 0
    T, P = truth_xy[inside(truth_xy)], pred_xy[inside(pred_xy)]
    if len(T) == 0 or len(P) == 0:
        return 0, len(T), len(P), P  # recovered, missed, invented, invented positions
    d = np.sqrt(((T[:, None] - P[None]) ** 2).sum(-1))
    matched_t, matched_p = set(), set()
    for i, j in sorted(zip(*np.where(d < radius)), key=lambda ij: d[ij]):
        if i not in matched_t and j not in matched_p:
            matched_t.add(i); matched_p.add(j)
    inv = np.array([p for j, p in enumerate(P) if j not in matched_p]).reshape(-1, 2)
    return len(matched_t), len(T) - len(matched_t), len(P) - len(matched_p), inv


def coverage_curve(mu, s, t, levels):
    """Empirical coverage of Gaussian central intervals mu +- z*s for each nominal level."""
    z = np.abs(t - mu) / np.maximum(s, 1e-6)
    return np.array([np.mean(z <= gauss.ppf(0.5 + p / 2)) for p in levels])


def conformal_quantiles(mu, s, t, levels):
    """Split-conformal: normalised scores |t-mu|/s on the calibration set; returns q_p for each level."""
    z = np.sort(np.abs(t - mu) / np.maximum(s, 1e-6))
    n = len(z)
    return np.array([z[min(n - 1, int(np.ceil((n + 1) * p)) - 1)] for p in levels])


def conformal_coverage(mu, s, t, q):
    z = np.abs(t - mu) / np.maximum(s, 1e-6)
    return np.array([np.mean(z <= qi) for qi in q])
