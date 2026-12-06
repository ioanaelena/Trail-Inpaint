"""Physically motivated synthetic satellite trails: PSF-convolved line profile, width set by seeing,
log-uniform brightness, brightness variation along the trail (tumbling), optional glint, photon noise,
saturation, and sometimes a second crossing trail. Returns the trail image and a detector-style mask."""
import numpy as np
from scipy.ndimage import binary_dilation


def _one_trail(shape, rng, psf_sigma, sigma_noise, peak_sigmas, width_factor):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    theta = rng.uniform(0, np.pi)
    c = np.array([rng.uniform(0.25 * W, 0.75 * W), rng.uniform(0.25 * H, 0.75 * H)])
    d = np.array([np.cos(theta), np.sin(theta)])
    t = (xx - c[0]) * d[0] + (yy - c[1]) * d[1]
    perp = np.abs(-(xx - c[0]) * d[1] + (yy - c[1]) * d[0])
    w = psf_sigma * width_factor
    amp = peak_sigmas * sigma_noise
    mod = 1.0 + rng.uniform(0, 0.35) * np.sin(t / rng.uniform(6, 25) + rng.uniform(0, 6.28))
    if rng.random() < 0.15:  # glint: short bright flash along the trail
        mod = mod + rng.uniform(1, 4) * np.exp(-0.5 * ((t - rng.uniform(-20, 20)) / rng.uniform(2, 6)) ** 2)
    return (amp * mod * np.exp(-0.5 * (perp / w) ** 2)).astype(np.float32), perp, w


def simulate_trail(shape, rng, psf_sigma, sigma_noise, saturate, gain, sky,
                   peak_range=(3.0, 300.0), width_range=(0.9, 1.8), p_second=0.1, mask_thresh=0.5):
    peak = float(np.exp(rng.uniform(np.log(peak_range[0]), np.log(peak_range[1]))))
    wf = float(rng.uniform(*width_range))
    flux, _, _ = _one_trail(shape, rng, psf_sigma, sigma_noise, peak, wf)
    n_trails = 1
    if rng.random() < p_second:
        f2, _, _ = _one_trail(shape, rng, psf_sigma, sigma_noise,
                              float(np.exp(rng.uniform(np.log(peak_range[0]), np.log(peak_range[1])))), float(rng.uniform(*width_range)))
        flux = flux + f2
        n_trails = 2
    noise = rng.normal(0, 1, shape).astype(np.float32) * np.sqrt(np.maximum(flux, 0) / gain)
    # Detector-style mask: where the trail adds more than mask_thresh * sigma, dilated by 1 pixel.
    mask = binary_dilation(flux > mask_thresh * sigma_noise, iterations=1)
    params = {"peak_sigmas": peak, "width_px": wf * psf_sigma, "n_trails": n_trails}
    return flux + noise, mask.astype(np.float32), params


def apply_trail(clean, trail, saturate):
    return np.minimum(clean + trail, saturate).astype(np.float32)
