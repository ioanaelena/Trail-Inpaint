"""Loading ZTF science images, reversible normalisation, spatial splits and patch sampling."""
from dataclasses import dataclass
import numpy as np
from astropy.io import fits

PATCH = 64


@dataclass
class FrameMeta:
    sky: float          # global sky level (ADU)
    sigma: float        # robust background noise (ADU)
    psf_sigma: float    # Gaussian PSF sigma (pixels), from header SEEING / PIXSCALE
    saturate: float     # saturation level (ADU)
    gain: float         # e-/ADU
    name: str


def load_frame(path):
    with fits.open(path) as h:
        data = h[0].data.astype(np.float32)
        hd = h[0].header
    data = np.nan_to_num(data, nan=float(np.nanmedian(data)))
    sky = float(np.median(data))
    sigma = float(1.4826 * np.median(np.abs(data - sky)))
    fwhm_px = float(hd.get("SEEING", 2.5)) / float(hd.get("PIXSCALE", 1.0))
    meta = FrameMeta(sky=sky, sigma=sigma, psf_sigma=fwhm_px / 2.3548,
                     saturate=float(hd.get("SATURATE", 50000.0)), gain=float(hd.get("GAIN", 6.2)),
                     name=str(path).split("/")[-1])
    return data, hd, meta


class Normalizer:
    """Reversible asinh stretch: n = asinh((x - sky) / a) / b, clipped to [LO, HI].
    Keeps faint sky linear-ish and compresses bright stars, and can be inverted for photometry."""
    LO, HI = -1.0, 4.0

    def __init__(self, sigma, a_sigmas=2.0, b=2.5):
        self.a = a_sigmas * sigma
        self.b = b

    def forward(self, x, sky):
        return np.clip(np.arcsinh((x - sky) / self.a) / self.b, self.LO, self.HI).astype(np.float32)

    def inverse(self, n, sky):
        return (sky + self.a * np.sinh(np.asarray(n, dtype=np.float64) * self.b)).astype(np.float32)


# Spatial split along the y axis (rows), so train / calibration / test never share sky.
SPLITS = {"train": (0, 2150), "cal": (2150, 2615), "test": (2615, 3080)}


def grid_patches(data, split, step=PATCH):
    y0, y1 = SPLITS[split]
    out, pos = [], []
    for y in range(y0, y1 - PATCH + 1, step):
        for x in range(0, data.shape[1] - PATCH + 1, step):
            out.append(data[y:y + PATCH, x:x + PATCH])
            pos.append((y, x))
    return np.stack(out), np.array(pos)


def random_patches(data, split, n, rng):
    y0, y1 = SPLITS[split]
    ys = rng.integers(y0, y1 - PATCH + 1, n)
    xs = rng.integers(0, data.shape[1] - PATCH + 1, n)
    p = np.stack([data[y:y + PATCH, x:x + PATCH] for y, x in zip(ys, xs)])
    k = rng.integers(0, 4, n)
    flip = rng.random(n) < 0.5
    return np.stack([np.rot90(q[:, ::-1] if f else q, kk) for q, kk, f in zip(p, k, flip)]).copy()


def crowding(patch, sky, sigma, thresh=5.0):
    """Fraction of pixels more than `thresh` sigma above the local sky: a simple source-density proxy."""
    return float(np.mean(patch - sky > thresh * sigma))
