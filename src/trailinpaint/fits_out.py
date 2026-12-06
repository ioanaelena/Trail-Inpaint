"""Principle 3 (transparency) and 4 (traceability): the reconstruction is never handed out on its own.
The output FITS keeps the reconstruction, the original pixels, the mask, the uncertainty and a 3-level
quality map, plus header keywords and HISTORY lines saying exactly what the AI did."""
import hashlib, datetime
import numpy as np
from astropy.io import fits

QUALITY_LEVELS = {0: "not inpainted", 1: "inpainted, reliable", 2: "inpainted, use with caution", 3: "inpainted, do not measure"}


def quality_map(mask, halfwidth90_sigma, t1=2.5, t2=5.0):
    q = np.zeros(mask.shape, np.uint8)
    m = mask > 0
    q[m] = 1
    q[m & (halfwidth90_sigma > t1)] = 2
    q[m & (halfwidth90_sigma > t2)] = 3
    return q


def write_product(path, header, original, recon, mask, sd, q90, sigma, info):
    hw = q90 * sd / sigma
    qual = quality_map(mask, hw)
    h = header.copy()
    frac = float(mask.mean())
    cards = [("INPAINT", True, "Satellite-trail pixels were reconstructed by AI"),
             ("INPMODEL", info["version"], "Model version (config hash)"),
             ("INPSEED", info["seed"], "Random seed of the diffusion sampler"),
             ("INPNSAMP", info["k"], "Number of diffusion samples (mean -> SCI)"),
             ("INPSTEPS", info["steps"], "DDIM sampling steps"),
             ("INPFRAC", round(frac, 6), "Fraction of pixels inpainted"),
             ("INPCONF", round(float(q90), 4), "Conformal factor: 90% interval = SCI +- INPCONF*UNCERT"),
             ("INPQ1", round(float(np.mean(qual[mask > 0] == 1)), 4), "Inpainted fraction: reliable"),
             ("INPQ2", round(float(np.mean(qual[mask > 0] == 2)), 4), "Inpainted fraction: use with caution"),
             ("INPQ3", round(float(np.mean(qual[mask > 0] == 3)), 4), "Inpainted fraction: do not measure"),
             ("ORIGMD5", hashlib.md5(original.tobytes()).hexdigest(), "MD5 of the original pixels")]
    for k, v, c in cards:
        h[k] = (v, c)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for line in [f"{now} trail mask from {info['mask_source']}",
                 f"{now} inpainted with conditional diffusion {info['version']}, K={info['k']}, seed={info['seed']}",
                 "SCI = mean of samples inside MASK; original pixels outside MASK unchanged",
                 "UNCERT = std of samples (ADU); QUALITY 0=none 1=reliable 2=caution 3=do not measure",
                 "Inpainted pixels must not be used for discovery claims or precise photometry"]:
        h.add_history(line)
    hdus = [fits.PrimaryHDU(recon.astype(np.float32), header=h),
            fits.ImageHDU(original.astype(np.float32), name="ORIGINAL"),
            fits.ImageHDU(mask.astype(np.uint8), name="MASK"),
            fits.ImageHDU(sd.astype(np.float32), name="UNCERT"),
            fits.ImageHDU(qual, name="QUALITY")]
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return qual, {k: v for k, v, _ in cards}
