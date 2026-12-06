# Model card: uncertainty-aware diffusion inpainting of satellite trails

## What it does
Fills the pixels covered by a satellite trail in a calibrated astronomical image and returns, for every
filled pixel, how much it can be trusted. The output is always the reconstruction **plus** its
uncertainty, mask and quality flags (see `src/trailinpaint/fits_out.py`), never a "clean picture" alone.

## Model
- Conditional denoising diffusion model (Palette-style), U-Net noise predictor (~0.74 M parameters,
  channels 16/32/64, one self-attention block), cosine noise schedule, T = 1000.
- Input: noisy image, masked observation, mask. Loss weighted on the masked pixels.
- Inference: DDIM, 25 steps, K = 8 samples per input (seeded). Mean = reconstruction,
  standard deviation = uncertainty, rescaled by a split-conformal factor for calibrated 90 % intervals.
- Baselines: mask only (sky fill), biharmonic interpolation, deterministic U-Net (same architecture).

## Training data
- One public ZTF r-band science image (field 535, CCD 11, quadrant 3, 11 April 2018, 30 s, seeing 3.4"),
  NASA/IPAC Infrared Science Archive. Taken before Starlink: no real trails.
- Rows 0-2150 for training, 2150-2615 for calibration, 2615-3080 for testing (no shared sky).
- Synthetic trails: Gaussian profile with width 0.9-1.8 x PSF, peak 3-300 sigma (log-uniform),
  brightness variation along the trail, glints (15 %), second crossing trail (10 %), photon noise,
  saturation. Mask = pixels where the trail adds more than 0.5 sigma, dilated by 1 pixel.

## Intended use
Research on satellite-trail mitigation; producing science-ready images where the reconstructed pixels
are flagged and can be down-weighted.

## Out of scope / do not use for
- Discovery claims (new sources, transients) based on inpainted pixels.
- Precise photometry of sources mostly hidden by a trail.
- Instruments, filters or sky types not listed above (other telescopes, other bands, crowded Galactic
  plane, extended nebulae) without re-validation. The uncertainty-based fallback reduces, but does not
  remove, this risk.

## Known limitations
See the results section of `README.md`: error grows with sky crowding, hidden faint stars cannot be
recovered, single diffusion samples invent stars, and calibration from one telescope does not transfer
to another. Trained on a single frame on a CPU, so this is a proof of concept, not a production model.

## Reproducibility and traceability
Every run stores the model version (config hash), random seed, number of samples and steps in the FITS
header and HISTORY. The same seed gives bit-identical output (`results/reproducibility.json`).

## Data credit
ZTF data: supported by the National Science Foundation and a collaboration including Caltech, IPAC, the
Oskar Klein Center at Stockholm University, the University of Maryland, the University of California at
Berkeley, the University of Wisconsin at Milwaukee, University of Warwick, Ruhr University, Cornell
University, Northwestern University and Drexel University. Operations are conducted by COO, IPAC, and UW.
Reference papers: Masci et al. 2019, Bellm et al. 2019.
