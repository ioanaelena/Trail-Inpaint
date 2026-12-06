# Uncertainty-aware diffusion inpainting of satellite trails

Ethical AI course, Report 2 (UBB Cluj, MSc Applied Computational Intelligence).

A small conditional diffusion model fills the pixels hidden by a satellite trail in an astronomical
image and reports, for every filled pixel, how uncertain it is. The experiments test two of the
ethical principles from Report 1:

- **Reliability / scientific integrity**: does the model invent or delete stars (E2), bias the
  brightness of stars (E3), give honest uncertainty (E4, conformal calibration), and notice when the
  data look different from training (E5, fallback)?
- **Data bias**: is the error larger in crowded sky regions or for bright trails (E6)?
- **Transparency / traceability**: the output FITS keeps the original, mask, uncertainty, quality
  flags, model version and seed (E7).

Everything is written from scratch in PyTorch (no pre-trained model). Training uses one public
ZTF image taken before Starlink (no real trails), with synthetic trails added, so the true sky under
each trail is known.

## Setup

```bash
pip install -r requirements.txt
```

Put the ZTF image in `data/`:
`data/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits`
(public, NASA/IPAC Infrared Science Archive).

## Steps

| Step | Command | What it does | CPU time |
|---|---|---|---|
| 1 | `python scripts/prepare_data.py` | Cuts the image into 64x64 patches (train / calibration / test rows), adds synthetic trails | 1 min |
| 2 | `python scripts/build_extra_sets.py` | Builds the shifted test set (blurrier, noisier) and the photometry set (stars on the trail edge) | 1 min |
| 3 | `python scripts/train.py --model diffusion --steps 9000` | Trains the diffusion model | ~80 min |
| 4 | `python scripts/train.py --model unet --steps 4000` | Trains the deterministic U-Net baseline | ~30 min |
| 5 | `python scripts/run_predictions.py --set test` (also `cal`, `test_shift`, `phot`) | Runs all 4 methods; diffusion draws 8 samples per patch | ~10 min per set |
| 6 | `python scripts/analyze.py` | E1 accuracy, E2 invented/deleted stars, E4 calibration + conformal, E5 shift + fallback, E6 bias | 1 min |
| 7 | `python scripts/photometry.py` | E3 photometric bias | 1 min |
| 8 | `python scripts/full_frame.py` | Inpaints a trail across the full image and writes the transparent FITS (E7) | ~15 min |
| 9 | `python scripts/make_figures.py` | Figures in `results/figures/` | 1 min |

`run_all.sh` runs everything. Trained checkpoints are in `checkpoints/`, so steps 3-4 can be
skipped. Add `--n 12` to step 5 for a quick test.

Optional: `scripts/download_ztf.py` downloads ~30 more ZTF images from sparse, medium and crowded
sky regions for a larger, less biased training set.

## Code

```
src/trailinpaint/
  data.py       image loading, reversible asinh normalisation, patches, splits
  trails.py     synthetic satellite-trail simulator
  unet.py       small U-Net (~0.74 M parameters)
  diffusion.py  conditional diffusion: training loss, DDIM sampling, K samples
  baselines.py  mask only (sky fill), biharmonic interpolation
  predict.py    runs all methods
  metrics.py    RMSE, star detection/matching, calibration, split-conformal
  fits_out.py   FITS product with uncertainty, quality flags and provenance
```

See `MODEL_CARD.md` for intended use and limitations.
