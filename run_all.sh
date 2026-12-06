#!/usr/bin/env bash
# Reproduces every result in this repository (CPU: ~3 h, GPU: much faster).
set -e
FRAME=${FRAME:-data/ztf_20180411467847_000535_zr_c11_o_q3_sciimg.fits}
python scripts/prepare_data.py --frame "$FRAME"
python scripts/build_extra_sets.py
python scripts/train.py --model diffusion --frame "$FRAME" --steps 9000
python scripts/train.py --model unet --frame "$FRAME" --steps 4000
for s in cal test test_shift phot; do python scripts/run_predictions.py --set $s; done
python scripts/analyze.py
python scripts/photometry.py
python scripts/full_frame.py --frame "$FRAME"
python scripts/full_frame.py --frame "$FRAME" --out results/inpainted_frame_repeat.fits   # same seed -> identical
python scripts/full_frame.py --frame "$FRAME" --seed 1 --out results/inpainted_frame_seed1.fits
python scripts/make_figures.py
python scripts/reproducibility.py
