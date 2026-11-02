# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Course:** Deep Learning & Generative AI Project (IITM BS, T3 2026)
**Name / ID:** Kashmira Matale / 24f3002508
**Competition:** Kaggle, SurfaceGuard AI (pixel-level segmentation of 4 defect types)
**W&B project:** 24f3002508-t32026 *(replace with your project URL)*

## Problem
Given 800x128 industrial surface images, predict a binary mask for each of
4 defect categories (`defect_a` to `defect_d`). One image can contain several
defect types, and a defect can have several disconnected regions.
Score = 70% foreground Dice + 20% false-positive score + 10% empty-prediction accuracy.

## Approach
| # | Model | Notes |
|---|-------|-------|
| 1 | U-Net from scratch | 3-stage encoder-decoder, BCE loss, baseline |
| 2 | Pretrained-encoder segmentation model | *(fill in: backbone, library)* |
| 3 | Third model | *(fill in)* |

Pipeline: RLE decode (column-major, 1-indexed) -> image-level stratified
80/20 split -> augmentation (flips etc.) -> training with AMP -> sigmoid +
threshold + post-processing -> RLE encode -> `submission.csv`.

## Results
| Model | Val Dice | Val F1 | Kaggle LB | W&B run |
|-------|----------|--------|-----------|---------|
| Scratch U-Net | | | | |
| Pretrained | | | | |
| Model 3 | | | | |

## Repository structure
```
notebooks/   Kaggle/Colab notebooks (experiments and inference)
scripts/     preprocessing.py, models.py, train.py, inference.py
results/     model comparison tables, plots
report/      final project report
```

## Setup
```
pip install -r requirements.txt
```
Data is not stored in this repo. Download it from the Kaggle competition page
and set the data path at the top of the notebook/scripts.
API keys (W&B etc.) are read from Kaggle Secrets or environment variables.
Nothing secret is committed.

## How to run
*(fill in once scripts are added)*
```
python scripts/train.py --model unet_scratch
python scripts/inference.py --checkpoint best.pt
```

## Next steps
- Threshold and min-area post-processing tuning
- Ensembling of checkpoints
- Error analysis on rare classes (`defect_b`)
