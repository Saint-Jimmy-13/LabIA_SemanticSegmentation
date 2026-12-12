# Semantic Segmentation on DynamicEarthNet with U-Net

Pixel-level land-cover semantic segmentation on 4-band (**Blue, Green, Red, Near-Infrared**) satellite imagery from the **DynamicEarthNet** dataset using a clean, modular PyTorch U-Net implementation.

![DynamicEarthNet RGB Samples](assets/dataset_samples.png)

## Overview

This repository provides a reproducible PyTorch pipeline for training and evaluating a 4-level U-Net on multi-spectral Planet satellite tiles (`1024×1024`, BGRN). It compares three training regimes:

1. **Baseline U-Net** — unweighted cross-entropy loss with scale-preserving `512×512` random crops.
2. **+ D4 Geometric Augmentations** — random horizontal/vertical flips and 90° rotations.
3. **+ Class-Imbalance Weighting** — ENet-style dampened `log_inverse` class weights (`1 / log(1.02 + freq)`) to boost minority land-cover recall (*Impervious Surface*, *Agriculture*, *Wetlands*).

## Dataset & Protocol

The [DynamicEarthNet](https://mediatum.ub.tum.de/1650201) benchmark provides daily multi-spectral Planet imagery paired with monthly land-use and land-cover (LULC) segmentation masks across **7 raw classes** (1,080 train / 120 val / 120 test full `1024×1024` tiles):

| Raw ID | Class Name | Train Share | Val Share | Test Share | Evaluated? |
|---:|---|---:|---:|---:|:---:|
| 0 | Impervious Surface | 7.34% | 3.06% | 4.53% | Yes |
| 1 | Agriculture | 9.20% | 28.10% | 12.02% | Yes |
| 2 | Forest & Vegetation | 48.25% | 15.06% | 40.83% | Yes |
| 3 | Wetlands | 0.37% | 0.23% | 0.24% | Yes |
| 4 | Soil | 26.80% | 37.83% | 31.16% | Yes |
| 5 | Water | 6.38% | 15.71% | 11.23% | Yes |
| 6 | Snow & Ice / Unlabeled | 1.65% | <0.01% | <0.01% | Ignored (`-1`) |

Following the standard DynamicEarthNet 6-class evaluation protocol, class `6` (*Snow & Ice*) and any unlabeled pixels are mapped to `ignore_index = -1` and excluded from both the loss and all evaluation metrics.

![4-Band Spectral Channels](assets/spectral_channels.png)

### Expected Directory Layout

Download the DynamicEarthNet imagery and labels and place your split files under `data/temp/` (gitignored) or any path passed via `--data-root`:

```text
data/
├── temp/
│   ├── train.txt      # 1,080 pairs: "<image_rel_path> <label_rel_path>"
│   ├── val.txt        # 120 pairs
│   └── test.txt       # 120 pairs
├── planet_reduced/    # 4-band BGRN GeoTIFF images (1024x1024, int16)
└── labels/            # 7-band binary (0/255) GeoTIFF masks (1024x1024, uint8)
```

Each line in `train.txt`, `val.txt`, and `test.txt` contains two whitespace-separated paths relative to `--data-root`:

```text
planet_reduced/4881_3344_13/2019-01-01.tif labels/4881_3344_13/2019-01-01.tif
```

## Project Structure

```text
.
├── assets/                     # Visual examples, training curves & confusion matrix
├── notebooks/
│   └── demo_pipeline.ipynb     # Lightweight walkthrough importing from src/
├── src/
│   ├── config.py               # Constants, palette, normalization stats, TrainConfig
│   ├── dataset.py              # Context-managed GeoTIFF Dataset, D4 aug, stats & weights
│   ├── evaluate.py             # Evaluation engine & CLI (AMP-ready)
│   ├── metrics.py              # Streaming O(C^2) confusion matrix, mIoU, pixel accuracy
│   ├── model.py                # Clean PyTorch U-Net (transpose or bilinear upsampling)
│   ├── train.py                # Training/validation engine, AMP, cosine/step LR & resume
│   ├── utils.py                # Reproducible seeding, device selection, checkpoint I/O
│   └── visualize.py            # Fixed-palette mask plots, row-normalized confusion matrix
├── tests/                      # Unit & end-to-end tests using synthetic GeoTIFFs
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **GPU note:** Install the CUDA-enabled PyTorch wheel matching your NVIDIA driver from [pytorch.org](https://pytorch.org/get-started/locally/) for GPU training with automatic mixed precision (AMP).

## Usage

### Train a Model

```bash
# 1. Baseline (no augmentation, unweighted loss)
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/exp1_baseline \
  --epochs 20 --batch-size 8 --val-batch-size 2 --num-workers 4 \
  --base-channels 32 --crop-size 512 --lr 1e-3 --scheduler cosine \
  --no-aug --class-weight-mode none --monitor-metric val_miou

# 2. + D4 Geometric Augmentations (best overall test mIoU & pixel accuracy)
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/exp2_aug \
  --epochs 20 --batch-size 8 --val-batch-size 2 --num-workers 4 \
  --base-channels 32 --crop-size 512 --lr 1e-3 --scheduler cosine \
  --class-weight-mode none --monitor-metric val_miou

# 3. + D4 Augmentations + Log-Inverse Class Weights
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/exp3_aug_weighted \
  --epochs 20 --batch-size 8 --val-batch-size 2 --num-workers 4 \
  --base-channels 32 --crop-size 512 --lr 1e-3 --scheduler cosine \
  --class-weight-mode log_inverse --monitor-metric val_miou
```

To resume from a checkpoint (restoring model, optimizer, LR scheduler, AMP scaler, and metric history):

```bash
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/exp2_aug \
  --epochs 20 \
  --resume-from ./outputs/exp2_aug/last_model.pth
```

### Evaluate a Checkpoint

```bash
python -m src.evaluate \
  --data-root ./data \
  --checkpoint ./outputs/exp2_aug/best_model.pth \
  --split test --batch-size 2 --num-workers 4 --base-channels 32 \
  --save-dir ./outputs/exp2_aug/test_eval
```

### Interactive Walkthrough

Open [`notebooks/demo_pipeline.ipynb`](notebooks/demo_pipeline.ipynb) in Jupyter or VS Code for a lightweight end-to-end walkthrough.

## Experimental Results

All three models were trained and evaluated cleanly on an **NVIDIA GeForce RTX 2060 (6 GB)** using identical hyperparameters (`UNet(base_channels=32)` / 7.8M params, 20 epochs, `512×512` random crops, `CosineAnnealingLR`, CUDA AMP, `seed=42`, best checkpoint selected by validation mIoU) and tested on all **120 full `1024×1024` test tiles**:

| Experiment | Best Val mIoU | Imp. Surf. | Agric. | Veget. | Wetlands | Soil | Water | Test mIoU | Per-Img mIoU | Test Pixel Acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.3467 | 0.1561 | 0.0012 | 0.5851 | 0.0000 | 0.4709 | 0.6998 | 0.3188 | 0.2441 | 0.6621 |
| **+ D4 Augmentation** | 0.3811 | 0.1830 | 0.0038 | **0.5892** | 0.0000 | **0.5069** | **0.7317** | **0.3358** | **0.2517** | **0.6727** |
| + D4 Aug + `log_inverse` Weights | **0.4410** | **0.1993** | **0.0329** | 0.3938 | **0.0006** | 0.3726 | 0.7313 | 0.2884 | 0.2220 | 0.4824 |

### Key Findings

- **Scale-consistent cropping + D4 augmentation drives the strongest generalization:** Switching from nearest-neighbor `512×512` downsampling to native-scale `512×512` random crops with D4 symmetries lifted test mIoU to **`0.3358`** and pixel accuracy to **`0.6727`** in just 20 epochs with a 7.8M-parameter U-Net (outperforming the original 40-epoch 31M-parameter prototype's `0.2963` mIoU / `0.6501` accuracy).
- **Spectral overlap between green cover classes:** As shown in the row-normalized test confusion matrix below, *Forest & Vegetation* (`90.9%` recall), *Water* (`89.4%` recall), and *Soil* (`61.4%` recall) separate cleanly, whereas *Agriculture* and *Wetlands* are frequently confused with *Forest & Vegetation* in single-timestamp 4-band imagery.
- **Class weighting & split distribution shift:** Adding `log_inverse` weights raised validation mIoU to `0.4410` (where *Agriculture* represents `28.1%` of pixels) and improved test IoU on all three minority classes (*Impervious Surface*, *Agriculture*, *Wetlands*), at the expense of lower test precision on *Forest & Vegetation* (`40.8%` of test pixels).

### Training Curves (`+ D4 Augmentation`)

![Training Curves](assets/training_curves.png)

### Test Confusion Matrix (`+ D4 Augmentation`, Row-Normalized)

![Test Confusion Matrix](assets/test_confusion_matrix.png)

### Qualitative Test Prediction (`+ D4 Augmentation`, Fixed Land-Cover Palette)

![Qualitative Sample Prediction](assets/sample_prediction.png)

## Running Tests

The unit and integration test suite verifies the U-Net architecture, streaming metrics (`ignore_index` masking and `NaN`-safe absent-class IoU), GeoTIFF dataset loading, checkpoint/scheduler resumption, CLI evaluation, and notebook integrity using synthetic GeoTIFFs:

```bash
pytest -v
```

## License

This project is released under the [MIT License](LICENSE).
