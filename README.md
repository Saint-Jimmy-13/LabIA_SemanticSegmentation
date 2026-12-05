# Semantic Segmentation on DynamicEarthNet with U-Net

Pixel-level land-cover semantic segmentation on 4-band (**Blue, Green, Red, Near-Infrared**) satellite imagery from the **DynamicEarthNet** dataset using a clean PyTorch U-Net implementation.

![DynamicEarthNet RGB Samples](assets/dataset_samples.png)

## Overview

This repository provides a modular, reproducible PyTorch pipeline for training and evaluating a 4-level U-Net on multi-spectral Planet satellite tiles (`1024×1024`, BGRN). It compares three training regimes:

1. **Baseline U-Net** — standard unweighted cross-entropy loss.
2. **+ D4 Geometric Augmentations** — random horizontal/vertical flips and 90° rotations.
3. **+ Class-Imbalance Weighting** — class-weighted cross-entropy loss to improve recall on underrepresented classes such as *Impervious Surface*, *Agriculture*, and *Wetlands*.

## Dataset & Protocol

The [DynamicEarthNet](https://mediatum.ub.tum.de/1650201) benchmark provides daily multi-spectral Planet imagery paired with monthly land-use and land-cover (LULC) segmentation masks across **7 raw classes**:

| Raw ID | Class Name | Training Pixel Share | Evaluated? |
|---:|---|---:|:---:|
| 0 | Impervious Surface | 7.34% | Yes |
| 1 | Agriculture | 9.20% | Yes |
| 2 | Forest & Vegetation | 48.25% | Yes |
| 3 | Wetlands | 0.37% | Yes |
| 4 | Soil | 26.80% | Yes |
| 5 | Water | 6.39% | Yes |
| 6 | Snow & Ice | 1.65% | Ignored (`-1`) |

Following the standard DynamicEarthNet 6-class evaluation protocol, class `6` (*Snow & Ice*) and any unlabeled pixels are mapped to `ignore_index = -1` and excluded from both the loss and all evaluation metrics.

![4-Band Spectral Channels](assets/spectral_channels.png)

### Expected Directory Layout

Download the DynamicEarthNet imagery and labels and place your split files under `data/temp/` (or any path passed via `--data-root`):

```text
data/
├── temp/
│   ├── train.txt      # 1,080 pairs: "<image_rel_path> <label_rel_path>"
│   ├── val.txt        # 120 pairs
│   └── test.txt       # 120 pairs
├── planet_reduced/    # 4-band BGRN GeoTIFF images
└── labels/            # 7-band binary (0/255) GeoTIFF masks
```

Each line in `train.txt`, `val.txt`, and `test.txt` contains two whitespace-separated paths relative to `--data-root`, for example:

```text
planet_reduced/4881_3344_13/2019-01-01.tif labels/4881_3344_13/2019-01-01.tif
```

## Project Structure

```text
.
├── assets/                     # Sample visuals from the original experiments
├── notebooks/
│   └── demo_pipeline.ipynb     # Lightweight walkthrough importing from src/
├── src/
│   ├── config.py               # Constants, palette, normalization stats, TrainConfig
│   ├── dataset.py              # GeoTIFF Dataset, D4 augmentations, stats & class weights
│   ├── evaluate.py             # Evaluation engine & CLI
│   ├── metrics.py              # Streaming O(C^2) confusion matrix, mIoU, pixel accuracy
│   ├── model.py                # Clean PyTorch U-Net (transpose or bilinear upsampling)
│   ├── train.py                # Training/validation engine, checkpointing & CLI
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

> **GPU note:** Install the CUDA-enabled PyTorch wheel matching your system from [pytorch.org](https://pytorch.org/get-started/locally/) if training on a GPU.

## Usage

### Train a Model

```bash
# Baseline (no augmentation, unweighted loss)
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/baseline \
  --epochs 40 \
  --no-aug \
  --class-weight-mode none

# Augmented + dampened log-inverse class weights (recommended)
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/aug_weighted \
  --epochs 40 \
  --crop-size 512 \
  --class-weight-mode log_inverse \
  --monitor-metric val_miou
```

To resume from a checkpoint (restoring model, optimizer, LR scheduler, and metric history):

```bash
python -m src.train \
  --data-root ./data \
  --output-dir ./outputs/aug_weighted \
  --epochs 20 \
  --resume-from ./outputs/aug_weighted/last_model.pth
```

### Evaluate a Checkpoint

```bash
python -m src.evaluate \
  --data-root ./data \
  --checkpoint ./outputs/aug_weighted/best_model.pth \
  --split test \
  --save-dir ./outputs/aug_weighted/test_eval
```

### Interactive Walkthrough

Open [`notebooks/demo_pipeline.ipynb`](notebooks/demo_pipeline.ipynb) in Jupyter or VS Code for an interactive end-to-end walkthrough.

## Experimental Results

The table below summarizes the test-set results (120 full `1024×1024` tiles) recorded in the original study across the three configurations:

| Experiment | Imp. Surf. | Agric. | Veget. | Wetlands | Soil | Water | Dataset mIoU | Pixel Acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (40 epochs) | 0.0217 | 0.0001 | 0.5687 | 0.0000 | 0.4083 | **0.7538** | 0.2921 | 0.6327 |
| + D4 Augmentation (40 epochs) | 0.0388 | 0.0001 | **0.5781** | 0.0000 | **0.4408** | 0.7197 | 0.2963 | **0.6501** |
| + Aug + Inverse Weights (ep 19) | 0.2064 | **0.1557** | 0.4209 | **0.0208** | 0.3120 | 0.7032 | 0.3032 | 0.4924 |
| + Aug + Inverse Weights (ep 42) | **0.2158** | 0.1390 | 0.5016 | 0.0201 | 0.3146 | 0.7374 | **0.3214** | 0.5254 |

**Key takeaway:** Raw inverse-frequency weighting lifted dataset mIoU from `0.2921` to `0.3214` and enabled the network to detect minority classes (*Impervious Surface*: `0.0217 -> 0.2158`, *Agriculture*: `0.0001 -> 0.1557`), but its extreme weight ratio (~130× between *Wetlands* and *Vegetation*) reduced overall pixel accuracy (`0.6501 -> 0.5254`). The refactored codebase defaults to ENet-style dampened `log_inverse` weights (`1 / log(1.02 + freq)`) and random `512×512` crops (matching native `1024×1024` validation pixel scale) to address both issues.

![Qualitative Sample Prediction](assets/sample_prediction.png)

*(Sample qualitative prediction from the original test run; `src/visualize.py` now renders masks with a fixed discrete land-cover palette and legend.)*

## Running Tests

The test suite verifies the U-Net architecture, streaming metrics (`ignore_index` masking and `NaN`-safe absent-class IoU), GeoTIFF dataset loading, checkpoint/scheduler resumption, CLI evaluation, and notebook integrity using synthetic GeoTIFFs:

```bash
pytest -v
```

## License

This project is released under the [MIT License](LICENSE).
