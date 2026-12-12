"""Project configuration and DynamicEarthNet constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# DynamicEarthNet has 7 raw label bands; following the standard benchmark protocol,
# class 6 ("snow & ice") is mapped to IGNORE_INDEX (-1) during 6-class training/evaluation.
ALL_CLASS_NAMES: Tuple[str, ...] = (
    "Impervious Surface",
    "Agriculture",
    "Forest & Vegetation",
    "Wetlands",
    "Soil",
    "Water",
    "Snow & Ice",
)

CLASS_NAMES: Tuple[str, ...] = ALL_CLASS_NAMES[:6]
CLASS_SHORT_NAMES: Tuple[str, ...] = (
    "imp. surf.",
    "agric.",
    "veget.",
    "wetlands",
    "soil",
    "water",
)

NUM_RAW_CLASSES: int = 7
NUM_CLASSES: int = 6
NUM_BANDS: int = 4  # Blue, Green, Red, Near-Infrared (BGRN)
IGNORE_INDEX: int = -1
IGNORED_RAW_CLASS_IDX: int = 6

# Fixed RGB hex colors for the 6 evaluated land-cover classes + ignored pixels.
CLASS_COLORS: Tuple[str, ...] = (
    "#606060",  # 0: Impervious Surface (slate gray)
    "#E6AB02",  # 1: Agriculture (gold/ochre)
    "#2CA02C",  # 2: Forest & Vegetation (green)
    "#17BECF",  # 3: Wetlands (teal)
    "#A65628",  # 4: Soil (brown)
    "#1F77B4",  # 5: Water (blue)
)
IGNORE_COLOR: str = "#1A1A1A"

# Precomputed BGRN channel statistics from the DynamicEarthNet training split.
DEFAULT_MEAN: Tuple[float, float, float, float] = (
    666.90438767,
    903.53696712,
    1021.31235693,
    2610.93005398,
)
DEFAULT_STD: Tuple[float, float, float, float] = (
    663.93310948,
    778.57368977,
    991.68901418,
    1052.51984503,
)


@dataclass
class TrainConfig:
    """Configuration for training and evaluating U-Net on DynamicEarthNet."""

    data_root: Path = Path("data")
    split_dir: str = "temp"
    output_dir: Path = Path("outputs")

    # Data preprocessing
    crop_size: int | None = 512
    resize_size: int | None = None
    augmentation: bool = True
    mean: Tuple[float, float, float, float] = field(default_factory=lambda: DEFAULT_MEAN)
    std: Tuple[float, float, float, float] = field(default_factory=lambda: DEFAULT_STD)

    # Model
    in_channels: int = NUM_BANDS
    num_classes: int = NUM_CLASSES
    base_channels: int = 64
    upsample_mode: str = "transpose"  # "transpose" or "bilinear"

    # Optimization
    epochs: int = 40
    batch_size: int = 4
    val_batch_size: int = 1
    num_workers: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler_type: str = "cosine"  # "cosine" or "step"
    lr_step_size: int = 10
    lr_gamma: float = 0.5
    class_weight_mode: str = "none"  # "none", "log_inverse", "sqrt_inverse", "median_frequency", "inverse"
    use_amp: bool = True

    # Checkpointing & reproducibility
    seed: int = 42
    save_every: int = 5
    monitor_metric: str = "val_miou"  # "val_miou" or "val_loss"
    resume_from: Path | None = None
