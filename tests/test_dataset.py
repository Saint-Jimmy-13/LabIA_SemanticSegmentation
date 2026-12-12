"""Tests for DynamicEarthNetDataset, preprocessing, statistics, and class weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import IGNORE_INDEX
from src.dataset import (
    DynamicEarthNetDataset,
    compute_channel_stats,
    compute_class_counts,
    compute_class_weights,
    decode_onehot_label,
    load_split_file,
)


def test_decode_onehot_label_maps_class_6_and_unlabeled_to_ignore() -> None:
    onehot = np.zeros((7, 2, 4), dtype=np.uint8)
    for c in range(7):
        onehot[c, c // 4, c % 4] = 255
    # Pixel (1, 3) remains unlabeled (all zeros)
    mask = decode_onehot_label(onehot)
    assert mask[0, 0] == 0
    assert mask[0, 3] == 3
    assert mask[1, 1] == 5
    assert mask[1, 2] == IGNORE_INDEX  # class 6 (snow & ice)
    assert mask[1, 3] == IGNORE_INDEX  # unlabeled


def test_dataset_crop_and_val_full_resolution(synthetic_dataset_root: Path) -> None:
    train_ds = DynamicEarthNetDataset(
        data_root=synthetic_dataset_root,
        mode="train",
        crop_size=32,
        augmentation=True,
    )
    val_ds = DynamicEarthNetDataset(
        data_root=synthetic_dataset_root,
        mode="val",
        crop_size=32,  # ignored in val mode
        augmentation=True,  # ignored in val mode
    )

    assert len(train_ds) == 4
    assert len(val_ds) == 2

    train_img, train_mask = train_ds[0]
    assert train_img.shape == (4, 32, 32)
    assert train_mask.shape == (32, 32)
    assert train_img.dtype == torch.float32
    assert train_mask.dtype == torch.int64

    val_img, val_mask = val_ds[0]
    assert val_img.shape == (4, 64, 64)
    assert val_mask.shape == (64, 64)
    assert (val_mask == IGNORE_INDEX).any()


def test_dataset_resize_preserves_discrete_labels(synthetic_dataset_root: Path) -> None:
    ds = DynamicEarthNetDataset(
        data_root=synthetic_dataset_root,
        mode="train",
        crop_size=None,
        resize_size=48,
        augmentation=False,
    )
    img, mask = ds[0]
    assert img.shape == (4, 48, 48)
    assert mask.shape == (48, 48)
    unique_vals = set(mask.unique().tolist())
    assert unique_vals.issubset({-1, 0, 1, 2, 3, 4, 5})


def test_channel_stats_and_class_weights(synthetic_dataset_root: Path) -> None:
    mean, std = compute_channel_stats(
        synthetic_dataset_root,
        synthetic_dataset_root / "temp" / "train.txt",
    )
    assert mean.shape == (4,)
    assert std.shape == (4,)
    assert np.all(mean > 200) and np.all(mean < 3000)
    assert np.all(std > 0)

    ds = DynamicEarthNetDataset(
        data_root=synthetic_dataset_root,
        mode="train",
        crop_size=None,
        augmentation=False,
    )
    counts, ignored = compute_class_counts(ds)
    assert counts.shape == (6,)
    assert counts.sum() + ignored == 4 * 64 * 64
    assert ignored > 0

    for mode in ("log_inverse", "sqrt_inverse", "median_frequency", "inverse"):
        weights = compute_class_weights(counts, mode=mode)  # type: ignore[arg-type]
        assert weights.shape == (6,)
        assert torch.isfinite(weights).all()
        assert weights.mean().item() == pytest.approx(1.0, rel=1e-5)


def test_split_file_rejects_path_traversal(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()

    escape_split = tmp_path / "escape.txt"
    escape_split.write_text("../outside.tif labels/ok.tif\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes data_root"):
        load_split_file(escape_split, data_root=root)

    abs_split = tmp_path / "abs.txt"
    abs_split.write_text("/etc/passwd labels/ok.tif\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative path"):
        load_split_file(abs_split, data_root=root)
