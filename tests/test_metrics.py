"""Tests for semantic segmentation metrics and ignore-index handling."""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    SegmentationMetrics,
    compute_confusion_matrix,
    iou_from_confusion_matrix,
    pixel_accuracy_from_confusion_matrix,
)


def test_ignore_index_is_excluded_from_confusion_matrix() -> None:
    targets = np.array([[0, 1, -1], [2, -1, 5]], dtype=np.int64)
    preds = np.array([[0, 1, 3], [2, 4, 5]], dtype=np.int64)

    cm = compute_confusion_matrix(preds, targets, num_classes=6, ignore_index=-1)
    assert cm.shape == (6, 6)
    assert cm.sum() == 4  # Only 4 valid pixels; the two -1 pixels are ignored
    assert pixel_accuracy_from_confusion_matrix(cm) == pytest.approx(1.0)

    ious = iou_from_confusion_matrix(cm)
    assert ious[0] == pytest.approx(1.0)
    assert ious[1] == pytest.approx(1.0)
    assert ious[2] == pytest.approx(1.0)
    assert np.isnan(ious[3])  # Class 3 absent in valid pixels -> NaN, not 0
    assert np.isnan(ious[4])
    assert ious[5] == pytest.approx(1.0)


def test_absent_classes_do_not_bias_per_image_miou() -> None:
    # Image 1 contains only class 0 (perfect); Image 2 contains only class 1 (perfect).
    metrics = SegmentationMetrics(num_classes=6, ignore_index=-1)
    img1 = np.zeros((4, 4), dtype=np.int64)
    img2 = np.ones((4, 4), dtype=np.int64)

    metrics.update(img1, img1)
    metrics.update(img2, img2)
    results = metrics.compute()

    assert results["miou"] == pytest.approx(1.0)
    assert results["per_image_miou"] == pytest.approx(1.0)
    assert results["pixel_accuracy"] == pytest.approx(1.0)
    assert np.all(np.isnan(results["class_iou"][2:]))


def test_all_ignored_mask_does_not_crash() -> None:
    metrics = SegmentationMetrics(num_classes=6, ignore_index=-1)
    preds = np.zeros((4, 4), dtype=np.int64)
    targets = np.full((4, 4), -1, dtype=np.int64)

    metrics.update(preds, targets)
    results = metrics.compute()
    assert results["confusion_matrix"].sum() == 0
    assert np.isnan(results["miou"])
    assert np.isnan(results["pixel_accuracy"])
