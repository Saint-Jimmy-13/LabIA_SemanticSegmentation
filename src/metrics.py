"""Vectorized semantic segmentation metrics with proper ignore-index handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Union

import numpy as np
import torch

from src.config import IGNORE_INDEX, NUM_CLASSES

ArrayLike = Union[np.ndarray, torch.Tensor]


def _to_numpy_int64(arr: ArrayLike) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.int64, copy=False)
    return np.asarray(arr, dtype=np.int64)


def compute_confusion_matrix(
    preds: ArrayLike,
    targets: ArrayLike,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Compute an ``(num_classes, num_classes)`` confusion matrix in O(N) time.

    Rows correspond to true labels, columns to predicted labels. Pixels where
    ``targets == ignore_index`` or outside ``[0, num_classes)`` are excluded.
    """
    pred_np = _to_numpy_int64(preds).ravel()
    target_np = _to_numpy_int64(targets).ravel()
    if pred_np.shape != target_np.shape:
        raise ValueError(f"Shape mismatch: preds {pred_np.shape} vs targets {target_np.shape}.")

    valid = (target_np != ignore_index) & (target_np >= 0) & (target_np < num_classes)
    valid &= (pred_np >= 0) & (pred_np < num_classes)

    if not np.any(valid):
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    flat_indices = target_np[valid] * num_classes + pred_np[valid]
    cm = np.bincount(flat_indices, minlength=num_classes * num_classes)
    return cm.reshape(num_classes, num_classes)


def iou_from_confusion_matrix(cm: np.ndarray) -> np.ndarray:
    """Compute per-class IoU from a confusion matrix, returning ``NaN`` where union is 0."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    union = tp + fp + fn

    iou = np.full(cm.shape[0], np.nan, dtype=np.float64)
    valid = union > 0
    iou[valid] = tp[valid] / union[valid]
    return iou


def pixel_accuracy_from_confusion_matrix(cm: np.ndarray) -> float:
    """Compute overall pixel accuracy from a confusion matrix."""
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    if total == 0:
        return float("nan")
    return float(np.diag(cm).sum() / total)


@dataclass
class SegmentationMetrics:
    """Streaming accumulator for semantic segmentation metrics.

    Accumulates an ``(num_classes, num_classes)`` confusion matrix on the fly in
    O(C^2) memory rather than caching raw logits or pixel arrays across an epoch.
    """

    num_classes: int = NUM_CLASSES
    ignore_index: int = IGNORE_INDEX
    confusion_matrix: np.ndarray = field(init=False)
    _per_image_ious: List[np.ndarray] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all accumulated statistics."""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._per_image_ious = []

    def update(self, preds: ArrayLike, targets: ArrayLike) -> None:
        """Update metrics with a batch ``(B, H, W)`` or single mask ``(H, W)``."""
        pred_np = _to_numpy_int64(preds)
        target_np = _to_numpy_int64(targets)

        if pred_np.ndim == 2 and target_np.ndim == 2:
            pred_np = pred_np[None, ...]
            target_np = target_np[None, ...]
        elif pred_np.ndim != 3 or target_np.ndim != 3:
            raise ValueError(
                f"Expected 2D (H, W) or 3D (B, H, W) arrays, got {pred_np.shape} and {target_np.shape}."
            )

        for pred_img, target_img in zip(pred_np, target_np):
            img_cm = compute_confusion_matrix(
                pred_img,
                target_img,
                num_classes=self.num_classes,
                ignore_index=self.ignore_index,
            )
            self.confusion_matrix += img_cm
            self._per_image_ious.append(iou_from_confusion_matrix(img_cm))

    def compute(self) -> Dict[str, Union[float, np.ndarray]]:
        """Return dataset-level mIoU, per-class IoU, per-image mIoU, and pixel accuracy."""
        class_iou = iou_from_confusion_matrix(self.confusion_matrix)
        miou = float(np.nanmean(class_iou)) if not np.all(np.isnan(class_iou)) else float("nan")
        pixel_acc = pixel_accuracy_from_confusion_matrix(self.confusion_matrix)

        if self._per_image_ious:
            stacked = np.vstack(self._per_image_ious)
            valid_counts = np.sum(~np.isnan(stacked), axis=0)
            per_image_class_iou = np.full(self.num_classes, np.nan, dtype=np.float64)
            present = valid_counts > 0
            if np.any(present):
                sums = np.nansum(stacked[:, present], axis=0)
                per_image_class_iou[present] = sums / valid_counts[present]
            per_image_miou = (
                float(np.nanmean(per_image_class_iou))
                if np.any(present)
                else float("nan")
            )
        else:
            per_image_class_iou = np.full(self.num_classes, np.nan, dtype=np.float64)
            per_image_miou = float("nan")

        return {
            "confusion_matrix": self.confusion_matrix.copy(),
            "class_iou": class_iou,
            "miou": miou,
            "per_image_class_iou": per_image_class_iou,
            "per_image_miou": per_image_miou,
            "pixel_accuracy": pixel_acc,
        }
