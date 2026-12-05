"""Visualization helpers with fixed land-cover colormaps and legible confusion matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from src.config import (
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_SHORT_NAMES,
    DEFAULT_MEAN,
    DEFAULT_STD,
    IGNORE_COLOR,
    IGNORE_INDEX,
)

ArrayLike = Union[np.ndarray, torch.Tensor]


def _hex_to_rgb_uint8(hex_color: str) -> Tuple[int, int, int]:
    rgb = mcolors.to_rgb(hex_color)
    return tuple(int(round(c * 255)) for c in rgb)


def denormalize_to_rgb(
    img_chw: ArrayLike,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
    lower_percentile: float = 5.0,
    upper_percentile: float = 95.0,
) -> np.ndarray:
    """Convert a normalized 4-band BGRN tensor/array ``(4, H, W)`` into an RGB ``uint8`` image."""
    arr = img_chw.detach().cpu().numpy() if isinstance(img_chw, torch.Tensor) else np.asarray(img_chw)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"Expected image shape (C>=3, H, W), got {arr.shape}.")

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    unnorm = arr * std_arr[: arr.shape[0]] + mean_arr[: arr.shape[0]]

    # Select RGB from BGRN order
    rgb = np.transpose(unnorm[[2, 1, 0], :, :], (1, 2, 0))
    low = np.percentile(rgb, lower_percentile)
    high = np.percentile(rgb, upper_percentile)
    rgb = np.clip(rgb, low, high)

    span = float(rgb.max() - rgb.min())
    if span > 1e-8:
        rgb = (rgb - rgb.min()) / span
    else:
        rgb = np.zeros_like(rgb)
    return (rgb * 255.0).clip(0, 255).astype(np.uint8)


def mask_to_rgb(
    mask: ArrayLike,
    class_colors: Sequence[str] = CLASS_COLORS,
    ignore_color: str = IGNORE_COLOR,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Map an integer segmentation mask ``(H, W)`` to a fixed discrete RGB ``uint8`` image."""
    arr = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got {arr.shape}.")

    rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    rgb[:, :] = _hex_to_rgb_uint8(ignore_color)
    for class_idx, hex_color in enumerate(class_colors):
        rgb[arr == class_idx] = _hex_to_rgb_uint8(hex_color)
    rgb[arr == ignore_index] = _hex_to_rgb_uint8(ignore_color)
    return rgb


def plot_prediction(
    image_chw: ArrayLike,
    ground_truth: ArrayLike,
    prediction: ArrayLike,
    *,
    mean: Sequence[float] = DEFAULT_MEAN,
    std: Sequence[float] = DEFAULT_STD,
    class_names: Sequence[str] = CLASS_NAMES,
    class_colors: Sequence[str] = CLASS_COLORS,
    ignore_color: str = IGNORE_COLOR,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot RGB image, Ground Truth, and Prediction using a shared discrete color palette."""
    rgb_img = denormalize_to_rgb(image_chw, mean=mean, std=std)
    gt_rgb = mask_to_rgb(ground_truth, class_colors=class_colors, ignore_color=ignore_color)
    pred_rgb = mask_to_rgb(prediction, class_colors=class_colors, ignore_color=ignore_color)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    axes[0].imshow(rgb_img)
    axes[0].set_title("Satellite Image (RGB)")
    axes[1].imshow(gt_rgb)
    axes[1].set_title("Ground Truth")
    axes[2].imshow(pred_rgb)
    axes[2].set_title("Prediction")

    for ax in axes:
        ax.axis("off")

    handles = [
        mpatches.Patch(color=color, label=name)
        for name, color in zip(class_names, class_colors)
    ]
    handles.append(mpatches.Patch(color=ignore_color, label="Ignored (Snow & Ice)"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    *,
    class_names: Sequence[str] = CLASS_SHORT_NAMES,
    normalize: Optional[str] = "true",
    title: str = "Confusion Matrix (Row-Normalized)",
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot a readable confusion matrix heatmap (row-normalized percentages by default)."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    if normalize == "true":
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        data = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)
        fmt = ".1%"
        vmin, vmax = 0.0, 1.0
    elif normalize is None:
        data = cm_arr
        fmt = ".0f"
        vmin, vmax = None, None
    else:
        raise ValueError(f"Unsupported normalize={normalize!r}; expected 'true' or None.")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        linewidths=0.5,
        vmin=vmin,
        vmax=vmax,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_training_curves(
    history: Dict[str, Sequence[float]],
    *,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot training/validation loss, validation mIoU, and validation pixel accuracy."""
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    val_miou = history.get("val_miou", [])
    val_acc = history.get("val_pixel_accuracy", [])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    if train_loss:
        axes[0].plot(range(1, len(train_loss) + 1), train_loss, label="Train Loss")
    if val_loss:
        axes[0].plot(range(1, len(val_loss) + 1), val_loss, label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if val_miou:
        axes[1].plot(range(1, len(val_miou) + 1), val_miou, color="#2CA02C", label="Val mIoU")
    axes[1].set_title("Validation mIoU (Dataset)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mIoU")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    if val_acc:
        axes[2].plot(
            range(1, len(val_acc) + 1), val_acc, color="#1F77B4", label="Val Pixel Accuracy"
        )
    axes[2].set_title("Validation Pixel Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
