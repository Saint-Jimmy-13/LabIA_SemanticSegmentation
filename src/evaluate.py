"""Evaluation engine and CLI for DynamicEarthNet semantic segmentation models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CLASS_NAMES, DEFAULT_MEAN, DEFAULT_STD, IGNORE_INDEX, NUM_BANDS, NUM_CLASSES
from src.dataset import DynamicEarthNetDataset
from src.metrics import SegmentationMetrics
from src.model import UNet
from src.utils import get_device, load_checkpoint
from src.visualize import plot_confusion_matrix, plot_prediction


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    *,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    use_amp: bool = True,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """Evaluate a trained segmentation model on a DataLoader."""
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    metrics = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)

    iterator = tqdm(dataloader, desc="Eval", leave=False) if show_progress else dataloader
    for images, masks in iterator:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
        preds = torch.argmax(logits, dim=1)
        metrics.update(preds, masks)

    return metrics.compute()


def format_metrics_report(
    results: Dict[str, Any],
    class_names: Sequence[str] = CLASS_NAMES,
) -> str:
    """Format per-class and aggregate segmentation metrics as a readable table."""
    lines = ["Evaluation Summary", "-" * 48]
    class_iou = results["class_iou"]
    for name, iou in zip(class_names, class_iou):
        iou_str = f"{iou:.4f}" if not np.isnan(iou) else "  N/A "
        lines.append(f"  {name:<22s} IoU : {iou_str}")
    lines.append("-" * 48)
    lines.append(f"  Dataset mIoU               : {results['miou']:.4f}")
    lines.append(f"  Per-Image mIoU (NaN-safe)  : {results['per_image_miou']:.4f}")
    lines.append(f"  Overall Pixel Accuracy     : {results['pixel_accuracy']:.4f}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained U-Net checkpoint on DynamicEarthNet.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--split-dir", type=str, default="temp")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resize-size", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--upsample-mode", choices=["transpose", "bilinear"], default="transpose")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--sample-index", type=int, default=0, help="Dataset index to visualize when saving plots.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional directory to save JSON metrics and plots.")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    device = get_device()

    dataset = DynamicEarthNetDataset(
        data_root=args.data_root,
        mode=args.split,
        split_dir=args.split_dir,
        augmentation=False,
        crop_size=None,
        resize_size=args.resize_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNet(
        in_channels=NUM_BANDS,
        num_classes=NUM_CLASSES,
        base_channels=args.base_channels,
        upsample_mode=args.upsample_mode,
    ).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)

    results = evaluate_model(
        model, dataloader, device, use_amp=not args.no_amp, show_progress=True
    )
    print(format_metrics_report(results))

    if args.save_dir is not None:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        serializable = {
            "split": args.split,
            "miou": float(results["miou"]),
            "per_image_miou": float(results["per_image_miou"]),
            "pixel_accuracy": float(results["pixel_accuracy"]),
            "class_iou": {
                name: (None if np.isnan(val) else float(val))
                for name, val in zip(CLASS_NAMES, results["class_iou"])
            },
            "confusion_matrix": results["confusion_matrix"].tolist(),
        }
        with (save_dir / f"{args.split}_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(serializable, handle, indent=2)

        plot_confusion_matrix(
            results["confusion_matrix"],
            title=f"{args.split.capitalize()} Confusion Matrix (Row-Normalized)",
            save_path=save_dir / f"{args.split}_confusion_matrix.png",
            show=False,
        )

        sample_idx = min(max(args.sample_index, 0), len(dataset) - 1)
        sample_img, sample_mask = dataset[sample_idx]
        model.eval()
        amp_enabled = (not args.no_amp) and device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            pred_mask = model(sample_img.unsqueeze(0).to(device)).argmax(dim=1).squeeze(0).cpu()
        plot_prediction(
            sample_img,
            sample_mask,
            pred_mask,
            mean=DEFAULT_MEAN,
            std=DEFAULT_STD,
            save_path=save_dir / f"{args.split}_sample_prediction.png",
            show=False,
        )


if __name__ == "__main__":
    main()
