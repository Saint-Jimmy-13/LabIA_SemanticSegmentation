"""Reusable training engine and CLI for DynamicEarthNet semantic segmentation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CLASS_NAMES, IGNORE_INDEX, TrainConfig
from src.dataset import DynamicEarthNetDataset, compute_class_counts, compute_class_weights
from src.metrics import SegmentationMetrics
from src.model import UNet
from src.utils import get_device, load_checkpoint, save_checkpoint, set_seed
from src.visualize import plot_confusion_matrix, plot_prediction, plot_training_curves


def _seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a distinct, deterministic NumPy/Python seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
    show_progress: bool = False,
) -> float:
    """Run one training epoch (with optional CUDA AMP) and return the mean batch loss."""
    model.train()
    running_loss = 0.0
    num_batches = 0
    amp_enabled = use_amp and device.type == "cuda"

    iterator = tqdm(dataloader, desc="Train", leave=False) if show_progress else dataloader
    for images, masks in iterator:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item())
        num_batches += 1

    return running_loss / max(num_batches, 1)


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    num_classes: int = 6,
    ignore_index: int = IGNORE_INDEX,
    use_amp: bool = False,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """Evaluate the model for one epoch without caching raw logits in RAM."""
    model.eval()
    running_loss = 0.0
    num_batches = 0
    amp_enabled = use_amp and device.type == "cuda"
    metrics = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)

    iterator = tqdm(dataloader, desc="Val", leave=False) if show_progress else dataloader
    for images, masks in iterator:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True).long()

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)

        running_loss += float(loss.item())
        num_batches += 1

        preds = torch.argmax(logits, dim=1)
        metrics.update(preds, masks)

    results = metrics.compute()
    results["loss"] = running_loss / max(num_batches, 1)
    return results


def _is_better(current: float, best: float, monitor_metric: str) -> bool:
    if np.isnan(current):
        return False
    if monitor_metric == "val_loss":
        return current < best
    return current > best


def _build_scheduler(
    optimizer: optim.Optimizer, config: TrainConfig, total_epochs: int
) -> optim.lr_scheduler.LRScheduler:
    if config.scheduler_type == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_epochs, 1), eta_min=config.lr * 1e-2
        )
    if config.scheduler_type == "step":
        return optim.lr_scheduler.StepLR(
            optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
        )
    raise ValueError(
        f"Unsupported scheduler_type={config.scheduler_type!r}; expected 'cosine' or 'step'."
    )


def fit(
    config: TrainConfig,
    *,
    device: Optional[torch.device] = None,
    show_progress: bool = False,
) -> Dict[str, Any]:
    """Train a U-Net model according to ``config`` with full checkpointing and resume."""
    set_seed(config.seed)
    device = device or get_device()
    amp_enabled = config.use_amp and device.type == "cuda"
    output_dir = Path(config.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = DynamicEarthNetDataset(
        data_root=config.data_root,
        mode="train",
        split_dir=config.split_dir,
        mean=config.mean,
        std=config.std,
        augmentation=config.augmentation,
        crop_size=config.crop_size,
        resize_size=config.resize_size,
    )
    val_dataset = DynamicEarthNetDataset(
        data_root=config.data_root,
        mode="val",
        split_dir=config.split_dir,
        mean=config.mean,
        std=config.std,
        augmentation=False,
        crop_size=None,
        resize_size=config.resize_size,
    )

    pin_memory = device.type == "cuda"
    drop_last = len(train_dataset) >= config.batch_size
    generator = torch.Generator()
    generator.manual_seed(config.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        worker_init_fn=_seed_worker if config.num_workers > 0 else None,
        generator=generator,
        persistent_workers=config.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.val_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=config.num_workers > 0,
    )

    class_weights: Optional[torch.Tensor] = None
    if config.class_weight_mode != "none":
        stats_dataset = DynamicEarthNetDataset(
            data_root=config.data_root,
            mode="train",
            split_dir=config.split_dir,
            mean=config.mean,
            std=config.std,
            augmentation=False,
            crop_size=None,
            resize_size=config.resize_size,
        )
        counts, _ = compute_class_counts(stats_dataset, num_classes=config.num_classes)
        class_weights = compute_class_weights(counts, mode=config.class_weight_mode).to(device)

    model = UNet(
        in_channels=config.in_channels,
        num_classes=config.num_classes,
        base_channels=config.base_channels,
        upsample_mode=config.upsample_mode,  # type: ignore[arg-type]
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = _build_scheduler(optimizer, config, total_epochs=config.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    best_metric = float("inf") if config.monitor_metric == "val_loss" else float("-inf")
    history: Dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "val_miou": [],
        "val_per_image_miou": [],
        "val_pixel_accuracy": [],
        "lr": [],
    }

    if config.resume_from is not None:
        ckpt = load_checkpoint(
            config.resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=None,
            map_location=device,
        )
        start_epoch = int(ckpt.get("epoch", 0))
        if ckpt.get("best_metric") is not None:
            best_metric = float(ckpt["best_metric"])
        if isinstance(ckpt.get("history"), dict):
            for key in history:
                if key in ckpt["history"]:
                    history[key] = list(ckpt["history"][key])

        sched_state = ckpt.get("scheduler_state_dict")
        if isinstance(sched_state, dict):
            if config.scheduler_type == "cosine":
                prev_t_max = int(sched_state.get("T_max", 0))
                prev_last_epoch = int(sched_state.get("last_epoch", start_epoch))
                if prev_t_max > 0 and prev_last_epoch < prev_t_max:
                    # Resuming mid-cycle: restore the exact remaining cosine schedule.
                    scheduler = optim.lr_scheduler.CosineAnnealingLR(
                        optimizer,
                        T_max=prev_t_max,
                        eta_min=float(sched_state.get("eta_min", config.lr * 1e-2)),
                    )
                    scheduler.load_state_dict(sched_state)
                else:
                    # Previous cosine cycle already finished: continue decaying monotonically
                    # from the restored optimizer LR rather than wrapping back upward.
                    restored_lr = float(optimizer.param_groups[0]["lr"])
                    for group in optimizer.param_groups:
                        group["initial_lr"] = restored_lr
                    scheduler = optim.lr_scheduler.CosineAnnealingLR(
                        optimizer,
                        T_max=max(config.epochs, 1),
                        eta_min=min(restored_lr * 0.1, config.lr * 1e-2),
                    )
            else:
                scheduler.load_state_dict(sched_state)

        extra = ckpt.get("extra", {})
        if amp_enabled and isinstance(extra, dict) and "scaler_state_dict" in extra:
            scaler.load_state_dict(extra["scaler_state_dict"])

    best_ckpt_path = output_dir / "best_model.pth"
    last_ckpt_path = output_dir / "last_model.pth"
    last_val_results: Optional[Dict[str, Any]] = None

    total_epochs = start_epoch + config.epochs
    for epoch in range(start_epoch + 1, total_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler=scaler,
            use_amp=amp_enabled,
            show_progress=show_progress,
        )
        val_results = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            num_classes=config.num_classes,
            use_amp=amp_enabled,
            show_progress=show_progress,
        )
        last_val_results = val_results

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_results["loss"])
        history["val_miou"].append(val_results["miou"])
        history["val_per_image_miou"].append(val_results["per_image_miou"])
        history["val_pixel_accuracy"].append(val_results["pixel_accuracy"])
        history["lr"].append(current_lr)

        scheduler.step()

        extra_state = {"scaler_state_dict": scaler.state_dict()} if amp_enabled else None

        monitored_value = (
            val_results["loss"] if config.monitor_metric == "val_loss" else val_results["miou"]
        )
        if _is_better(monitored_value, best_metric, config.monitor_metric):
            best_metric = monitored_value
            save_checkpoint(
                best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_metric,
                monitor_metric=config.monitor_metric,
                history=history,
                extra=extra_state,
            )

        if config.save_every > 0 and epoch % config.save_every == 0:
            save_checkpoint(
                ckpt_dir / f"checkpoint_epoch_{epoch:03d}.pth",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_metric,
                monitor_metric=config.monitor_metric,
                history=history,
                extra=extra_state,
            )

        print(
            f"Epoch [{epoch:03d}/{total_epochs:03d}] | "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_results['loss']:.4f} | "
            f"val_mIoU={val_results['miou']:.4f} | "
            f"val_acc={val_results['pixel_accuracy']:.4f}",
            flush=True,
        )

    save_checkpoint(
        last_ckpt_path,
        epoch=total_epochs,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_metric=best_metric,
        monitor_metric=config.monitor_metric,
        history=history,
        extra={"scaler_state_dict": scaler.state_dict()} if amp_enabled else None,
    )

    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    plot_training_curves(history, save_path=output_dir / "training_curves.png", show=False)
    if last_val_results is not None:
        plot_confusion_matrix(
            last_val_results["confusion_matrix"],
            title="Validation Confusion Matrix (Row-Normalized)",
            save_path=output_dir / "val_confusion_matrix.png",
            show=False,
        )
        if best_ckpt_path.is_file():
            load_checkpoint(best_ckpt_path, model=model, map_location=device)
        model.eval()
        sample_img, sample_mask = val_dataset[0]
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            pred_mask = model(sample_img.unsqueeze(0).to(device)).argmax(dim=1).squeeze(0).cpu()
        plot_prediction(
            sample_img,
            sample_mask,
            pred_mask,
            mean=config.mean,
            std=config.std,
            class_names=CLASS_NAMES[: config.num_classes],
            save_path=output_dir / "val_sample_prediction.png",
            show=False,
        )

    return {
        "history": history,
        "best_metric": best_metric,
        "best_checkpoint": best_ckpt_path,
        "last_checkpoint": last_ckpt_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train U-Net on DynamicEarthNet.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root directory containing dataset & splits.")
    parser.add_argument("--split-dir", type=str, default="temp", help="Subdirectory containing train/val/test.txt.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/run"), help="Directory for checkpoints and plots.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=["cosine", "step"], default="cosine")
    parser.add_argument("--lr-step-size", type=int, default=10)
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--crop-size", type=int, default=512, help="Random crop size for training (0 to disable).")
    parser.add_argument("--resize-size", type=int, default=None, help="Optional square resize size.")
    parser.add_argument("--no-aug", action="store_true", help="Disable D4 geometric augmentations.")
    parser.add_argument(
        "--class-weight-mode",
        choices=["none", "log_inverse", "sqrt_inverse", "median_frequency", "inverse"],
        default="log_inverse",
    )
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--upsample-mode", choices=["transpose", "bilinear"], default="transpose")
    parser.add_argument("--monitor-metric", choices=["val_miou", "val_loss"], default="val_miou")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=Path, default=None)
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    config = TrainConfig(
        data_root=args.data_root,
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_type=args.scheduler,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        crop_size=None if args.crop_size == 0 else args.crop_size,
        resize_size=args.resize_size,
        augmentation=not args.no_aug,
        class_weight_mode=args.class_weight_mode,
        base_channels=args.base_channels,
        upsample_mode=args.upsample_mode,
        monitor_metric=args.monitor_metric,
        save_every=args.save_every,
        use_amp=not args.no_amp,
        seed=args.seed,
        resume_from=args.resume_from,
    )
    fit(config, show_progress=True)


if __name__ == "__main__":
    main()
