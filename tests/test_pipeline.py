"""End-to-end integration tests for training, checkpoint resume, evaluation, and plotting."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")

from src.config import TrainConfig
from src.evaluate import main as eval_main
from src.train import fit


def test_end_to_end_train_resume_and_evaluate(synthetic_dataset_root: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "run1"
    cfg = TrainConfig(
        data_root=synthetic_dataset_root,
        output_dir=out_dir,
        crop_size=32,
        augmentation=True,
        base_channels=8,
        upsample_mode="bilinear",
        epochs=2,
        batch_size=2,
        val_batch_size=1,
        lr=1e-2,
        scheduler_type="step",
        lr_step_size=1,
        lr_gamma=0.5,
        class_weight_mode="log_inverse",
        save_every=1,
        monitor_metric="val_loss",
        use_amp=False,
        seed=7,
    )

    result1 = fit(cfg, device=torch.device("cpu"))
    assert result1["best_checkpoint"].is_file()
    assert result1["last_checkpoint"].is_file()
    assert (out_dir / "history.json").is_file()
    assert (out_dir / "training_curves.png").is_file()
    assert (out_dir / "val_confusion_matrix.png").is_file()
    assert (out_dir / "val_sample_prediction.png").is_file()
    assert len(result1["history"]["train_loss"]) == 2
    assert result1["history"]["lr"] == [1e-2, 5e-3]

    # Resume for 2 more epochs and verify scheduler LR continues smoothly (no reset)
    cfg_resume = TrainConfig(
        data_root=synthetic_dataset_root,
        output_dir=out_dir,
        crop_size=32,
        augmentation=True,
        base_channels=8,
        upsample_mode="bilinear",
        epochs=2,
        batch_size=2,
        val_batch_size=1,
        lr=1e-2,
        scheduler_type="step",
        lr_step_size=1,
        lr_gamma=0.5,
        class_weight_mode="log_inverse",
        save_every=2,
        monitor_metric="val_loss",
        use_amp=False,
        seed=7,
        resume_from=result1["last_checkpoint"],
    )
    result2 = fit(cfg_resume, device=torch.device("cpu"))
    assert len(result2["history"]["train_loss"]) == 4
    assert result2["history"]["lr"] == [1e-2, 5e-3, 2.5e-3, 1.25e-3]

    # Run evaluation CLI end-to-end on the test split
    eval_out = tmp_path / "eval_out"
    eval_main(
        [
            "--data-root",
            str(synthetic_dataset_root),
            "--checkpoint",
            str(result2["best_checkpoint"]),
            "--split",
            "test",
            "--batch-size",
            "2",
            "--base-channels",
            "8",
            "--upsample-mode",
            "bilinear",
            "--save-dir",
            str(eval_out),
        ]
    )
    metrics_json = eval_out / "test_metrics.json"
    assert metrics_json.is_file()
    assert (eval_out / "test_confusion_matrix.png").is_file()
    assert (eval_out / "test_sample_prediction.png").is_file()

    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert payload["split"] == "test"
    assert len(payload["confusion_matrix"]) == 6
    assert 0.0 <= payload["pixel_accuracy"] <= 1.0


def test_cosine_resume_does_not_wrap_lr_upward(synthetic_dataset_root: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "cosine_run"
    cfg = TrainConfig(
        data_root=synthetic_dataset_root,
        output_dir=out_dir,
        crop_size=32,
        augmentation=False,
        base_channels=8,
        epochs=2,
        batch_size=2,
        val_batch_size=1,
        lr=1e-2,
        scheduler_type="cosine",
        class_weight_mode="none",
        save_every=0,
        use_amp=False,
        seed=11,
    )
    res1 = fit(cfg, device=torch.device("cpu"))
    assert len(res1["history"]["lr"]) == 2

    cfg_resume = TrainConfig(
        data_root=synthetic_dataset_root,
        output_dir=out_dir,
        crop_size=32,
        augmentation=False,
        base_channels=8,
        epochs=2,
        batch_size=2,
        val_batch_size=1,
        lr=1e-2,
        scheduler_type="cosine",
        class_weight_mode="none",
        save_every=0,
        use_amp=False,
        seed=11,
        resume_from=res1["last_checkpoint"],
    )
    res2 = fit(cfg_resume, device=torch.device("cpu"))
    lrs = res2["history"]["lr"]
    assert len(lrs) == 4
    # Learning rate must never bounce upward when continuing past T_max
    for prev_lr, next_lr in zip(lrs, lrs[1:]):
        assert next_lr <= prev_lr + 1e-12
