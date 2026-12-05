"""Tests for reproducibility utilities and checkpoint persistence."""

from __future__ import annotations

import random

import numpy as np
import torch

from src.model import UNet
from src.utils import load_checkpoint, save_checkpoint, set_seed


def test_set_seed_is_reproducible_and_preserves_callables() -> None:
    set_seed(123)
    assert callable(random.seed)
    assert callable(np.random.seed)

    r1 = random.random()
    n1 = float(np.random.rand())
    t1 = float(torch.rand(1).item())

    set_seed(123)
    assert random.random() == r1
    assert float(np.random.rand()) == n1
    assert float(torch.rand(1).item()) == t1


def test_checkpoint_roundtrip_with_scheduler(tmp_path) -> None:
    model = UNet(in_channels=4, num_classes=6, base_channels=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    # Simulate 3 epochs so scheduler decays LR once
    x = torch.randn(1, 4, 32, 32)
    for _ in range(3):
        optimizer.zero_grad()
        loss = model(x).mean()
        loss.backward()
        optimizer.step()
        scheduler.step()

    expected_lr = optimizer.param_groups[0]["lr"]
    ckpt_path = tmp_path / "nested" / "dir" / "ckpt.pth"
    save_checkpoint(
        ckpt_path,
        epoch=3,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_metric=0.42,
        history={"train_loss": [1.0, 0.8, 0.6]},
    )
    assert ckpt_path.is_file()

    model2 = UNet(in_channels=4, num_classes=6, base_channels=8)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=2, gamma=0.5)

    ckpt = load_checkpoint(ckpt_path, model=model2, optimizer=optimizer2, scheduler=scheduler2)
    assert ckpt["epoch"] == 3
    assert ckpt["best_metric"] == 0.42
    assert ckpt["history"]["train_loss"] == [1.0, 0.8, 0.6]
    assert optimizer2.param_groups[0]["lr"] == expected_lr
    assert scheduler2.last_epoch == scheduler.last_epoch

    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
