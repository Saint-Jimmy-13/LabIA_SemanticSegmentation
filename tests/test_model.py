"""Tests for the U-Net segmentation architecture."""

from __future__ import annotations

import pytest
import torch

from src.model import UNet


@pytest.mark.parametrize("upsample_mode", ["transpose", "bilinear"])
@pytest.mark.parametrize("spatial_size", [(64, 64), (65, 73), (128, 96)])
def test_unet_forward_shapes(upsample_mode: str, spatial_size: tuple[int, int]) -> None:
    model = UNet(in_channels=4, num_classes=6, base_channels=8, upsample_mode=upsample_mode)
    x = torch.randn(2, 4, *spatial_size)
    out = model(x)
    assert out.shape == (2, 6, *spatial_size)


def test_unet_backward_pass() -> None:
    model = UNet(in_channels=4, num_classes=6, base_channels=8)
    x = torch.randn(2, 4, 32, 32)
    targets = torch.randint(0, 6, (2, 32, 32))
    logits = model(x)
    loss = torch.nn.CrossEntropyLoss()(logits, targets)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_unet_invalid_upsample_mode_raises() -> None:
    with pytest.raises(ValueError, match="upsample_mode"):
        UNet(upsample_mode="nearest")  # type: ignore[arg-type]
