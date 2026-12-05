"""Shared pytest fixtures generating synthetic DynamicEarthNet GeoTIFF datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


def _write_geotiff(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count, height, width = array.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=array.dtype,
        crs="EPSG:4326",
        transform=from_origin(10.0, 45.0, 0.0001, 0.0001),
    ) as dst:
        dst.write(array)


@pytest.fixture
def synthetic_dataset_root(tmp_path: Path) -> Path:
    """Create a minimal synthetic DynamicEarthNet directory with 4-band images & 7-band labels."""
    rng = np.random.default_rng(0)
    root = tmp_path / "dyn_earth_net"
    split_dir = root / "temp"
    split_dir.mkdir(parents=True, exist_ok=True)

    height, width = 64, 64

    def make_split(split_name: str, count: int) -> None:
        lines: list[str] = []
        for idx in range(count):
            img_rel = f"images/{split_name}_{idx}.tif"
            lbl_rel = f"labels/{split_name}_{idx}.tif"

            # 4-band BGRN uint16 imagery
            img = rng.integers(200, 3000, size=(4, height, width), dtype=np.uint16)
            _write_geotiff(root / img_rel, img)

            # 7-band one-hot binary mask (0 or 255), including class 6 (snow & ice -> ignored)
            class_map = rng.integers(0, 7, size=(height, width), dtype=np.int64)
            # Guarantee every class 0..6 appears at least once
            for c in range(7):
                class_map[0, c] = c
            onehot = np.zeros((7, height, width), dtype=np.uint8)
            for c in range(7):
                onehot[c, class_map == c] = 255
            _write_geotiff(root / lbl_rel, onehot)

            lines.append(f"{img_rel} {lbl_rel}\n")

        (split_dir / f"{split_name}.txt").write_text("".join(lines), encoding="utf-8")

    make_split("train", 4)
    make_split("val", 2)
    make_split("test", 2)
    return root
