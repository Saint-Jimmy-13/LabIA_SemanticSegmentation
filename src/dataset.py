"""DynamicEarthNet dataset, preprocessing, and dataset statistics utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm

from src.config import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    IGNORE_INDEX,
    IGNORED_RAW_CLASS_IDX,
    NUM_BANDS,
    NUM_CLASSES,
    NUM_RAW_CLASSES,
)


def resolve_safe_path(data_root: str | Path, rel_path: str) -> Path:
    """Resolve ``rel_path`` under ``data_root``, rejecting absolute or escaping paths."""
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Split entry must be a relative path, got absolute path: {rel_path!r}")
    root_resolved = Path(data_root).resolve()
    target_resolved = (root_resolved / candidate).resolve()
    if not target_resolved.is_relative_to(root_resolved):
        raise ValueError(
            f"Split entry {rel_path!r} escapes data_root {str(data_root)!r}."
        )
    return target_resolved


def load_split_file(
    split_path: str | Path,
    data_root: Optional[str | Path] = None,
) -> list[tuple[str, str]]:
    """Read whitespace-separated ``(image_rel_path, label_rel_path)`` pairs.

    When ``data_root`` is provided, validates that every entry stays within ``data_root``.
    """
    path = Path(split_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")

    pairs: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"Malformed split entry at {path}:{line_num} (expected 2 paths, got {len(parts)})."
                )
            if data_root is not None:
                resolve_safe_path(data_root, parts[0])
                resolve_safe_path(data_root, parts[1])
            pairs.append((parts[0], parts[1]))
    if not pairs:
        raise ValueError(f"Split file is empty: {path}")
    return pairs


def decode_onehot_label(
    label_bands: np.ndarray,
    num_raw_classes: int = NUM_RAW_CLASSES,
    ignored_raw_class_idx: int = IGNORED_RAW_CLASS_IDX,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Convert a 7-band DynamicEarthNet binary mask (0/255) into a 2D class index map.

    Unlabeled pixels and pixels belonging to ``ignored_raw_class_idx`` (class 6:
    ``snow & ice``) are assigned ``ignore_index`` (-1).
    """
    if label_bands.ndim != 3 or label_bands.shape[0] < num_raw_classes:
        raise ValueError(
            f"Expected label tensor of shape (>= {num_raw_classes}, H, W), got {label_bands.shape}."
        )

    height, width = label_bands.shape[1], label_bands.shape[2]
    mask = np.full((height, width), ignore_index, dtype=np.int64)
    for class_idx in range(num_raw_classes):
        target_val = ignore_index if class_idx == ignored_raw_class_idx else class_idx
        mask[label_bands[class_idx] == 255] = target_val
    return mask


class DynamicEarthNetDataset(Dataset):
    """PyTorch Dataset for 4-band (BGRN) Planet imagery from DynamicEarthNet.

    Fixes key issues from the original prototype:
    - Always opens GeoTIFFs using ``with rasterio.open(...)`` to prevent handle leaks.
    - Defaults to random ``512x512`` crops during training so pixel scale matches
      native ``1024x1024`` validation/test tiles without resolution domain shift.
    - When ``resize_size`` is specified instead of cropping, uses bilinear interpolation
      for continuous imagery and nearest-neighbor interpolation for discrete masks.
    """

    def __init__(
        self,
        data_root: str | Path,
        mode: Literal["train", "val", "test"] = "train",
        split_dir: str = "temp",
        mean: Sequence[float] = DEFAULT_MEAN,
        std: Sequence[float] = DEFAULT_STD,
        augmentation: bool = True,
        crop_size: Optional[int] = 512,
        resize_size: Optional[int] = None,
        num_raw_classes: int = NUM_RAW_CLASSES,
        ignored_raw_class_idx: int = IGNORED_RAW_CLASS_IDX,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Mode {mode!r} not recognized; expected 'train', 'val', or 'test'.")

        self.data_root = Path(data_root)
        self.mode = mode
        self.augmentation = augmentation and (mode == "train")
        self.crop_size = crop_size if mode == "train" else None
        self.resize_size = resize_size
        self.num_raw_classes = num_raw_classes
        self.ignored_raw_class_idx = ignored_raw_class_idx
        self.ignore_index = ignore_index

        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        split_path = self.data_root / split_dir / f"{mode}.txt"
        self.samples = load_split_file(split_path, data_root=self.data_root)

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _random_crop(
        img: torch.Tensor, mask: torch.Tensor, crop_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, height, width = img.shape
        if height < crop_size or width < crop_size:
            raise ValueError(
                f"Image spatial size ({height}, {width}) is smaller than crop_size={crop_size}."
            )
        top = int(np.random.randint(0, height - crop_size + 1))
        left = int(np.random.randint(0, width - crop_size + 1))
        return (
            img[:, top : top + crop_size, left : left + crop_size],
            mask[top : top + crop_size, left : left + crop_size],
        )

    @staticmethod
    def _resize(
        img: torch.Tensor, mask: torch.Tensor, size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_resized = F.interpolate(
            img.unsqueeze(0),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        mask_resized = (
            F.interpolate(
                mask.unsqueeze(0).unsqueeze(0).float(),
                size=(size, size),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )
        return img_resized, mask_resized

    @staticmethod
    def _apply_d4_augmentation(
        img: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply random horizontal/vertical flips and 90-degree rotations (D4 symmetry group)."""
        if np.random.rand() < 0.5:
            img = torch.flip(img, dims=[2])
            mask = torch.flip(mask, dims=[1])
        if np.random.rand() < 0.5:
            img = torch.flip(img, dims=[1])
            mask = torch.flip(mask, dims=[0])
        k = int(np.random.randint(0, 4))
        if k > 0:
            img = torch.rot90(img, k=k, dims=[1, 2])
            mask = torch.rot90(mask, k=k, dims=[0, 1])
        return img, mask

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_rel, label_rel = self.samples[index]
        img_path = resolve_safe_path(self.data_root, img_rel)
        label_path = resolve_safe_path(self.data_root, label_rel)

        with rasterio.open(img_path) as src:
            # Read first 4 bands in native BGRN order -> shape (4, H, W)
            img_np = src.read([1, 2, 3, 4]).astype(np.float32)

        with rasterio.open(label_path) as src:
            label_np = src.read()

        mask_np = decode_onehot_label(
            label_np,
            num_raw_classes=self.num_raw_classes,
            ignored_raw_class_idx=self.ignored_raw_class_idx,
            ignore_index=self.ignore_index,
        )

        img = torch.from_numpy(img_np)
        mask = torch.from_numpy(mask_np)

        if self.resize_size is not None:
            img, mask = self._resize(img, mask, self.resize_size)
        elif self.crop_size is not None:
            img, mask = self._random_crop(img, mask, self.crop_size)

        if self.augmentation:
            img, mask = self._apply_d4_augmentation(img, mask)

        img = (img - self.mean) / self.std
        return img.contiguous(), mask.long().contiguous()


def compute_channel_stats(
    data_root: str | Path,
    split_file: str | Path,
    num_bands: int = NUM_BANDS,
    show_progress: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean and standard deviation across a split of GeoTIFF images."""
    root = Path(data_root)
    samples = load_split_file(split_file, data_root=root)

    band_sum = np.zeros(num_bands, dtype=np.float64)
    band_sq_sum = np.zeros(num_bands, dtype=np.float64)
    num_pixels = 0

    iterator = tqdm(samples, desc="Computing stats", leave=False) if show_progress else samples
    for img_rel, _ in iterator:
        with rasterio.open(resolve_safe_path(root, img_rel)) as src:
            img = src.read(list(range(1, num_bands + 1))).astype(np.float64)
        band_sum += img.sum(axis=(1, 2))
        band_sq_sum += (img**2).sum(axis=(1, 2))
        num_pixels += img.shape[1] * img.shape[2]

    mean = band_sum / num_pixels
    variance = np.maximum(band_sq_sum / num_pixels - mean**2, 0.0)
    std = np.sqrt(variance)
    return mean, std


def compute_class_counts(
    dataset: DynamicEarthNetDataset,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    show_progress: bool = False,
) -> Tuple[np.ndarray, int]:
    """Count exact valid pixels per class (and ignored pixels) directly from label GeoTIFFs."""
    counts = np.zeros(num_classes, dtype=np.int64)
    ignored_count = 0

    samples = dataset.samples
    iterator = tqdm(samples, desc="Counting pixels", leave=False) if show_progress else samples
    for _, label_rel in iterator:
        with rasterio.open(resolve_safe_path(dataset.data_root, label_rel)) as src:
            label_np = src.read()
        mask_np = decode_onehot_label(
            label_np,
            num_raw_classes=dataset.num_raw_classes,
            ignored_raw_class_idx=dataset.ignored_raw_class_idx,
            ignore_index=ignore_index,
        )
        ignored_count += int((mask_np == ignore_index).sum())
        valid = mask_np[(mask_np >= 0) & (mask_np < num_classes)]
        if valid.size > 0:
            counts += np.bincount(valid, minlength=num_classes)

    return counts, ignored_count


def compute_class_weights(
    class_counts: Sequence[int] | np.ndarray,
    mode: Literal["log_inverse", "sqrt_inverse", "median_frequency", "inverse"] = "log_inverse",
    log_offset: float = 1.02,
) -> torch.Tensor:
    """Compute normalized class weights from pixel counts to mitigate class imbalance.

    All modes normalize weights to mean 1.0 over present classes so loss magnitude
    remains comparable to unweighted CrossEntropyLoss.

    Modes:
        - ``log_inverse`` (recommended): ``1 / log(log_offset + freq)`` (ENet-style dampening).
        - ``sqrt_inverse``: ``1 / sqrt(freq)``.
        - ``inverse``: ``1 / freq`` (raw inverse frequency, normalized to mean 1.0).
        - ``median_frequency``: ``median(freq) / freq`` (note: equivalent to ``inverse``
          after mean-1 normalization and under PyTorch's weighted CrossEntropyLoss, kept
          as a named alias for compatibility).
    """
    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("class_counts must be a non-empty 1D sequence.")
    total = counts.sum()
    if total <= 0:
        raise ValueError("class_counts must contain at least one positive count.")

    present = counts > 0
    freqs = np.zeros_like(counts)
    freqs[present] = counts[present] / total

    weights = np.zeros_like(counts)
    if mode == "log_inverse":
        weights[present] = 1.0 / np.log(log_offset + freqs[present])
    elif mode == "sqrt_inverse":
        weights[present] = 1.0 / np.sqrt(freqs[present])
    elif mode == "median_frequency":
        median_freq = np.median(freqs[present])
        weights[present] = median_freq / freqs[present]
    elif mode == "inverse":
        weights[present] = 1.0 / freqs[present]
    else:
        raise ValueError(
            f"Unsupported weight mode={mode!r}; expected 'log_inverse', "
            "'sqrt_inverse', 'median_frequency', or 'inverse'."
        )

    weights[present] = weights[present] / weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)
