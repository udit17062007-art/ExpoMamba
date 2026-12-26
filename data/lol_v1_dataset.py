"""PyTorch Dataset and DataLoader utilities for the LOL-v1 dataset.

Example usage:
    >>> from data.lol_v1_dataset import LOLv1Dataset, build_lol_v1_dataloaders
    >>>
    >>> dataset_root = "/path/to/LOL-v1"
    >>> train_dataset = LOLv1Dataset(root=dataset_root, split="train", patch_size=324)
    >>> eval_dataset = LOLv1Dataset(root=dataset_root, split="eval")
    >>>
    >>> train_loader, eval_loader = build_lol_v1_dataloaders(
    ...     root=dataset_root,
    ...     batch_size=18,
    ...     patch_size=324,
    ...     num_workers=2,
    ... )
    >>> batch = next(iter(train_loader))
    >>> print(batch["low"].shape, batch["high"].shape, batch["name"][0])
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class LOLv1Dataset(Dataset):
    """PyTorch Dataset for paired low-light and normal-light LOL-v1 images.

    Expected directory structure under ``root``:
        LOL-v1/
            our485/
                low/
                high/
            eval15/
                low/
                high/

    Args:
        root: Path to the ``LOL-v1`` root directory.
        split: Dataset split, either ``"train"`` (uses ``our485``) or
            ``"eval"`` (uses ``eval15``).
        patch_size: Square random-crop size applied identically to ``low`` and
            ``high`` images when ``split="train"``. Ignored when
            ``split="eval"``. Set to ``None`` to disable cropping during
            training. Defaults to ``324``.
    """

    _SPLIT_TO_DIR = {
        "train": "our485",
        "eval": "eval15",
    }

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        patch_size: Optional[int] = 324,
    ) -> None:
        super().__init__()

        if split not in self._SPLIT_TO_DIR:
            raise ValueError(
                f"Invalid split '{split}'. Expected one of {tuple(self._SPLIT_TO_DIR.keys())}."
            )

        if patch_size is not None and patch_size <= 0:
            raise ValueError(f"patch_size must be a positive integer or None, got {patch_size}.")

        self.root = Path(root)
        self.split = split
        self.patch_size = patch_size if split == "train" else None

        split_dir = self.root / self._SPLIT_TO_DIR[split]
        self.low_dir = split_dir / "low"
        self.high_dir = split_dir / "high"

        if not self.root.is_dir():
            raise FileNotFoundError(f"LOL-v1 root directory does not exist: {self.root}")
        if not self.low_dir.is_dir():
            raise FileNotFoundError(f"Low-light directory does not exist: {self.low_dir}")
        if not self.high_dir.is_dir():
            raise FileNotFoundError(f"Ground-truth directory does not exist: {self.high_dir}")

        self.pairs: List[Tuple[Path, Path, str]] = self._collect_pairs()

    def _collect_pairs(self) -> List[Tuple[Path, Path, str]]:
        """Find and validate matching low/high image pairs by filename."""
        low_files = {
            p.name: p
            for p in sorted(self.low_dir.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _IMAGE_EXTENSIONS
        }
        high_files = {
            p.name: p
            for p in sorted(self.high_dir.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _IMAGE_EXTENSIONS
        }

        if not low_files:
            raise ValueError(f"No image files found in {self.low_dir}.")
        if not high_files:
            raise ValueError(f"No image files found in {self.high_dir}.")

        missing_in_high = sorted(set(low_files.keys()) - set(high_files.keys()))
        missing_in_low = sorted(set(high_files.keys()) - set(low_files.keys()))

        if missing_in_high or missing_in_low:
            errors = []
            if missing_in_high:
                errors.append(f"missing in high/: {missing_in_high[:5]}")
            if missing_in_low:
                errors.append(f"missing in low/: {missing_in_low[:5]}")
            raise FileNotFoundError(
                f"Mismatched image pairs in {self.low_dir.parent}: {'; '.join(errors)}."
            )

        return [(low_files[name], high_files[name], name) for name in sorted(low_files.keys())]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str]]:
        low_path, high_path, name = self.pairs[index]

        with Image.open(low_path) as img:
            low_img = img.convert("RGB")
        with Image.open(high_path) as img:
            high_img = img.convert("RGB")

        if low_img.size != high_img.size:
            raise ValueError(
                f"Dimension mismatch for '{name}': low image is {low_img.size}, "
                f"high image is {high_img.size}."
            )

        if self.split == "train" and self.patch_size is not None:
            width, height = low_img.size
            if width < self.patch_size or height < self.patch_size:
                raise ValueError(
                    f"Crop size {self.patch_size}x{self.patch_size} does not fit inside "
                    f"image '{name}' with size {width}x{height} (W x H)."
                )
            top, left, crop_h, crop_w = transforms.RandomCrop.get_params(
                low_img, output_size=(self.patch_size, self.patch_size)
            )
            low_img = TF.crop(low_img, top, left, crop_h, crop_w)
            high_img = TF.crop(high_img, top, left, crop_h, crop_w)

        low_tensor = TF.to_tensor(low_img).to(dtype=torch.float32)
        high_tensor = TF.to_tensor(high_img).to(dtype=torch.float32)

        return {
            "low": low_tensor,
            "high": high_tensor,
            "name": name,
        }


def build_lol_v1_dataloaders(
    root: Union[str, Path],
    batch_size: int = 18,
    eval_batch_size: int = 1,
    patch_size: Optional[int] = 324,
    num_workers: int = 2,
    pin_memory: Optional[bool] = None,
    drop_last: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """Create training and evaluation DataLoaders for the LOL-v1 dataset.

    Args:
        root: Path to the ``LOL-v1`` root directory.
        batch_size: Batch size for the training DataLoader. Defaults to ``18``.
        eval_batch_size: Batch size for the evaluation DataLoader. Defaults to ``1``.
        patch_size: Square random-crop size for training images. Defaults to ``324``.
        num_workers: Number of worker processes for data loading. Defaults to ``2``.
        pin_memory: Whether to pin host memory for faster GPU transfer. If ``None``,
            automatically enabled when CUDA is available.
        drop_last: Whether to drop the last incomplete training batch. Defaults to ``False``.

    Returns:
        A tuple ``(train_loader, eval_loader)``.
    """
    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory

    train_dataset = LOLv1Dataset(root=root, split="train", patch_size=patch_size)
    eval_dataset = LOLv1Dataset(root=root, split="eval", patch_size=None)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=drop_last,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    return train_loader, eval_loader
