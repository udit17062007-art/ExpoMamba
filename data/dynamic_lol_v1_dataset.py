"""Dynamic-patch LOL-v1 Dataset, BatchSampler, and DataLoader for ExpoMamba.

Research Limitation Notice:
    Appendix E, Figure 9 of the 2026 WACV ExpoMamba paper depicts reflect padding
    and ROI-based loss computation, but the exact padding dimensions and ROI
    selection algorithm are not fully specified in the paper text. Accordingly,
    this implementation uses paired random crops of size ``(patch_size, patch_size)``
    from ``our485/low`` and ``our485/high`` without the additional reflect-padding
    or ROI-based procedure, and does not claim exact reproduction of that
    unspecified step.

Example usage:
    >>> from data.dynamic_lol_v1_dataset import build_dynamic_lol_v1_dataloader
    >>>
    >>> loader = build_dynamic_lol_v1_dataloader(
    ...     root="/path/to/LOL-v1",
    ...     filenames=["2.png", "3.png", ...],  # e.g., 436-image training split
    ...     seed=3407,
    ... )
    >>> loader.batch_sampler.set_epoch(0)
    >>> batch = next(iter(loader))
    >>> print(batch["low"].shape, batch["high"].shape, batch["patch_size"])
"""

import random
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import functional as TF

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

DEFAULT_PATCH_BATCH_MAP: Dict[int, int] = {
    128: 8,
    256: 6,
    324: 4,
}


class DynamicPatchLOLv1Dataset(Dataset):
    """LOL-v1 training dataset supporting per-item dynamic random crop sizes.

    Reads paired RGB images from ``<root>/our485/low`` and ``<root>/our485/high``,
    optionally filtered to a caller-provided list of filenames (such as the
    reproducible 436-image training split).

    Items are indexed by a ``(index, patch_size)`` tuple so a batch sampler can
    assign a shared crop size to every image in a batch. No ImageNet normalization
    is applied; output tensors are ``torch.float32`` in ``[0.0, 1.0]`` with
    ``CHW`` layout.

    Note:
        This dataset performs paired random crops without the unspecified
        reflect-padding and ROI-based procedure depicted in Appendix E, Figure 9
        of the 2026 WACV ExpoMamba paper.

    Args:
        root: Path to the ``LOL-v1`` root directory containing ``our485/``.
        filenames: Optional sequence of image filenames (e.g., ``["2.png", ...]``)
            to include. When ``None``, all valid paired images in ``our485`` are
            used.
    """

    def __init__(
        self,
        root: Union[str, Path],
        filenames: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()

        self.root = Path(root)
        self.split_dir = self.root / "our485"
        self.low_dir = self.split_dir / "low"
        self.high_dir = self.split_dir / "high"

        if not self.root.is_dir():
            raise FileNotFoundError(f"LOL-v1 root directory does not exist: {self.root}")
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"LOL-v1 training directory does not exist: {self.split_dir}")
        if not self.low_dir.is_dir():
            raise FileNotFoundError(f"Low-light directory does not exist: {self.low_dir}")
        if not self.high_dir.is_dir():
            raise FileNotFoundError(f"Ground-truth directory does not exist: {self.high_dir}")

        self.pairs: List[Tuple[Path, Path, str]] = self._collect_pairs(filenames)

    def _collect_pairs(
        self,
        filenames: Optional[Sequence[str]],
    ) -> List[Tuple[Path, Path, str]]:
        """Find, filter, and validate matching low/high image pairs by filename."""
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

        if filenames is None:
            missing_in_high = sorted(set(low_files.keys()) - set(high_files.keys()))
            missing_in_low = sorted(set(high_files.keys()) - set(low_files.keys()))
            if missing_in_high or missing_in_low:
                errors = []
                if missing_in_high:
                    errors.append(f"missing in high/: {missing_in_high[:5]}")
                if missing_in_low:
                    errors.append(f"missing in low/: {missing_in_low[:5]}")
                raise FileNotFoundError(
                    f"Mismatched image pairs in {self.split_dir}: {'; '.join(errors)}."
                )
            selected_names = sorted(low_files.keys())
        else:
            if isinstance(filenames, (str, bytes)):
                raise TypeError(
                    "filenames must be a sequence of filename strings (e.g., list[str]), "
                    f"not {type(filenames).__name__}."
                )

            selected_names = list(filenames)
            if not selected_names:
                raise ValueError("filenames must not be empty when provided.")

            seen = set()
            duplicates: List[str] = []
            for name in selected_names:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"Invalid filename entry in filenames: {name!r}.")
                if Path(name).name != name:
                    raise ValueError(
                        f"filenames entries must be bare filenames without directory parts, got {name!r}."
                    )
                if Path(name).suffix.lower() not in _IMAGE_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported image extension for filename {name!r}. "
                        f"Supported extensions: {sorted(_IMAGE_EXTENSIONS)}."
                    )
                if name in seen:
                    duplicates.append(name)
                seen.add(name)

            if duplicates:
                raise ValueError(
                    f"Duplicate filenames provided in split: {sorted(set(duplicates))[:5]}."
                )

            missing_in_low = sorted(name for name in selected_names if name not in low_files)
            missing_in_high = sorted(name for name in selected_names if name not in high_files)
            if missing_in_low or missing_in_high:
                errors = []
                if missing_in_low:
                    errors.append(f"missing in low/: {missing_in_low[:5]}")
                if missing_in_high:
                    errors.append(f"missing in high/: {missing_in_high[:5]}")
                raise FileNotFoundError(
                    f"Requested filenames not found in {self.split_dir}: {'; '.join(errors)}."
                )

        return [(low_files[name], high_files[name], name) for name in selected_names]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self,
        item: Tuple[int, int],
    ) -> Dict[str, Union[torch.Tensor, str, int]]:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise TypeError(
                "DynamicPatchLOLv1Dataset expects an index tuple (index, patch_size), "
                f"got {item!r}."
            )

        index, patch_size = item
        if not isinstance(index, int):
            raise TypeError(f"index must be an int, got {type(index).__name__}.")
        if not isinstance(patch_size, int) or patch_size <= 0:
            raise ValueError(f"patch_size must be a positive int, got {patch_size!r}.")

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

        width, height = low_img.size
        if width < patch_size or height < patch_size:
            raise ValueError(
                f"Crop size {patch_size}x{patch_size} does not fit inside "
                f"image '{name}' with size {width}x{height} (W x H)."
            )

        top, left, crop_h, crop_w = transforms.RandomCrop.get_params(
            low_img, output_size=(patch_size, patch_size)
        )
        low_img = TF.crop(low_img, top, left, crop_h, crop_w)
        high_img = TF.crop(high_img, top, left, crop_h, crop_w)

        low_tensor = TF.to_tensor(low_img).to(dtype=torch.float32)
        high_tensor = TF.to_tensor(high_img).to(dtype=torch.float32)

        return {
            "low": low_tensor,
            "high": high_tensor,
            "name": name,
            "patch_size": patch_size,
        }


class DynamicPatchBatchSampler(Sampler[List[Tuple[int, int]]]):
    """Batch sampler that selects a random patch size and matching batch size per batch.

    For each batch, one ``patch_size`` is sampled uniformly from
    ``patch_batch_map`` (by default ``{128: 8, 256: 6, 324: 4}``), and all
    indices in that batch are paired with that same ``patch_size`` as
    ``(index, patch_size)`` tuples.

    Every epoch shuffles all dataset indices once without repetition or omission,
    preserving any final incomplete batch (``drop_last=False``).

    Args:
        dataset_size: Number of samples in the dataset.
        patch_batch_map: Mapping from ``patch_size`` to ``batch_size``.
            Defaults to ``{128: 8, 256: 6, 324: 4}``.
        seed: Base random seed for reproducible shuffling and patch selection.
            Defaults to ``3407``.
    """

    def __init__(
        self,
        dataset_size: int,
        patch_batch_map: Optional[Mapping[int, int]] = None,
        seed: int = 3407,
    ) -> None:
        if not isinstance(dataset_size, int) or dataset_size <= 0:
            raise ValueError(f"dataset_size must be a positive int, got {dataset_size!r}.")
        if not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}.")

        resolved_map = (
            dict(DEFAULT_PATCH_BATCH_MAP) if patch_batch_map is None else dict(patch_batch_map)
        )
        if not resolved_map:
            raise ValueError("patch_batch_map must not be empty.")

        for patch_size, batch_size in resolved_map.items():
            if not isinstance(patch_size, int) or patch_size <= 0:
                raise ValueError(
                    f"All patch sizes in patch_batch_map must be positive ints, got {patch_size!r}."
                )
            if not isinstance(batch_size, int) or batch_size <= 0:
                raise ValueError(
                    f"All batch sizes in patch_batch_map must be positive ints, got {batch_size!r}."
                )

        self.dataset_size = dataset_size
        self.patch_batch_map: Dict[int, int] = resolved_map
        self.patch_sizes: List[int] = list(resolved_map.keys())
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch number used to seed per-epoch shuffling and patch sampling."""
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}.")
        self.epoch = epoch

    def _build_batches(self) -> List[List[Tuple[int, int]]]:
        """Deterministically construct all batches for the current ``(seed, epoch)``."""
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(self.dataset_size))
        rng.shuffle(indices)

        batches: List[List[Tuple[int, int]]] = []
        cursor = 0
        while cursor < self.dataset_size:
            patch_size = rng.choice(self.patch_sizes)
            batch_size = self.patch_batch_map[patch_size]
            batch_indices = indices[cursor : cursor + batch_size]
            batches.append([(idx, patch_size) for idx in batch_indices])
            cursor += len(batch_indices)

        return batches

    def __iter__(self) -> Iterator[List[Tuple[int, int]]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        return len(self._build_batches())


def build_dynamic_lol_v1_dataloader(
    root: Union[str, Path],
    filenames: Optional[Sequence[str]] = None,
    patch_batch_map: Optional[Mapping[int, int]] = None,
    seed: int = 3407,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    """Build a training DataLoader using ``DynamicPatchBatchSampler``.

    Note:
        This loader uses paired random crops without the unspecified
        reflect-padding and ROI-based procedure depicted in Appendix E, Figure 9
        of the 2026 WACV ExpoMamba paper.

    Args:
        root: Path to the ``LOL-v1`` root directory containing ``our485/``.
        filenames: Optional sequence of filenames (e.g., the 436-image training
            split). When ``None``, uses all paired images in ``our485``.
        patch_batch_map: Mapping from ``patch_size`` to ``batch_size``.
            Defaults to ``{128: 8, 256: 6, 324: 4}``.
        seed: Random seed passed to ``DynamicPatchBatchSampler``. Defaults to ``3407``.
        num_workers: Number of DataLoader worker processes. Defaults to ``0``.
        pin_memory: Whether to pin host memory in DataLoader. Defaults to ``True``.

    Returns:
        Configured PyTorch ``DataLoader`` yielding batches with keys ``"low"``,
        ``"high"``, ``"name"``, and ``"patch_size"``.
    """
    dataset = DynamicPatchLOLv1Dataset(root=root, filenames=filenames)
    batch_sampler = DynamicPatchBatchSampler(
        dataset_size=len(dataset),
        patch_batch_map=patch_batch_map,
        seed=seed,
    )

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
