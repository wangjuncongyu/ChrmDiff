"""PyTorch dataset for chromosome images with mask-aware preprocessing.

Each sample returns ``(image, mask, label, status, file_path)`` where:

* ``image``  - (1, H, W) tensor normalized to [-1, 1]
* ``mask``   - (1, H, W) binary foreground mask
* ``label``  - integer class index parsed from the filename
* ``status`` - string status marker ("normal"), reserved for metadata use
* ``file_path`` - source path, useful for debugging and result logging

Key features:
    - multi-root loading with pickle file-path caching
    - threshold + morphology + median filtering for mask generation
    - optional mask erasure to train mask-independent generation
    - masked CLAHE contrast enhancement inside the foreground
"""

from __future__ import annotations

import glob
import os.path as osp
import pickle

import numpy as np
import torch
from PIL import Image

from utils import extract_label_from_filename, generate_foreground_mask, masked_clahe_equalization


class ChrmDataset(torch.utils.data.Dataset):
    """Dataset of chromosome images and their derived foreground masks.

    Args:
        img_roots: One directory or a list of directories containing images.
        mask_zero_prob: Probability of zeroing the mask for a sample, which
            teaches the model to generate without relying on the mask signal.
        transform: Optional albumentations-style transform applied jointly to
            the image and mask before normalization.
    """

    def __init__(
        self,
        img_roots: str | list[str],
        mask_zero_prob: float = 0.0,
        transform=None,
    ) -> None:
        self.mask_zero_prob = mask_zero_prob
        self.transform = transform

        if isinstance(img_roots, str):
            img_roots = [img_roots]

        self.img_files: list[str] = []
        for img_root in img_roots:
            cache_path = osp.join(img_root, "file_cache.pkl")
            if osp.exists(cache_path):
                print(f"[ChrmDataset] Loading file cache: {cache_path}")
                current_files = self._load_cache(cache_path)
            else:
                current_files = glob.glob(osp.join(img_root, "**", "*.PNG"), recursive=True)
                print(f"[ChrmDataset] Saving file cache: {cache_path}")
                self._save_cache(cache_path, current_files)
            self.img_files.extend(current_files)

        np.random.shuffle(self.img_files)
        print(f"[ChrmDataset] Found {len(self.img_files)} chromosome images.")

    def __len__(self) -> int:
        return len(self.img_files)

    def __getitem__(self, index: int):
        """Load and preprocess one sample."""
        file_path = self.img_files[index]
        label = extract_label_from_filename(file_path)

        try:
            image = np.array(Image.open(file_path).convert("L"))
        except OSError:
            print(f"[ChrmDataset] Cannot read {file_path}; falling back to first image.")
            file_path = self.img_files[0]
            image = np.array(Image.open(file_path).convert("L"))
            label = extract_label_from_filename(file_path)

        mask = generate_foreground_mask(image)

        if np.random.rand() < self.mask_zero_prob:
            mask = np.zeros_like(mask)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]

        image[mask == 0] = 255
        image = masked_clahe_equalization(image, mask)

        image_tensor = torch.from_numpy((image / 255.0) * 2.0 - 1.0).unsqueeze(0).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        return image_tensor, mask_tensor, label, "normal", file_path

    # ------------------------------------------------------------------
    # Cache I/O
    # ------------------------------------------------------------------

    @staticmethod
    def _save_cache(cache_path: str, files: list[str]) -> None:
        """Persist a list of image paths to a pickle cache."""
        with open(cache_path, "wb") as handle:
            pickle.dump(files, handle)

    @staticmethod
    def _load_cache(cache_path: str) -> list[str]:
        """Load a list of image paths from a pickle cache."""
        with open(cache_path, "rb") as handle:
            return pickle.load(handle)


__all__ = ["ChrmDataset"]
