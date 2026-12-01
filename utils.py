"""Image preprocessing, tensor helpers and similarity metrics for ChrmDiff.

All functions in this module are stateless utilities shared by the dataset,
the training script and the public inference API (:mod:`chrm_api`).
"""

from __future__ import annotations

import os.path as osp
import re
from math import exp
from typing import Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import median_filter
from skimage import morphology
from skimage.metrics import structural_similarity as ssim

ArrayLike = Union[np.ndarray, torch.Tensor, int, float]
Number = Union[int, float, np.integer, np.floating]


# ---------------------------------------------------------------------------
# Image loading / preprocessing
# ---------------------------------------------------------------------------

def extract_label_from_filename(filename: str) -> int:
    """Extract a class label from the leading digits of a filename.

    Args:
        filename: Path such as ``01L.PNG`` or ``1_2021-09000_1_9_...PNG``.

    Returns:
        The leading integer (leading zeros are stripped), e.g. ``01`` -> ``1``.

    Raises:
        ValueError: If the basename does not start with a digit.
    """
    match = re.match(r"^(\d+)", osp.basename(filename))
    if match is None:
        raise ValueError(f"Cannot extract a class label from filename: {filename}")
    return int(match.group(1))


def generate_foreground_mask(gray_image: np.ndarray) -> np.ndarray:
    """Generate a binary foreground mask from a grayscale chromosome image.

    Pipeline: threshold at 253 -> remove small objects/holes -> 7x7 median
    filter -> re-threshold. Background is near-white, so darker pixels are
    considered foreground.

    Args:
        gray_image: 2-D uint8 grayscale image.

    Returns:
        2-D float32 array with values in {0.0, 1.0}.
    """
    mask = np.zeros_like(gray_image)
    mask[gray_image < 253] = 1

    mask_clean = morphology.remove_small_objects(mask.astype(bool), min_size=50)
    mask_clean = morphology.remove_small_holes(mask_clean, area_threshold=30)

    mask_uint8 = mask_clean.astype(np.uint8) * 255
    mask_filtered = median_filter(mask_uint8, size=7)
    return (mask_filtered > 127).astype(np.float32)


def masked_clahe_equalization(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE only inside the chromosome foreground region.

    Args:
        image: Grayscale image (H, W), normally uint8.
        mask: Binary mask (H, W). If None, CLAHE is applied to the full image.
        clip_limit: CLAHE contrast limit; smaller values reduce over-enhancement.
        tile_grid_size: CLAHE tile grid; larger tiles give smoother results.

    Returns:
        Equalized uint8 image of the same shape as ``image``.
    """
    if image.ndim > 2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if mask is None:
        return clahe.apply(image)

    equalized = image.copy()
    foreground = mask > 0
    equalized[foreground] = clahe.apply(image)[foreground]
    return equalized


def load_chromosome_image(file_path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Load a chromosome image and derive its mask and class label.

    Args:
        file_path: Path to a grayscale chromosome image.

    Returns:
        A tuple ``(image, mask, label)`` where ``image`` is a uint8 (H, W)
        array, ``mask`` is a float32 binary (H, W) array and ``label`` is
        the integer class index parsed from the filename.
    """
    image = np.ascontiguousarray(Image.open(file_path).convert("L"))
    mask = generate_foreground_mask(image)
    label = extract_label_from_filename(file_path)
    return image, mask, label


def preprocess_data(
    image: np.ndarray,
    mask: np.ndarray,
    target_size: tuple[int, int] = (256, 256),
) -> tuple[np.ndarray, np.ndarray]:
    """Resize an image/mask pair and normalize the image to [-1, 1].

    The mask uses nearest-neighbour interpolation to keep it binary; pixels
    outside the mask are forced to white (255) before masked CLAHE.

    Args:
        image: 2-D grayscale image.
        mask: 2-D binary mask with the same spatial shape as ``image``.
        target_size: ``(height, width)`` of the output.

    Returns:
        A tuple ``(normalized_image, resized_mask)``. ``normalized_image``
        is float32 in [-1, 1] and ``resized_mask`` is binary.
    """
    height, width = target_size
    resized_image = cv2.resize(image, (width, height))
    resized_mask = cv2.resize(
        mask, (width, height), interpolation=cv2.INTER_NEAREST
    )
    resized_image[resized_mask == 0] = 255
    resized_image = masked_clahe_equalization(resized_image, resized_mask)
    normalized_image = resized_image / 255.0 * 2.0 - 1.0
    return normalized_image, resized_mask


def revert_to_grayscale(image: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a [-1, 1] image back to an 8-bit grayscale numpy array."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    return np.asarray(((np.asarray(image) + 1.0) / 2.0) * 255, dtype=np.uint8)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a (N, C, H, W) tensor into a (N, H, W, C) numpy array."""
    return tensor.detach().permute(0, 2, 3, 1).cpu().numpy()


def numpy_to_tensor(value: np.ndarray) -> torch.Tensor:
    """Convert a numpy array into a tensor without copying when possible."""
    return torch.as_tensor(value)


# ---------------------------------------------------------------------------
# Tensor shape helpers
# ---------------------------------------------------------------------------

def to_tensor(value: ArrayLike) -> torch.Tensor:
    """Convert a scalar, numpy array or tensor into a tensor.

    Args:
        value: Supported scalar, numpy array or ``torch.Tensor``.

    Returns:
        A ``torch.Tensor``. Scalars become 1-D tensors of length one.

    Raises:
        TypeError: If ``value`` has an unsupported type.
    """
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value)
    if isinstance(value, Number):
        return torch.tensor([value])
    raise TypeError(f"Unsupported input type: {type(value).__name__}")


def ensure_batched(value: ArrayLike, num_core_dims: int) -> torch.Tensor:
    """Ensure an input has an explicit batch dimension.

    This helper accepts single samples and batches, as numpy arrays, tensors
    or Python lists. For spatial data (``num_core_dims=2``) a single ``(H, W)``
    input becomes ``(1, 1, H, W)`` and a grayscale batch ``(N, H, W)`` becomes
    ``(N, 1, H, W)``; for labels (``num_core_dims=1``) a scalar or 1-D input
    becomes ``(B,)``. Images are single-channel throughout ChrmDiff, so a 3-D
    spatial input is always interpreted as a batch rather than ``(C, H, W)``.

    Args:
        value: Input sample, batch of samples, or list of samples.
        num_core_dims: Number of non-batch dimensions (1 for labels, 2 for
            images/masks).

    Returns:
        A tensor with a batch dimension.
    """
    if isinstance(value, Number):
        return torch.tensor([value])

    if isinstance(value, (list, tuple)):
        tensors = [to_tensor(item) for item in value]
        stacked = torch.stack(tensors, dim=0)
        if num_core_dims == 1:
            return stacked.flatten()
        if num_core_dims == 2:
            # Each element may already be (C, H, W); avoid an extra channel dim.
            if stacked.dim() == 4:
                return stacked
            return stacked.unsqueeze(1)
        return stacked

    tensor = to_tensor(value)
    if num_core_dims == 1:
        return tensor.reshape(-1) if tensor.dim() != 1 else tensor
    # For images/masks (single-channel):
    #   (H, W)     -> (1, 1, H, W)   single sample
    #   (N, H, W)  -> (N, 1, H, W)   grayscale batch, not (C, H, W)
    #   (N, 1,H,W) -> unchanged      already batched with channel axis
    if tensor.dim() == num_core_dims:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == num_core_dims + 1:
        tensor = tensor.unsqueeze(1)
    return tensor


def interpolate_to_size(image: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
    """Interpolate a tensor to ``target_size`` with bilinear interpolation."""
    return F.interpolate(
        image.float(), size=target_size, mode="bilinear", align_corners=False
    )


# ---------------------------------------------------------------------------
# Similarity / SSIM metrics
# ---------------------------------------------------------------------------

def grouped_cosine_similarity(
    latent: torch.Tensor,
    candidate_latents: torch.Tensor,
    temperature: float = 0.07,
    num_groups: int | None = None,
) -> torch.Tensor:
    """Compute cosine similarity between each anchor and a group of candidates.

    ``candidate_latents`` is expected to contain ``num_groups`` candidates per
    anchor, ordered as ``[anchor0_group, anchor1_group, ...]``.

    Args:
        latent: (B, D) anchor features.
        candidate_latents: (B * K, D) candidate features.
        temperature: Softmax temperature applied to the similarities.
        num_groups: Number of candidates per anchor. Inferred if omitted.

    Returns:
        (B, K) array of class probabilities.
    """
    if latent.dim() != 2 or candidate_latents.dim() != 2:
        raise ValueError("Input features must be 2-D tensors of shape (N, D).")

    batch_size, dim = latent.shape
    groups = num_groups or candidate_latents.size(0) // batch_size
    if candidate_latents.size(0) != batch_size * groups:
        raise ValueError(
            "candidate_latents must contain exactly batch_size * num_groups rows."
        )
    if candidate_latents.size(1) != dim:
        raise ValueError("Anchor and candidate feature dimensions must match.")

    candidates = candidate_latents.view(batch_size, groups, dim)
    anchor_norm = F.normalize(latent, dim=1)
    candidate_norm = F.normalize(candidates, dim=2)
    logits = torch.bmm(
        anchor_norm.unsqueeze(1), candidate_norm.transpose(1, 2)
    ).squeeze(1) / temperature
    return F.softmax(logits, dim=1)


def gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Create a 2-D Gaussian window for SSIM computation.

    Returns:
        A (channels, 1, window_size, window_size) tensor on ``device``.
    """
    values = torch.tensor(
        [exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
         for x in range(window_size)],
        dtype=torch.float32,
    )
    values = values / values.sum()
    window_2d = values.outer(values).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channels, 1, window_size, window_size).contiguous().to(device)


class SsimCalculator:
    """Compute masked SSIM for batched tensors with a cached Gaussian window.

    Args:
        window_size: Size of the Gaussian window.
        sigma: Standard deviation of the Gaussian.
        channels: Number of channels of the compared tensors.
        device: Device on which the window is allocated.
    """

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        channels: int = 4,
        device: torch.device | str = "cpu",
    ) -> None:
        self.window_size = window_size
        self.sigma = sigma
        self.channels = channels
        self.device = device
        self._window: torch.Tensor | None = None

    def _get_window(self) -> torch.Tensor:
        if self._window is None or self._window.device != torch.device(self.device):
            self._window = gaussian_window(
                self.window_size, self.sigma, self.channels, self.device
            )
        return self._window

    @torch.no_grad()
    def __call__(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        batch_average: bool = True,
    ) -> torch.Tensor:
        """Compute SSIM between ``prediction`` and ``target``.

        Args:
            prediction: (B, C, H, W) predicted latents/images.
            target: (B, C, H, W) reference latents/images.
            mask: Optional (B, 1, H, W) or (B, H, W) foreground weights.
            batch_average: If True return one scalar averaged over the batch,
                otherwise return one SSIM value per sample.

        Returns:
            Scalar tensor when ``batch_average`` is True, else (B,) tensor.
        """
        batch_size, channels, height, width = prediction.shape
        window = self._get_window()

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            if mask.shape[-2:] != (height, width):
                mask = F.interpolate(mask, size=(height, width), mode="nearest")
            weights = mask
        else:
            weights = torch.ones(batch_size, 1, height, width, device=prediction.device)

        c1, c2 = 0.01 ** 2, 0.03 ** 2
        pad = self.window_size // 2

        mu_pred = F.conv2d(prediction, window, padding=pad, groups=channels)
        mu_target = F.conv2d(target, window, padding=pad, groups=channels)
        mu_pred_sq, mu_target_sq, mu_product = mu_pred.pow(2), mu_target.pow(2), mu_pred * mu_target

        sigma_pred_sq = F.conv2d(prediction * prediction, window, padding=pad, groups=channels) - mu_pred_sq
        sigma_target_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_target_sq
        sigma_product = F.conv2d(prediction * target, window, padding=pad, groups=channels) - mu_product

        ssim_map = (
            (2 * mu_product + c1) * (2 * sigma_product + c2)
            / ((mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2))
        )
        ssim_single = ssim_map.mean(dim=1, keepdim=True).view(batch_size, -1)
        weights_flat = weights.view(batch_size, -1)
        per_sample = (ssim_single * weights_flat).sum(dim=1) / (weights_flat.sum(dim=1) + 1e-8)
        return per_sample.mean() if batch_average else per_sample


def compute_ssim_difference_heatmap(
    image: np.ndarray,
    reconstruction: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build a JET heatmap of the SSIM difference between two grayscale images.

    Args:
        image: uint8 (H, W) original image.
        reconstruction: uint8 (H, W) reconstructed image.
        mask: Optional binary mask; masked-out pixels are painted white.

    Returns:
        uint8 (H, W, 3) BGR heatmap.
    """
    _, difference = ssim(image, reconstruction, full=True, win_size=17, data_range=255)
    difference = (1.0 - difference) * 255.0
    heatmap = cv2.applyColorMap(difference.astype(np.uint8), cv2.COLORMAP_JET)
    if mask is not None:
        resized_mask = cv2.resize(
            mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        heatmap[resized_mask == 0] = (255, 255, 255)
    return heatmap
