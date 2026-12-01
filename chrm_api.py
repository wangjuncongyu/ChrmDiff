"""Public inference API for ChrmDiff.

This module is the single entry point for every model interface:

* generation:       :meth:`ChrmAPI.synthesize_from_mask`,
                    :meth:`ChrmAPI.synthesize_from_image`,
                    :meth:`ChrmAPI.synthesize_from_file`
* classification:   :meth:`ChrmAPI.classify` with cosine / MSE / SSIM metrics,
                    optionally refined by whole-karyotype Hungarian assignment;
                    :meth:`ChrmAPI.classify_by_prototype` for fast
                    nearest-prototype classification with EMA class means
* anomaly detection: :meth:`ChrmAPI.detect_anomaly` (denoising based) and
                    :meth:`ChrmAPI.detect_anomaly_by_prototype`
                    (embedding distance based)

All methods accept either single samples or batches (numpy arrays, tensors or
Python lists) and return numpy arrays on CPU. The class can be built either
from released checkpoints or around a live training model via
:meth:`ChrmAPI.from_model`.
"""

from __future__ import annotations

import warnings

# Suppress third-party warnings before any model / checkpoint code runs.
warnings.filterwarnings("ignore")

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from models.chrm_diff import ChrmDiff
from utils import (
    compute_ssim_difference_heatmap,
    ensure_batched,
    grouped_cosine_similarity,
    interpolate_to_size,
    load_chromosome_image,
    preprocess_data,
    revert_to_grayscale,
    SsimCalculator,
)

NUM_CLASSES = 24  # candidate class indices 1..24 (index 0 is unused)

# ----------------------------------------------------------------------
# Karyotype-level assignment helpers
# ----------------------------------------------------------------------
# A whole karyotype contains roughly 46 chromosomes. Per-image argmax
# classification may violate the biological copy-number constraint (two
# copies per autosome plus XX or XY). The helpers below apply the Hungarian
# algorithm to obtain the globally optimal, constraint-satisfying assignment.
#
# Class index convention (0-based, aligned with the columns of ``scores``):
#     0..21 -> chr1..chr22,  22 -> X,  23 -> Y
# Public predictions stay 1-based, so a final ``+1`` is applied by the API.

_NUM_KARYOTYPE_CLASSES = 24
_NUM_AUTOSOMES = 22
_KARYOTYPE_CLASS_NAMES = [str(i) for i in range(1, 23)] + ["X", "Y"]


# ----------------------------------------------------------------------
# Prototype helpers
# ----------------------------------------------------------------------
# The EMA class prototypes saved during training (``<checkpoint>.ema.pt``)
# live in the same embedding space as ``model.proj_256(clean_latent * fg)``.
# Prototype-based classification therefore needs only the frozen VAE and the
# projection head - no diffusion pass - which makes it much faster than
# :meth:`ChrmAPI.classify`.
#
# Row convention: the prototype matrix mirrors the 25-entry class embedding
# table, so prototype row ``i`` IS class ``i`` (classes 1..24; row 0 is
# reserved and stays empty). No offset is applied between rows and labels.
# NOTE: this differs from the (B, 24) score columns of :meth:`ChrmAPI.classify`,
# whose column ``j`` is produced by ``arange(1, 25)`` and therefore means
# class ``j + 1``.

def load_prototypes(path: str, device: str | None = None) -> torch.Tensor:
    """Load a prototype matrix saved by training.

    Args:
        path: Either an EMA sidecar file (a dict with a ``prototypes`` key,
            as written by ``train.ClassMeanEMA.state_dict``) or a file
            containing a bare 2-D tensor.
        device: Target device; defaults to CPU.

    Returns:
        A ``(num_classes, D)`` float tensor.

    Raises:
        KeyError / ValueError: When the file lacks usable prototype data.
    """
    payload = torch.load(path, map_location=device or "cpu")
    if isinstance(payload, dict):
        prototypes = payload.get("prototypes")
        if prototypes is None:
            raise KeyError(f"'{path}' does not contain a 'prototypes' entry.")
    else:
        prototypes = payload
    if not isinstance(prototypes, torch.Tensor) or prototypes.dim() != 2:
        raise ValueError(f"'{path}' does not contain a 2-D prototype matrix.")
    return prototypes.float()


def prototype_similarity(
    embedding: torch.Tensor,
    prototypes: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Cosine similarity logits between embeddings and prototypes.

    All-zero (never updated) prototype rows are pushed to ``-inf`` so they
    can never win an argmax or contribute probability mass.

    Args:
        embedding: ``(B, D)`` (higher-rank inputs are flattened).
        prototypes: ``(num_classes, D)`` matrix; row ``i`` is class ``i``.
        temperature: Divisor applied to the cosine similarity.

    Returns:
        A ``(B, num_classes)`` float tensor.

    Raises:
        ValueError: When no prototype row has been initialized.
    """
    embedding = embedding.flatten(1) if embedding.dim() > 2 else embedding
    prototypes = prototypes.to(embedding.device).float()
    unused = prototypes.abs().sum(dim=1) == 0
    if unused.all():
        raise ValueError("All prototype rows are empty; nothing to compare against.")

    logits = F.normalize(embedding, dim=1) @ F.normalize(prototypes, dim=1).t()
    logits = logits / temperature
    if unused.any():
        logits[:, unused] = float("-inf")
    return logits


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute a numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _make_karyotype_slots(sex: str) -> np.ndarray:
    """Return the 46 slot class indices for an XX or XY karyotype."""
    slots: list[int] = []
    for class_idx in range(_NUM_AUTOSOMES):
        slots.extend([class_idx, class_idx])
    if sex == "XX":
        slots.extend([22, 22])
    else:  # XY
        slots.extend([22, 23])
    return np.asarray(slots, dtype=np.int64)


def _build_karyotype_string(
    total_count: int,
    sex: str,
    class_counts: dict[int, int],
    extra_counts: dict[int, int],
    missing: Sequence[int],
) -> str:
    """Build an ISCN-style karyotype string from the assignment counts."""
    abnormalities: list[str] = []

    for class_idx in range(_NUM_AUTOSOMES):
        assigned = class_counts.get(class_idx, 0)
        extra = extra_counts.get(class_idx, 0)
        total = assigned + extra
        if total > 2:
            abnormalities.append(f"+{class_idx + 1}")
        elif total == 0 or (total == 1 and class_idx in missing):
            abnormalities.append(f"-{class_idx + 1}")

    x_count = class_counts.get(22, 0) + extra_counts.get(22, 0)
    x_expected = 2 if sex == "XX" else 1
    if x_count > x_expected:
        abnormalities.append("+X")
    elif x_count < x_expected:
        abnormalities.append("-X")

    y_count = class_counts.get(23, 0) + extra_counts.get(23, 0)
    y_expected = 0 if sex == "XX" else 1
    if y_count > y_expected:
        abnormalities.append("+Y")
    elif y_count < y_expected and y_expected > 0:
        abnormalities.append("-Y")

    suffix = f',{",".join(abnormalities)}' if abnormalities else ""
    return f"{total_count},{sex}{suffix}"


def _assign_karyotype_hungarian(
    probabilities: np.ndarray,
    sex: str | None = None,
    is_logits: bool = False,
) -> dict:
    """Assign chromosomes to karyotype slots under copy-number constraints.

    A ``(N, 24)`` probability matrix is matched against 46 slots (two per
    autosome plus the sex chromosomes) with ``linear_sum_assignment`` using
    ``cost = -log(probability)``. When ``sex`` is ``None`` both XX and XY are
    evaluated and the configuration with the larger total log-probability is
    kept. Chromosomes beyond the 46 slots (e.g. segmentation artifacts) are
    assigned by their own maximum probability and flagged as extras.

    Args:
        probabilities: ``(N, 24)`` array; columns 0..21 = chr1..22, 22 = X,
            23 = Y. A 1-D input is treated as a single chromosome.
        sex: ``"XX"``, ``"XY"`` or ``None`` for automatic selection.
        is_logits: Apply softmax first when True.

    Returns:
        Dictionary with ``assignments``, ``extra_assignments``, ``missing``,
        ``sex``, ``total_log_prob``, ``karyotype``, ``class_counts``,
        ``extra_counts``, ``total_counts`` and ``per_chrom`` entries.
    """
    # Imported lazily so plain per-image classification has no SciPy
    # dependency at import time.
    from scipy.optimize import linear_sum_assignment

    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim == 1:
        probs = probs.reshape(1, -1)
    if probs.ndim != 2 or probs.shape[1] != _NUM_KARYOTYPE_CLASSES:
        raise ValueError(
            f"Expected probabilities of shape (N, {_NUM_KARYOTYPE_CLASSES}), "
            f"got {probs.shape}."
        )
    if is_logits:
        probs = _stable_softmax(probs)

    # Numerical safety: avoid zero probabilities before taking logarithms.
    probs = np.clip(probs, 1e-10, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    n_chromosomes = probs.shape[0]
    candidates = ("XX", "XY") if sex is None else (sex,)
    if candidates[0] not in ("XX", "XY"):
        raise ValueError("sex must be 'XX', 'XY' or None.")

    best_result: dict | None = None

    for candidate_sex in candidates:
        slots = _make_karyotype_slots(candidate_sex)
        slot_count = len(slots)
        cost = -np.log(probs[:, slots] + 1e-10)

        row_indices, slot_indices = linear_sum_assignment(cost)

        assignments: list[tuple[int, int, float]] = []
        assigned_mask = np.zeros(n_chromosomes, dtype=bool)
        total_log_prob = 0.0
        for row, slot in zip(row_indices, slot_indices):
            class_idx = int(slots[slot])
            probability = float(probs[row, class_idx])
            assignments.append((int(row), class_idx, probability))
            assigned_mask[row] = True
            total_log_prob += float(np.log(probability + 1e-10))

        # More chromosomes than slots: leftovers take their own argmax.
        extra_assignments: list[tuple[int, int, float]] = []
        for row in range(n_chromosomes):
            if not assigned_mask[row]:
                class_idx = int(np.argmax(probs[row]))
                extra_assignments.append((row, class_idx, float(probs[row, class_idx])))

        filled_slots = set(slot_indices.tolist())
        missing = sorted(
            int(slots[slot])
            for slot in range(slot_count)
            if slot not in filled_slots
        )

        result = {
            "assignments": assignments,
            "extra_assignments": extra_assignments,
            "missing": missing,
            "total_log_prob": total_log_prob,
            "sex": candidate_sex,
        }
        if best_result is None or total_log_prob > best_result["total_log_prob"]:
            best_result = result

    assert best_result is not None
    best_result["assignments"].sort(key=lambda item: item[1])
    best_result["extra_assignments"].sort(key=lambda item: item[1])

    class_counts: dict[int, int] = {}
    extra_counts: dict[int, int] = {}
    for _, class_idx, _ in best_result["assignments"]:
        class_counts[class_idx] = class_counts.get(class_idx, 0) + 1
    for _, class_idx, _ in best_result["extra_assignments"]:
        extra_counts[class_idx] = extra_counts.get(class_idx, 0) + 1
    total_counts = {
        class_idx: class_counts.get(class_idx, 0) + extra_counts.get(class_idx, 0)
        for class_idx in set(class_counts) | set(extra_counts)
    }
    best_result["class_counts"] = class_counts
    best_result["extra_counts"] = extra_counts
    best_result["total_counts"] = total_counts

    # One record per chromosome so callers can rewrite predictions in order.
    per_chrom: list[dict] = [dict() for _ in range(n_chromosomes)]
    for row, class_idx, probability in best_result["assignments"]:
        per_chrom[row] = {
            "assigned": True,
            "is_extra": False,
            "class": class_idx,
            "class_name": _KARYOTYPE_CLASS_NAMES[class_idx],
            "prob": probability,
        }
    for row, class_idx, probability in best_result["extra_assignments"]:
        per_chrom[row] = {
            "assigned": True,
            "is_extra": True,
            "class": class_idx,
            "class_name": _KARYOTYPE_CLASS_NAMES[class_idx],
            "prob": probability,
        }
    best_result["per_chrom"] = per_chrom

    best_result["karyotype"] = _build_karyotype_string(
        n_chromosomes,
        best_result["sex"],
        class_counts,
        extra_counts,
        best_result["missing"],
    )
    return best_result


class ChrmAPI:
    """High-level inference interface for the ChrmDiff model.

    The class exposes generation, classification (denoising-based and
    prototype-based) and anomaly detection (reconstruction-based and
    prototype-distance based). EMA class prototypes can be bound at
    construction time (``prototypes=...``) so the prototype interfaces can
    be called without passing them on every call; see the
    :meth:`__init__` arguments for details.
    """

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/chrm_diff/final.pth",
        img_size: int = 256,
        num_inference_steps: int = 3,
        device: str = "cpu",
        vae_checkpoint: str = "checkpoints/chrm_vae/final.pth",
        text_encoder_path: str = "checkpoints/biobert_v1.1",
        model: ChrmDiff | None = None,
        prototypes: str | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Build the API.

        Args:
            checkpoint_path: ChrmDiff checkpoint to load when ``model`` is not
                given.
            img_size: Input resolution; must be 256.
            num_inference_steps: DDIM steps for generation / denoising APIs.
            device: Torch device string.
            vae_checkpoint: Path or id of the frozen VAE.
            text_encoder_path: Path or id of the BioBERT text encoder.
            model: Optional pre-built :class:`~models.chrm_diff.ChrmDiff` instance
                (used during training). When given, no checkpoint is loaded.
            prototypes: Optional EMA class prototypes to bind to the instance:
                a path to an ``.ema.pt`` sidecar / tensor file, or a
                ``(num_classes, D)`` matrix. When set,
                :meth:`classify_by_prototype` and
                :meth:`detect_anomaly_by_prototype` can be called without
                passing prototypes; they can still be overridden per call.
        """

        if img_size != 256:
            raise ValueError("The released model only supports 256x256 inputs.")

        self.device = device
        self.img_size = img_size
        self.num_inference_steps = num_inference_steps
        # populated by classify() when is_whole_karyotype=True
        self.last_karyotype_result: dict | None = None
        self.prototypes: torch.Tensor | None = None

        if model is not None:
            self.model = model
            self.load_success = True
        else:
            self.model = ChrmDiff(
                img_size=img_size,
                vae_channels=4,
                vae_stride=8,
                vae_checkpoint=vae_checkpoint,
                text_encoder_path=text_encoder_path,
                # 25 = classes 1..24 plus the reserved index 0 (same as
                # train.py); inference always passes labels 1..24.
                num_classes=25,
                num_train_timesteps=1000,
                device=device,
            )
            self.load_success = self.model.load_pretrained(checkpoint_path)
            self.model.to(device)

        if self.load_success:
            self.model.eval()
            self._reset_scheduler()

        if prototypes is not None:
            self.set_prototypes(prototypes)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_model(
        cls,
        model: ChrmDiff,
        num_inference_steps: int = 10,
        img_size: int = 256,
        device: str | None = None,
        prototypes: str | np.ndarray | torch.Tensor | None = None,
    ) -> "ChrmAPI":
        """Build an API around an existing model (e.g. during training)."""
        return cls(
            model=model,
            img_size=img_size,
            num_inference_steps=num_inference_steps,
            device=device or str(next(model.parameters()).device),
            prototypes=prototypes,
        )

    def set_prototypes(self, prototypes: str | np.ndarray | torch.Tensor) -> None:
        """Bind EMA class prototypes to this instance.

        Args:
            prototypes: Path to an ``.ema.pt`` sidecar / tensor file, or a
                ``(num_classes, D)`` matrix. Row ``i`` is class ``i``.
        """
        self.prototypes = self._prepare_prototypes(prototypes)

    def _require_prototypes(self, prototypes) -> torch.Tensor:
        """Resolve prototypes from the argument or the instance default."""
        if prototypes is None:
            if self.prototypes is None:
                raise RuntimeError(
                    "No prototypes available. Pass 'prototypes' or bind them "
                    "at construction (ChrmAPI(..., prototypes=...)) or via "
                    "set_prototypes()."
                )
            return self.prototypes
        return self._prepare_prototypes(prototypes)

    def _reset_scheduler(self) -> None:
        """Configure the DDIM scheduler for the requested step count."""
        self.model.scheduler.set_timesteps(self.num_inference_steps, device=self.device)

    def _require_model(self) -> None:
        if not self.load_success:
            raise RuntimeError("ChrmDiff model is not ready: checkpoint loading failed.")

    @staticmethod
    def _normalize_texts(texts: str | Sequence[str], batch_size: int) -> list[str]:
        """Return exactly ``batch_size`` text prompts."""
        if isinstance(texts, str):
            return [texts] * batch_size
        texts = list(texts)
        if len(texts) == 1 and batch_size > 1:
            return texts * batch_size
        if len(texts) != batch_size:
            raise ValueError("Number of text prompts must match the batch size.")
        return texts

    # ------------------------------------------------------------------
    # Shared inference primitives
    # ------------------------------------------------------------------

    def _prepare_condition(
        self, labels: torch.Tensor, texts: Sequence[str]
    ) -> torch.Tensor:
        """Concatenate class and text embeddings into (B, 2, 768)."""
        label_condition = self.model.class_embed(labels).unsqueeze(1).to(self.device)
        text_condition = self.model.txt_embed(texts).unsqueeze(1).to(self.device)
        return torch.concat([label_condition, text_condition], dim=1)

    def _foreground_weight(
        self, mask: torch.Tensor, latent_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Interpolate the mask to latent resolution and apply sqrt weighting."""
        mask_latent = interpolate_to_size(mask, (latent_shape[-2], latent_shape[-1]))
        return mask_latent.clamp(0, 1) ** 0.5

    @torch.no_grad()
    def _denoise(
        self,
        sample: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Run the ControlNet + UNet DDIM denoising loop.

        Args:
            sample: (B, C, H_lat, W_lat) starting latent (noise or noised image).
            condition: (B, 2, 768) cross-attention condition.
            mask: (B, 1, H, W) foreground mask for ControlNet.
            labels: (B,) class indices for the UNet class embedding.

        Returns:
            Denoised latent of the same shape as ``sample``.
        """
        batch_size = sample.shape[0]
        for timestep in self.model.scheduler.timesteps:
            timestep_batch = timestep.repeat(batch_size).to(self.device)
            control = self.model.controlnet(
                sample=sample,
                timestep=timestep_batch,
                encoder_hidden_states=condition,
                controlnet_cond=mask,
                return_dict=True,
            )
            output = self.model.unet(
                sample,
                timestep_batch,
                encoder_hidden_states=condition,
                class_labels=labels,
                down_block_additional_residuals=control.down_block_res_samples,
                mid_block_additional_residual=control.mid_block_res_sample,
            )
            sample = self.model.scheduler.step(output.sample, timestep, sample).prev_sample
        return sample

    def _noisy_latent(
        self, image: torch.Tensor, seeds: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode an image and add noise at the first inference timestep.

        Args:
            image: (B, C, H, W) images in [-1, 1].
            seeds: Optional one seed per image. When given, each image's noise
                is drawn from its own seeded generator, so the same image and
                label always produce the same anomaly score (reproducible
                across runs). When ``None`` the noise is fresh every call.
        """
        original_latent = self.model.encode_latent(image)
        if seeds is None:
            noise = torch.randn_like(original_latent)
        else:
            if len(seeds) != original_latent.shape[0]:
                raise ValueError(f"Expected {original_latent.shape[0]} seeds, "
                                 f"got {len(seeds)}.")
            noise = torch.stack([
                torch.randn(original_latent[i].shape,
                            generator=torch.Generator(device=self.device)
                            .manual_seed(int(seed) & 0x7FFFFFFF),
                            device=self.device,
                            dtype=original_latent.dtype)
                for i, seed in enumerate(seeds)
            ])
        first_timestep = self.model.scheduler.timesteps[0]
        noisy_latent = self.model.scheduler.add_noise(original_latent, noise, first_timestep)
        return original_latent, noisy_latent

    @staticmethod
    def _latents_to_uint8(latent: torch.Tensor) -> np.ndarray:
        """Decode-free latent/image conversion helper kept for reuse."""
        image = latent.clamp(-1, 1)
        image = (image + 1.0) / 2.0
        return (image * 255.0).clamp(0, 255).to(torch.uint8)

    @staticmethod
    def _decode_to_uint8(decoded: torch.Tensor) -> np.ndarray:
        """Convert decoded [-1, 1] images into uint8 (B, H, W, 1) arrays."""
        image = ChrmAPI._latents_to_uint8(decoded)
        return image.permute(0, 2, 3, 1).cpu().numpy()

    @torch.no_grad()
    def _generate(
        self,
        mask: torch.Tensor,
        labels: torch.Tensor,
        texts: Sequence[str],
        image: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Core generation routine shared by mask- and image-conditioned modes."""
        self._require_model()
        self.model.eval()
        self._reset_scheduler()

        batch_size = mask.shape[0]
        if image is None:
            starting_latent = torch.randn(
                batch_size,
                self.model.vae_channels,
                self.img_size // self.model.vae_stride,
                self.img_size // self.model.vae_stride,
                device=self.device,
            )
        else:
            _, starting_latent = self._noisy_latent(image)

        condition = self._prepare_condition(labels, texts)
        denoised = self._denoise(starting_latent, condition, mask, labels)
        return self._decode_to_uint8(self.model.decode_latent(denoised).clamp(-1, 1))

    # ------------------------------------------------------------------
    # Generation interfaces
    # ------------------------------------------------------------------

    @torch.no_grad()
    def synthesize_from_mask(
        self, mask, labels, texts: str | Sequence[str] = "normal"
    ) -> np.ndarray:
        """Generate chromosome images from foreground masks.

        Args:
            mask: Single (H, W) mask or batch of masks.
            labels: Single class index or batch of indices.
            texts: Text prompt(s); one string is broadcast to the batch.

        Returns:
            uint8 numpy array of shape (B, H, W, 1).
        """
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        label_tensor = ensure_batched(labels, num_core_dims=1).to(self.device).long()
        texts = self._normalize_texts(texts, mask_tensor.shape[0])
        return self._generate(mask_tensor, label_tensor, texts)

    @torch.no_grad()
    def synthesize_from_image(
        self, images, mask, labels, texts: str | Sequence[str] = "normal"
    ) -> np.ndarray:
        """Generate images conditioned on an input image plus its mask (img2img)."""
        image_tensor = ensure_batched(images, num_core_dims=2).to(self.device).float()
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        label_tensor = ensure_batched(labels, num_core_dims=1).to(self.device).long()
        texts = self._normalize_texts(texts, image_tensor.shape[0])
        return self._generate(mask_tensor, label_tensor, texts, image=image_tensor)

    @torch.no_grad()
    def synthesize_from_file(
        self,
        image_path: str,
        labels: int | None = None,
        texts: str | Sequence[str] = "normal",
        use_mask_prompt: bool = True,
    ) -> np.ndarray:
        """Load an image from disk and generate a corresponding chromosome image.

        Args:
            image_path: Path to the source image.
            labels: Class index; parsed from the filename when omitted.
            texts: Text prompt(s).
            use_mask_prompt: Use mask-only generation when True, otherwise
                use image-conditioned generation.
        """
        image, mask, file_label = load_chromosome_image(image_path)
        image, mask = preprocess_data(image, mask, (self.img_size, self.img_size))
        label = file_label if labels is None else labels
        if use_mask_prompt:
            return self.synthesize_from_mask(mask, label, texts)
        return self.synthesize_from_image(image, mask, label, texts)

    # ------------------------------------------------------------------
    # Classification interfaces
    # ------------------------------------------------------------------

    @torch.no_grad()
    def classify(
        self,
        images,
        mask,
        texts: str | Sequence[str] = "normal",
        metric: str = "cosine",
        is_whole_karyotype: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Classify chromosomes by comparing them with 24 class conditions.

        Every image is denoised once per candidate class (1..24) using a shared
        noisy latent. The resulting prediction is scored against the input:

        * ``"cosine"`` - grouped cosine similarity of 256-d projections
        * ``"mse"``    - negative latent MSE in the masked foreground
        * ``"ssim"``   - SSIM between decoded predictions and input images

        Args:
            images: Single image or batch in [-1, 1].
            mask: Foreground mask, single or batch.
            texts: Text prompt(s).
            metric: One of ``"cosine"``, ``"mse"`` or ``"ssim"``.
            is_whole_karyotype: When True, the batch is treated as one
                complete karyotype and the per-image predictions are refined
                by the Hungarian assignment under copy-number constraints.
                The detailed assignment is stored in
                :attr:`last_karyotype_result`.

        Returns:
            A tuple ``(predictions, scores)``. ``predictions`` is an int array
            of labels in 1..24 (constraint-refined when enabled) and ``scores``
            is an (B, 24) float array of per-class probabilities.
        """
        self._require_model()
        self.model.eval()
        self._reset_scheduler()

        image_tensor = ensure_batched(images, num_core_dims=2).to(self.device).float()
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        batch_size = image_tensor.shape[0]
        texts = self._normalize_texts(texts, batch_size)

        original_latent, noisy_latent = self._noisy_latent(image_tensor)

        # Replicate each sample for all 24 candidate classes.
        noisy_repeated = noisy_latent.repeat_interleave(NUM_CLASSES, dim=0)
        mask_repeated = mask_tensor.repeat_interleave(NUM_CLASSES, dim=0)
        # Condition labels must be 1..24: the class embedding table has 25
        # entries (index 0 reserved) but index 0 is never a valid class.
        class_labels = torch.arange(1, NUM_CLASSES + 1, device=self.device).repeat(batch_size)
        texts_repeated = [text for text in texts for _ in range(NUM_CLASSES)]

        condition = self._prepare_condition(class_labels, texts_repeated)
        denoised = self._denoise(noisy_repeated, condition, mask_repeated, class_labels)

        foreground = self._foreground_weight(mask_tensor, original_latent.shape)
        foreground_repeated = foreground.repeat_interleave(NUM_CLASSES, dim=0)

        if metric == "cosine":
            original_projection = self.model.proj_256(original_latent * foreground)
            predicted_projection = self.model.proj_256(denoised * foreground_repeated)
            scores = grouped_cosine_similarity(
                original_projection, predicted_projection, num_groups=NUM_CLASSES
            )
        elif metric == "mse":
            predicted = denoised * foreground_repeated
            original = (original_latent * foreground).repeat_interleave(NUM_CLASSES, dim=0)
            mse = ((predicted - original) ** 2).mean(dim=(1, 2, 3)).view(batch_size, NUM_CLASSES)
            scores = F.softmax(-mse, dim=1)
        elif metric == "ssim":
            reconstruction = self.model.decode_latent(denoised).clamp(-1, 1)
            originals = image_tensor.repeat_interleave(NUM_CLASSES, dim=0)
            calculator = SsimCalculator(
                window_size=7, channels=reconstruction.shape[1], device=self.device
            )
            ssim_scores = calculator(reconstruction, originals, batch_average=False)
            scores = F.softmax(ssim_scores.view(batch_size, NUM_CLASSES), dim=1)
        else:
            raise ValueError(f"Unsupported metric '{metric}'. Use cosine, mse or ssim.")

        scores_array = scores.cpu().numpy()
        predictions = scores.argmax(dim=-1).cpu().numpy() + 1

        if is_whole_karyotype:
            # Score columns 0..23 follow the same 0-based class convention as
            # the karyotype allocator (chr1..22, X, Y), so they can be passed
            # directly. Public labels are 1-based, hence the final ``+1``.
            karyotype_result = _assign_karyotype_hungarian(scores_array)
            for row, info in enumerate(karyotype_result["per_chrom"]):
                predictions[row] = info["class"] + 1
            self.last_karyotype_result = karyotype_result

        return predictions, scores_array

    @torch.no_grad()
    def classify_from_file(
        self,
        image_path: str,
        texts: str | Sequence[str] = "normal",
        metric: str = "cosine",
        is_whole_karyotype: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load an image from disk and classify it."""
        image, mask, _ = load_chromosome_image(image_path)
        image, mask = preprocess_data(image, mask, (self.img_size, self.img_size))
        return self.classify(
            image, mask, texts=texts, metric=metric,
            is_whole_karyotype=is_whole_karyotype,
        )

    # ------------------------------------------------------------------
    # Anomaly detection interface
    # ------------------------------------------------------------------

    @torch.no_grad()
    def detect_anomaly(
        self,
        images,
        mask,
        labels,
        return_diff_map: bool = True,
        seeds: Sequence[int] | None = None,
    ):
        """Zero-shot anomaly detection from reconstruction similarity.

        A chromosome conditioned on its own class label is denoised; a cosine
        similarity between the input and predicted latents gives a normality
        confidence (higher means more normal).

        Args:
            images: Single image or batch in [-1, 1].
            mask: Foreground mask, single or batch.
            labels: Class index or batch of indices for the conditioning.
            return_diff_map: Also return SSIM difference heatmaps.
            seeds: Optional one seed per image for the noise added at the
                first denoising timestep; makes scores reproducible per image.

        Returns:
            ``confidences`` (B,) float array, and when ``return_diff_map`` is
            True a (B, H, W, 3) uint8 heatmap array as a second element.
        """
        self._require_model()
        self.model.eval()
        self._reset_scheduler()

        image_tensor = ensure_batched(images, num_core_dims=2).to(self.device).float()
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        label_tensor = ensure_batched(labels, num_core_dims=1).to(self.device).long()
        batch_size = image_tensor.shape[0]
        texts = self._normalize_texts("normal", batch_size)

        original_latent, noisy_latent = self._noisy_latent(image_tensor, seeds)
        condition = self._prepare_condition(label_tensor, texts)
        denoised = self._denoise(noisy_latent, condition, mask_tensor, label_tensor)

        foreground = self._foreground_weight(mask_tensor, original_latent.shape)
        original_projection = self.model.proj_256(original_latent * foreground)
        predicted_projection = self.model.proj_256(denoised * foreground)
        normalized_original = F.normalize(original_projection, dim=1)
        normalized_predicted = F.normalize(predicted_projection, dim=1)
        logits = (normalized_original * normalized_predicted).sum(dim=1) / 0.07
        confidences = torch.sigmoid(logits).cpu().numpy()

        if not return_diff_map:
            return confidences

        reconstruction = self.model.decode_latent(denoised).clamp(-1, 1)
        # revert_to_grayscale keeps the channel axis; drop it -> (B, H, W).
        original_image = revert_to_grayscale(image_tensor)[:, 0, ...]
        reconstructed_image = revert_to_grayscale(reconstruction)[:, 0, ...]
        mask_numpy = mask_tensor.detach().cpu().numpy()[:, 0, ...]

        heatmaps = [
            compute_ssim_difference_heatmap(original_image[i], reconstructed_image[i], mask_numpy[i])
            for i in range(batch_size)
        ]
        return confidences, np.stack(heatmaps, axis=0)

    # ------------------------------------------------------------------
    # Prototype-based interfaces
    # ------------------------------------------------------------------

    def _prepare_prototypes(self, prototypes) -> torch.Tensor:
        """Accept a path, array or tensor and return a device tensor."""
        if isinstance(prototypes, (str, bytes)) or hasattr(prototypes, "__fspath__"):
            return load_prototypes(prototypes, self.device)
        prototypes = torch.as_tensor(prototypes, device=self.device).float()
        if prototypes.dim() != 2:
            raise ValueError("prototypes must be a 2-D (num_classes, D) matrix.")
        # Strict convention check: the matrix mirrors the 25-entry class
        # embedding table (row 0 reserved, classes 1..24), exactly as saved
        # by train.ClassMeanEMA.
        if prototypes.shape[0] != NUM_CLASSES + 1:
            raise ValueError(
                f"Prototype matrix must have {NUM_CLASSES + 1} rows (row 0 "
                f"reserved, classes 1..{NUM_CLASSES}); got "
                f"{prototypes.shape[0]}. Check the prototype file."
            )
        if prototypes[0].abs().sum() > 0:
            print(
                "[WARNING] Prototype row 0 is non-zero, but row 0 is "
                "reserved for the unused class index (classes are 1..24). "
                "Check how the prototype file was produced."
            )
        return prototypes

    @torch.no_grad()
    def _embed_images(self, image_tensor: torch.Tensor, mask_tensor: torch.Tensor) -> torch.Tensor:
        """Project images into the EMA embedding space.

        Mirrors the training-time anchor path exactly: frozen VAE latent
        multiplied by the sqrt foreground weight, then ``proj_256``.
        """
        latent = self.model.encode_latent(image_tensor)
        foreground = self._foreground_weight(mask_tensor, latent.shape)
        return self.model.proj_256(latent * foreground)

    @torch.no_grad()
    def embed_images(self, images, mask) -> torch.Tensor:
        """Embed images in the EMA prototype space (public API).

        Accepts single samples or batches and returns ``(B, 256)`` features
        computed with the frozen ChrmVAE + ``proj_256`` path. Prototype
        building tools must use exactly this embedding so the resulting
        prototypes live in the same space as :meth:`classify_by_prototype`.
        """
        self._require_model()
        self.model.eval()
        image_tensor = ensure_batched(images, num_core_dims=2).to(self.device).float()
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        return self._embed_images(image_tensor, mask_tensor)

    @torch.no_grad()
    def classify_by_prototype(
        self,
        images,
        mask,
        prototypes=None,
        temperature: float = 0.07,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Nearest-prototype classification with EMA class means.

        Images are embedded through the frozen VAE + ``proj_256`` path (the
        same space the prototypes were built in) and scored against every
        prototype by cosine similarity. No diffusion pass is required, so
        this is far cheaper than :meth:`classify`.

        Args:
            images: Single image or batch in [-1, 1].
            mask: Foreground mask, single or batch.
            prototypes: ``(num_classes, D)`` matrix, or a path to an
                ``.ema.pt`` sidecar / tensor file. Row ``i`` is class ``i``.
                Defaults to the prototypes bound to the instance
                (``ChrmAPI(..., prototypes=...)`` / :meth:`set_prototypes`).
            temperature: Softmax temperature over the cosine similarities.

        Returns:
            A tuple ``(predictions, scores)`` with ``predictions`` as int
            labels in 1..num_classes and ``scores`` as an (B, num_classes)
            probability array (unused prototype rows get probability 0).
        """
        self._require_model()
        self.model.eval()

        image_tensor = ensure_batched(images, num_core_dims=2).to(self.device).float()
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        prototype_matrix = self._require_prototypes(prototypes)

        embedding = self._embed_images(image_tensor, mask_tensor)
        logits = prototype_similarity(embedding, prototype_matrix, temperature)
        scores = F.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1).cpu().numpy()
        return predictions, scores.cpu().numpy()

    def classify_by_prototype_from_file(
        self,
        image_path: str,
        prototypes=None,
        temperature: float = 0.07,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load an image from disk and classify it against prototypes."""
        image, mask, _ = load_chromosome_image(image_path)
        image, mask = preprocess_data(image, mask, (self.img_size, self.img_size))
        return self.classify_by_prototype(image, mask, prototypes, temperature)

    @torch.no_grad()
    def detect_anomaly_by_prototype(
        self,
        images,
        mask,
        prototypes=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prototype-distance anomaly detection.

        The anomaly score is ``1 - max cosine similarity`` between the image
        embedding and all initialized prototypes: 0 means the image sits
        exactly on some class centroid, values approaching 2 mean it is far
        from every known class (e.g. structurally abnormal chromosomes).

        Args:
            images: Single image or batch in [-1, 1].
            mask: Foreground mask, single or batch.
            prototypes: ``(num_classes, D)`` matrix, or a path to an
                ``.ema.pt`` sidecar / tensor file. Defaults to the prototypes
                bound to the instance (``ChrmAPI(..., prototypes=...)`` /
                :meth:`set_prototypes`).

        Returns:
            A tuple ``(anomaly_scores, predictions, similarities)`` where
            ``anomaly_scores`` is a (B,) float array (higher = more
            anomalous), ``predictions`` holds the nearest class labels in
            1..num_classes and ``similarities`` is the (B, num_classes)
            cosine matrix (unused rows are ``-inf``).
        """
        self._require_model()
        self.model.eval()

        image_tensor = ensure_batched(images, num_core_dims=2).to(self.device).float()
        mask_tensor = ensure_batched(mask, num_core_dims=2).to(self.device).float()
        prototype_matrix = self._require_prototypes(prototypes)

        embedding = self._embed_images(image_tensor, mask_tensor)
        similarities = prototype_similarity(embedding, prototype_matrix, temperature=1.0)

        finite = torch.isfinite(similarities)
        best_similarity = similarities.masked_fill(~finite, -2.0).max(dim=1).values
        anomaly_scores = (1.0 - best_similarity).cpu().numpy()
        predictions = similarities.argmax(dim=1).cpu().numpy()
        return anomaly_scores, predictions, similarities.cpu().numpy()

    def detect_anomaly_by_prototype_from_file(
        self,
        image_path: str,
        prototypes=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load an image from disk and score it against prototypes."""
        image, mask, _ = load_chromosome_image(image_path)
        image, mask = preprocess_data(image, mask, (self.img_size, self.img_size))
        return self.detect_anomaly_by_prototype(image, mask, prototypes)


__all__ = ["ChrmAPI", "NUM_CLASSES", "load_prototypes", "prototype_similarity"]
