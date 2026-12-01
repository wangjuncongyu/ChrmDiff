"""Training entry point for ChrmDiff.

The script is organized into four layers:

1. :class:`TrainingConfig` - all hyper-parameters in one place.
2. Loss functions - reconstruction, class-aware contrastive and counterfactual
   hinge, plus their EMA counterparts anchored on per-class mean embeddings
   (:class:`ClassMeanEMA`).
3. :class:`UniqueSampleScheduler` - draws samples without replacement across
   epochs (no module-level global state).
4. :func:`train_one_epoch`, :func:`generate_preview_grid` and :func:`main` -
   the training loop, qualitative monitoring and CLI.

All inference used for previews goes through :class:`chrm_api.ChrmAPI`, so
this file contains no duplicated denoising logic.

Example:
    python train.py --img-roots data/train --output-dir checkpoints/chrm_diff
"""

from __future__ import annotations

import argparse
import glob
import os
import os.path as osp
import random
import sys
import warnings
from dataclasses import dataclass, field
from typing import Sequence

# Silence third-party warnings (torch, transformers, diffusers, PIL). This
# must run before the heavy libraries below are imported so that even their
# import-time notices are suppressed.
warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset

from chrm_api import ChrmAPI
from chrm_dataset import ChrmDataset
from models.chrm_diff import ChrmDiff
from utils import interpolate_to_size


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Hyper-parameters for ChrmDiff training."""

    # Data
    img_roots: list[str] = field(default_factory=lambda: ["data/train"])
    preview_mask_dir: str = "data/test_diff_masks"
    image_size: int = 256
    batch_size: int = 24
    num_workers: int = 8
    subset_size: int = 96000

    # Model
    vae_checkpoint: str = "checkpoints/chrm_vae/final.pth"
    text_encoder_path: str = "checkpoints/biobert_v1.1"
    checkpoint: str | None = "checkpoints/chrm_diff/final.pth"
    num_classes: int = 25
    num_train_timesteps: int = 1000

    # Optimization
    epochs: int = 1000
    learning_rate: float = 1e-5
    lr_step_size: int = 10
    lr_gamma: float = 0.98
    seed: int = 42

    # Loss weights
    foreground_gamma: float = 0.5
    foreground_scale: float = 400.0
    mse_weight: float = 5.0
    contrastive_temperature: float = 0.07
    num_counterfactual_labels: int = 6
    counterfactual_temperature: float = 0.2
    counterfactual_margin: float = -0.5

    # Exponential moving average of per-class mean embeddings. When
    # ``ema_alpha`` lies strictly inside (0, 1) the contrastive and
    # counterfactual losses use EMA class prototypes as anchors instead of
    # noisy within-batch samples. The degenerate values 0 and 1 disable EMA
    # (after an explicit confirmation prompt).
    ema_alpha: float = 0.99

    # Output
    output_dir: str = "checkpoints/chrm_diff"
    preview_dir: str = osp.join("run", "diff_generated_ims")
    preview_steps: int = 10
    preview_every: int = 1

    # Save the EMA prototype state next to every model checkpoint as a
    # ``<checkpoint>.ema.pt`` sidecar, so downstream inference can reuse the
    # class prototypes without re-computing them.
    save_ema_with_checkpoint: bool = True

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def weighted_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    foreground_weight: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error weighted per element by ``foreground_weight``."""
    return ((prediction - target) ** 2 * foreground_weight).mean()


def class_aware_contrastive_loss(
    latent: torch.Tensor,
    prediction: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Contrastive loss with self-matches as positives and other classes as negatives.

    For a batch of B samples, ``logits[i, j]`` is the similarity between
    ``latent[i]`` and ``prediction[j]``. Only the diagonal (i == j) is treated
    as positive; pairs with different labels act as negatives; pairs from the
    same class but different samples are masked out.

    Args:
        latent: (B, D) anchor features, flattened when needed.
        prediction: (B, D) predicted features.
        labels: (B,) integer class labels.
        temperature: Softmax temperature.

    Returns:
        Scalar cross-entropy loss on the diagonal positives.
    """
    latent = latent.flatten(1) if latent.dim() > 2 else latent
    prediction = prediction.flatten(1) if prediction.dim() > 2 else prediction
    latent = F.normalize(latent, dim=1)
    prediction = F.normalize(prediction, dim=1)

    batch_size = latent.size(0)
    device = latent.device
    logits = torch.matmul(latent, prediction.t()) / temperature

    same_class = labels.contiguous().view(-1, 1).eq(labels.t())
    valid_mask = ~(same_class & ~torch.eye(batch_size, dtype=torch.bool, device=device))

    masked_logits = logits.clone()
    masked_logits[~valid_mask] = -1e9
    targets = torch.arange(batch_size, device=device)
    return F.cross_entropy(masked_logits, targets)


def sample_counterfactual_labels(
    true_labels: torch.Tensor,
    num_classes: int = 24,
    num_counterfactuals: int = 5,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Sample counterfactual (wrong) labels, biased toward close classes.

    A smaller temperature concentrates samples near the true label; a larger
    temperature approaches uniform sampling.

    Args:
        true_labels: (B,) true class indices in [1, num_classes].
        num_classes: Highest candidate class index (24 by default).
        num_counterfactuals: Number of wrong labels per sample.
        temperature: Controls how sharply nearby classes are preferred.

    Returns:
        (B, num_counterfactuals) sampled incorrect labels.

    Raises:
        ValueError: If ``num_counterfactuals`` leaves no candidates.
    """
    batch_size = true_labels.size(0)
    device = true_labels.device
    if num_counterfactuals >= num_classes:
        raise ValueError(
            f"num_counterfactuals ({num_counterfactuals}) must be smaller than "
            f"num_classes ({num_classes})."
        )

    all_classes = torch.arange(1, num_classes + 1, device=device).unsqueeze(0).expand(batch_size, -1)
    distances = torch.abs(all_classes - true_labels.unsqueeze(1)).float()
    valid = distances > 0

    weights = (1.0 / (distances + 1e-6)) ** (1.0 / temperature)
    weights = weights * valid.float()
    weights = weights / weights.sum(dim=1, keepdim=True)

    indices = torch.multinomial(weights, num_samples=num_counterfactuals, replacement=False)
    return torch.gather(all_classes, 1, indices)


def counterfactual_hinge_loss(
    anchor: torch.Tensor,
    counterfactual: torch.Tensor,
    margin: float = 0.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Push the cosine similarity of anchor/counterfactual pairs below ``margin``.

    Args:
        anchor: (B, D) anchor features.
        counterfactual: (B, D) features from the counterfactual (wrong-label) pass.
        margin: Upper bound the similarity is pushed under.
        temperature: Divisor applied to the cosine similarity.
    """
    anchor = anchor.flatten(1) if anchor.dim() > 2 else anchor
    counterfactual = counterfactual.flatten(1) if counterfactual.dim() > 2 else counterfactual
    anchor = F.normalize(anchor, dim=1)
    counterfactual = F.normalize(counterfactual, dim=1)
    cosine = torch.sum(anchor * counterfactual, dim=1) / temperature
    return torch.clamp(cosine - margin / temperature, min=0.0).mean()


# ---------------------------------------------------------------------------
# EMA class prototypes
# ---------------------------------------------------------------------------

class ClassMeanEMA:
    """Exponential moving average of per-class mean embeddings.

    Within a batch the contrastive anchor for a sample is another noisy
    sample; averaging embeddings per class over time yields far more stable
    class prototypes. Prototypes are stored detached, one row per class, and
    are updated lazily: a class without a prototype yet is initialized with
    the first batch mean it sees and then smoothed as
    ``p <- alpha * p + (1 - alpha) * batch_mean``.
    """

    def __init__(self, num_classes: int, alpha: float) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly inside (0, 1).")
        self.num_classes = num_classes
        self.alpha = alpha
        self.prototypes: torch.Tensor | None = None  # (num_classes, D)

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Fold the current batch into the prototypes.

        Args:
            features: (B, D) embeddings (any orientation; flattened here).
            labels: (B,) integer class indices in ``[0, num_classes)``.
        """
        features = features.flatten(1) if features.dim() > 2 else features
        features = F.normalize(features.detach().float(), dim=1)
        labels = labels.detach().long()

        if self.prototypes is None:
            self.prototypes = torch.zeros(
                self.num_classes, features.size(1), device=features.device
            )
        elif self.prototypes.device != features.device:
            self.prototypes = self.prototypes.to(features.device)

        for class_id in labels.unique():
            mean = features[labels == class_id].mean(dim=0)
            prototype = self.prototypes[class_id]
            if prototype.abs().sum() == 0:  # not initialized yet
                self.prototypes[class_id] = mean
            else:
                self.prototypes[class_id] = (
                    self.alpha * prototype + (1.0 - self.alpha) * mean
                )

    def lookup(self, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch prototypes for the given labels.

        Returns:
            A pair ``(prototypes, valid)`` where ``prototypes`` is (B, D) and
            ``valid`` is a bool tensor marking classes that already have a
            prototype (samples of unseen classes are invalid).
        """
        if self.prototypes is None:
            raise RuntimeError("No prototypes stored yet; call update() first.")
        labels = labels.long()
        return self.prototypes[labels], self.prototypes.abs().sum(dim=1)[labels] > 0

    def state_dict(self) -> dict:
        """Return a picklable state for checkpointing."""
        return {
            "alpha": self.alpha,
            "prototypes": None if self.prototypes is None else self.prototypes.cpu(),
        }

    def load_state_dict(self, state: dict, device: str) -> None:
        """Restore prototypes saved by :meth:`state_dict`."""
        self.alpha = state["alpha"]
        if state["prototypes"] is not None:
            self.prototypes = state["prototypes"].to(device)


def ema_contrastive_loss(
    prediction_features: torch.Tensor,
    labels: torch.Tensor,
    ema: ClassMeanEMA,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Contrastive loss against EMA class prototypes.

    Each prediction feature should match the prototype of its own class and
    repel all other class prototypes. Samples whose class prototype has not
    been initialized yet are skipped (EMA warm-up).

    Args:
        prediction_features: (B, D) projected prediction features.
        labels: (B,) true class indices.
        ema: The prototype store (must be updated beforehand).
        temperature: Softmax temperature.

    Returns:
        Scalar loss; zero when no sample has a valid prototype yet.
    """
    features = F.normalize(
        prediction_features.flatten(1) if prediction_features.dim() > 2
        else prediction_features,
        dim=1,
    )
    prototypes, valid = ema.lookup(labels)
    if not valid.any():
        return features.new_zeros(())

    logits = features @ F.normalize(ema.prototypes, dim=1).t() / temperature
    unseen = ema.prototypes.abs().sum(dim=1) == 0  # classes never observed yet
    logits[:, unseen] = -1e9
    return F.cross_entropy(logits[valid], labels[valid])


def ema_counterfactual_hinge_loss(
    wrong_prediction_features: torch.Tensor,
    true_labels: torch.Tensor,
    ema: ClassMeanEMA,
    margin: float = 0.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Push counterfactual features away from the true-class prototype.

    This is the EMA counterpart of :func:`counterfactual_hinge_loss`: the noisy
    batch anchor is replaced by the EMA prototype of the true class.

    Args:
        wrong_prediction_features: (B, D) features from the wrong-label pass.
        true_labels: (B,) the true class of each sample.
        ema: The prototype store (must be updated beforehand).
        margin: Upper bound the similarity is pushed under.
        temperature: Divisor applied to the cosine similarity.

    Returns:
        Scalar loss; zero when no sample has a valid prototype yet.
    """
    features = F.normalize(
        wrong_prediction_features.flatten(1) if wrong_prediction_features.dim() > 2
        else wrong_prediction_features,
        dim=1,
    )
    prototypes, valid = ema.lookup(true_labels)
    if not valid.any():
        return features.new_zeros(())

    cosine = torch.sum(features[valid] * F.normalize(prototypes[valid], dim=1), dim=1)
    return torch.clamp(cosine - margin / temperature, min=0.0).mean()


def resolve_ema_mode(alpha: float) -> tuple[bool, float]:
    """Validate ``ema_alpha`` and decide whether EMA anchors are used.

    Values strictly inside (0, 1) enable EMA. The degenerate values 0 (plain
    batch mean, no smoothing) and 1 (frozen prototypes) disable EMA, but only
    continue after an explicit confirmation because they silently change the
    training behaviour. Anything else is rejected.

    Returns:
        ``(use_ema, alpha)``.

    Raises:
        ValueError: If ``alpha`` is not 0, 1, or inside (0, 1).
    """
    if alpha is None or not np.isfinite(alpha):
        raise ValueError(f"ema_alpha must be a finite number, got {alpha!r}.")
    if 0.0 < alpha < 1.0:
        return True, alpha
    if alpha in (0.0, 1.0):
        print(
            f"[WARNING] ema_alpha={alpha} disables EMA class prototypes; "
            "contrastive and counterfactual losses fall back to within-batch "
            "samples (noisier anchors)."
        )
        while True:
            try:
                answer = input("Continue without EMA? [y/N]: ").strip().lower()
            except EOFError:  # non-interactive sessions default to aborting
                answer = "n"
            if answer in ("y", "yes"):
                return False, alpha
            if answer in ("", "n", "no"):
                raise SystemExit("Training aborted by user.")
            print("Please answer 'y' or 'n'.")
    raise ValueError(
        f"ema_alpha must be 0, 1, or strictly inside (0, 1); got {alpha}."
    )


# ---------------------------------------------------------------------------
# Sampling without replacement
# ---------------------------------------------------------------------------

class UniqueSampleScheduler:
    """Draw fixed-size index batches without replacement across epochs.

    Once the pool is exhausted it is refilled from all dataset indices and
    reshuffled, so every sample is seen before any sample repeats. This
    replaces the mutable module-level lists used in the original script.
    """

    def __init__(self, dataset_size: int, seed: int = 42) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive.")
        self.dataset_size = dataset_size
        self.rng = random.Random(seed)
        self._remaining: list[int] = []
        self._refill()

    def _refill(self) -> None:
        self._remaining = list(range(self.dataset_size))
        self.rng.shuffle(self._remaining)

    def draw(self, count: int) -> list[int]:
        """Return ``count`` unique indices, refilling the pool when needed."""
        if count <= 0 or count > self.dataset_size:
            raise ValueError("count must be in [1, dataset_size].")
        if len(self._remaining) < count:
            self._refill()
        indices = self._remaining[:count]
        del self._remaining[:count]
        return indices


# ---------------------------------------------------------------------------
# Progress display
# ---------------------------------------------------------------------------

def ema_sidecar_path(checkpoint_path: str) -> str:
    """Return the EMA sidecar file path paired with a model checkpoint."""
    return f"{checkpoint_path}.ema.pt"


def draw_progress_bar(current: int, total: int, width: int = 50) -> None:
    """Print a single-line progress bar to stdout."""
    filled = int(current / total * width) if total else 0
    sys.stdout.write("\r")
    sys.stdout.write("[{:<{}}] {}/{}".format("=" * filled, width, current, total))
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: ChrmDiff,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    ema: ClassMeanEMA | None = None,
) -> dict[str, float]:
    """Train the model for one epoch.

    When ``ema`` is given, the contrastive and counterfactual losses anchor
    on EMA per-class mean embeddings; otherwise the original within-batch
    anchors are used.

    Returns:
        Dictionary of mean losses for the epoch.
    """
    model.train()
    totals = {"mse": 0.0, "contrastive": 0.0, "counterfactual": 0.0}
    device = config.device

    if ema is not None and ema.prototypes is not None:
        n_ready = int((ema.prototypes.abs().sum(dim=1) > 0).sum())
        print(
            f"[EMA] {n_ready}/{ema.num_classes} class prototypes initialized; "
            "the contrastive baseline rises as more classes enter the CE."
        )

    for step, (images, masks, labels, texts, _) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)
        labels = labels.to(device)

        # Encode clean latents with the frozen VAE and sample diffusion steps.
        latent = model.encode_latent(images)
        noise = torch.randn_like(latent)
        timesteps = torch.randint(
            0, config.num_train_timesteps, (latent.size(0),), device=device
        ).long()

        optimizer.zero_grad()
        prediction = model(latent, masks, labels, texts, noise, timesteps)

        foreground = interpolate_to_size(masks, latent.shape[-2:]).clamp(0, 1) ** config.foreground_gamma
        weighted = 1.0 + foreground * config.foreground_scale
        mse_loss = weighted_mse_loss(prediction, latent, weighted)

        anchor = model.proj_256(latent * foreground)
        predicted_features = model.proj_256(prediction * foreground)

        if ema is not None:
            # Refresh prototypes with the current clean-image features first,
            # so the losses below always compare against up-to-date centroids.
            ema.update(anchor, labels)
            contrastive_loss = ema_contrastive_loss(
                predicted_features, labels, ema, config.contrastive_temperature
            )
        else:
            contrastive_loss = class_aware_contrastive_loss(
                anchor, predicted_features, labels, config.contrastive_temperature
            )

        # A second forward pass with wrong labels is the counterfactual pass;
        # it teaches class discrimination.
        false_labels = sample_counterfactual_labels(
            labels, config.num_classes-1, config.num_counterfactual_labels, config.counterfactual_temperature
        ).view(-1)
        repeat = config.num_counterfactual_labels
        repeated_latent = latent.repeat_interleave(repeat, dim=0)
        repeated_masks = masks.repeat_interleave(repeat, dim=0)
        repeated_noise = noise.repeat_interleave(repeat, dim=0)
        repeated_steps = timesteps.repeat_interleave(repeat, dim=0)
        repeated_texts = (
            texts.repeat_interleave(repeat, dim=0)
            if torch.is_tensor(texts)
            else np.repeat(np.asarray(texts), repeat).tolist()
        )
        wrong_prediction = model(
            repeated_latent, repeated_masks, false_labels,
            repeated_texts, repeated_noise, repeated_steps,
        )
        repeated_foreground = foreground.repeat_interleave(repeat, dim=0)
        wrong_features = model.proj_256(wrong_prediction * repeated_foreground)
        if ema is not None:
            counterfactual_loss = ema_counterfactual_hinge_loss(
                wrong_features, labels.repeat_interleave(repeat, dim=0),
                ema, config.counterfactual_margin,
            )
        else:
            counterfactual_loss = counterfactual_hinge_loss(
                anchor.repeat_interleave(repeat, dim=0),
                wrong_features,
                config.counterfactual_margin,
            )

        loss = config.mse_weight * mse_loss + contrastive_loss + counterfactual_loss
        loss.backward()
        optimizer.step()

        totals["mse"] += mse_loss.item()
        totals["contrastive"] += contrastive_loss.item()
        totals["counterfactual"] += counterfactual_loss.item()
        draw_progress_bar(step + 1, len(dataloader))

    return {name: value / len(dataloader) for name, value in totals.items()}


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------

def read_preview_masks(mask_dir: str) -> dict[int, list[str]]:
    """Group preview mask files by their leading class index."""
    result: dict[int, list[str]] = {}
    for path in sorted(glob.glob(osp.join(mask_dir, "*.PNG"))):
        try:
            class_id = int(osp.basename(path).split("_")[0])
        except (ValueError, IndexError):
            continue
        if 0 <= class_id <= 24:
            result.setdefault(class_id, []).append(path)
    return result


@torch.no_grad()
def generate_preview_grid(
    model: ChrmDiff,
    mask_files: dict[int, list[str]],
    output_path: str,
    config: TrainingConfig,
) -> None:
    """Generate one sample per class and save a mask/reconstruction grid.

    All classes are generated in a single batched call through ``ChrmAPI``.
    """
    import cv2

    api = ChrmAPI.from_model(
        model,
        num_inference_steps=config.preview_steps,
        img_size=config.image_size,
        device=config.device,
    )

    masks: list[torch.Tensor] = []
    labels: list[int] = []
    for class_id in range(25):
        files = mask_files.get(class_id)
        if not files:
            continue
        mask = np.array(Image.open(random.choice(files)))
        mask = cv2.resize(mask, (config.image_size, config.image_size))
        mask[mask > 0] = 1
        masks.append(torch.from_numpy(mask).float().unsqueeze(0))
        labels.append(class_id)

    if not masks:
        print(f"[preview] No masks found in {config.preview_mask_dir}; skipping.")
        return

    mask_batch = torch.stack(masks, dim=0).to(config.device)
    label_batch = torch.tensor(labels, device=config.device)
    generated = api.synthesize_from_mask(mask_batch, label_batch, "normal")
    generated_tensor = torch.from_numpy(generated).permute(0, 3, 1, 2).float() / 255.0
    mask_vis = mask_batch.cpu()

    rows = torch.cat([mask_vis, generated_tensor.cpu()], dim=2)
    from torchvision.utils import save_image

    os.makedirs(osp.dirname(output_path), exist_ok=True)
    save_image(rows, output_path, nrow=rows.size(0), padding=2, pad_value=1.0)
    print(f"[preview] Saved generation grid to {output_path}")


# ---------------------------------------------------------------------------
# Setup / CLI
# ---------------------------------------------------------------------------

def build_transforms(image_size: int):
    """Build the albumentations augmentation pipeline."""
    import albumentations as A

    return A.Compose([
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.05, rotate_limit=20,
            p=0.5, fill=255,
        ),
        A.VerticalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.001, 0.001), contrast_limit=(-0.001, 0.001),
            p=0.5, brightness_by_max=False,
        ),
        A.Resize(image_size, image_size),
    ])


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def report_dataset_stats(dataset_size: int, config: TrainingConfig) -> int:
    """Print dataset statistics and return the sample count used per epoch.

    Args:
        dataset_size: Total number of samples available in the dataset.
        config: Training configuration.

    Returns:
        Number of samples drawn per epoch, clamped to ``dataset_size``.
    """
    samples_per_epoch = min(config.subset_size, dataset_size)
    batches_per_epoch = samples_per_epoch // config.batch_size
    print("\n" + "=" * 60)
    print("[dataset] Data roots:")
    for root in config.img_roots:
        print(f"           {root}")
    print(f"[dataset] Total samples     : {dataset_size}")
    print(f"[dataset] Samples per epoch : {samples_per_epoch} "
          f"(subset_size={config.subset_size})")
    print(f"[dataset] Batch size        : {config.batch_size}")
    print(f"[dataset] Batches per epoch : {batches_per_epoch}")
    print("=" * 60 + "\n")
    return samples_per_epoch


def validate_data_roots(img_roots: Sequence[str]) -> None:
    """Fail early when a training data root is unusable.

    A root is rejected when it is missing, is not a directory, or contains no
    ``*.PNG`` images (unless a ``file_cache.pkl`` is present, in which case
    the dataset is expected to use that cached file list).

    Args:
        img_roots: Directories supplied through ``--img-roots``.

    Raises:
        FileNotFoundError: If any root fails the checks above.
    """
    problems: list[str] = []
    for root in img_roots:
        if not osp.isdir(root):
            problems.append(f"{root}  (not found or not a directory)")
        elif not osp.exists(osp.join(root, "file_cache.pkl")) and not glob.glob(
            osp.join(root, "**", "*.PNG"), recursive=True
        ):
            problems.append(f"{root}  (no *.PNG files found)")
    if problems:
        details = "\n".join(f"  - {item}" for item in problems)
        raise FileNotFoundError(
            "Invalid training data root(s):\n"
            f"{details}\n"
            "Update --img-roots in train.py or train.bat, then retry."
        )


def confirm_preview_mask_dir(mask_dir: str) -> tuple[bool, bool]:
    """Check the preview mask directory and prompt when it is missing.

    Args:
        mask_dir: Directory supplied through ``--preview-mask-dir``.

    Returns:
        A pair ``(proceed, previews_enabled)``. ``proceed`` is False when the
        user chose to abort; ``previews_enabled`` is False when training may
        continue but preview generation should be skipped for this run.
    """
    if osp.isdir(mask_dir):
        return True, True

    print(f"[WARNING] Preview mask directory not found: {mask_dir}")
    while True:
        try:
            answer = input("Continue training without preview images? [y/N]: ").strip().lower()
        except EOFError:  # non-interactive sessions default to aborting
            answer = "n"
        if answer in ("y", "yes"):
            return True, False
        if answer in ("", "n", "no"):
            return False, False
        print("Please answer 'y' or 'n'.")


def parse_args(argv: Sequence[str] | None = None) -> TrainingConfig:
    """Parse command-line arguments into a ``TrainingConfig``."""
    parser = argparse.ArgumentParser(description="Train the ChrmDiff model.")
    parser.add_argument("--img-roots", nargs="+", default=["data/train"])
    parser.add_argument("--preview-mask-dir", default="data/test_diff_masks")
    parser.add_argument("--batch-size", type=int, default=46)
    parser.add_argument("--subset-size", type=int, default=96000)
    parser.add_argument("--num-counterfactual-labels", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/chrm_diff/final.pth")
    parser.add_argument("--output-dir", default="checkpoints/chrm_diff")
    parser.add_argument("--preview-every", type=int, default=1)
    parser.add_argument(
        "--ema-alpha", type=float, default=0.99,
        help="EMA factor for class-mean prototypes. Strictly inside (0, 1) "
             "enables EMA anchors; 0 or 1 disables EMA after confirmation.",
    )
    parser.add_argument(
        "--save-ema-with-checkpoint",
        action=argparse.BooleanOptionalAction, default=True,
        help="Save the EMA prototype state next to every model checkpoint "
             "as '<checkpoint>.ema.pt' (default: enabled).",
    )
    args = parser.parse_args(argv)

    config = TrainingConfig()
    config.img_roots = args.img_roots
    config.preview_mask_dir = args.preview_mask_dir
    config.batch_size = args.batch_size
    config.subset_size = args.subset_size
    config.num_counterfactual_labels = args.num_counterfactual_labels
    config.num_workers = args.num_workers
    config.epochs = args.epochs
    config.learning_rate = args.lr
    config.seed = args.seed
    config.checkpoint = args.checkpoint
    config.output_dir = args.output_dir
    config.preview_every = args.preview_every
    config.ema_alpha = args.ema_alpha
    config.save_ema_with_checkpoint = args.save_ema_with_checkpoint
    return config


def main(argv: Sequence[str] | None = None) -> None:
    """Set up data/model/optimizer and run the training loop."""
    config = parse_args(argv)

    # Validate paths before creating output directories or loading the model.
    try:
        validate_data_roots(config.img_roots)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    proceed, previews_enabled = confirm_preview_mask_dir(config.preview_mask_dir)
    if not proceed:
        print("Training aborted by user.")
        sys.exit(0)
    if not previews_enabled:
        config.preview_every = 0
        print("[INFO] Preview generation disabled for this run.")

    # Resolve the EMA mode before anything expensive happens.
    try:
        use_ema, config.ema_alpha = resolve_ema_mode(config.ema_alpha)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"[INFO] EMA class prototypes: {'enabled' if use_ema else 'disabled'} "
          f"(ema_alpha={config.ema_alpha}).")

    set_seed(config.seed)
    device = config.device
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.preview_dir, exist_ok=True)

    dataset = ChrmDataset(config.img_roots, mask_zero_prob=0.0, transform=build_transforms(config.image_size))
    samples_per_epoch = report_dataset_stats(len(dataset), config)
    preview_masks = read_preview_masks(config.preview_mask_dir)

    model = ChrmDiff(
        img_size=config.image_size,
        vae_channels=4,
        vae_stride=8,
        vae_checkpoint=config.vae_checkpoint,
        text_encoder_path=config.text_encoder_path,
        num_classes=config.num_classes,
        num_train_timesteps=config.num_train_timesteps,
        device=device,
    )
    if config.checkpoint:
        model.load_pretrained(config.checkpoint)
        pretrained_loaded = True
    else:
        pretrained_loaded = False
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
    )
    sampler = UniqueSampleScheduler(len(dataset), seed=config.seed)

    # EMA prototype store; previous prototypes are resumed when available.
    # Prototypes live in the feature space of ``proj_256``: resuming them
    # without the matching model weights silently misaligns every CE target
    # and makes the contrastive/counterfactual losses rise, so require a
    # confirmation when the model starts from scratch.
    ema = None
    if use_ema:
        ema = ClassMeanEMA(config.num_classes, config.ema_alpha)
        ema_state_file = osp.join(config.output_dir, "ema_prototypes.pt")
        if osp.isfile(ema_state_file):
            if pretrained_loaded:
                ema.load_state_dict(torch.load(ema_state_file, map_location=device), device)
                print(f"[INFO] Resumed EMA prototypes from {ema_state_file}")
            else:
                print(
                    f"[WARNING] Found {ema_state_file} but no model checkpoint was "
                    "loaded; the stored prototypes belong to a different proj_256 "
                    "state and would misalign the EMA targets."
                )
                while True:
                    try:
                        answer = input(
                            "Discard stale prototypes and rebuild them from scratch? [Y/n]: "
                        ).strip().lower()
                    except EOFError:
                        answer = "y"
                    if answer in ("y", "yes", ""):
                        os.remove(ema_state_file)
                        print(f"[INFO] Removed stale prototypes: {ema_state_file}")
                        break
                    if answer in ("n", "no"):
                        ema.load_state_dict(
                            torch.load(ema_state_file, map_location=device), device
                        )
                        print("[INFO] Kept stale prototypes at your request.")
                        break

    for epoch in range(config.epochs):
        print(f"Epoch {epoch + 1}/{config.epochs}")
        indices = sampler.draw(samples_per_epoch)
        subset = Subset(dataset, indices)
        dataloader = DataLoader(
            subset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=(device == "cuda"),
            drop_last=True,
        )

        losses = train_one_epoch(model, dataloader, optimizer, config, ema)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"\nMSE: {losses['mse']:.5f} | Contrastive: {losses['contrastive']:.5f} | "
            f"Counterfactual: {losses['counterfactual']:.5f} | LR: {current_lr:.2e}"
        )
        lr_scheduler.step()

        if ema is not None:
            torch.save(ema.state_dict(), ema_state_file)
        if config.preview_every and (epoch + 1) % config.preview_every == 0:
            preview_path = osp.join(config.preview_dir, f"gen_epoch{epoch + 1}_24_classes.png")
            generate_preview_grid(model, preview_masks, preview_path, config)

        epoch_checkpoint = osp.join(config.output_dir, f"{epoch + 1}.pth")
        torch.save(model.state_dict(), epoch_checkpoint)
        if ema is not None and config.save_ema_with_checkpoint:
            torch.save(ema.state_dict(), ema_sidecar_path(epoch_checkpoint))

    final_checkpoint = osp.join(config.output_dir, "final.pth")
    torch.save(model.state_dict(), final_checkpoint)
    if ema is not None and config.save_ema_with_checkpoint:
        torch.save(ema.state_dict(), ema_sidecar_path(final_checkpoint))
    print("Training complete. Final model saved.")


if __name__ == "__main__":
    main()
