"""ChrmDiff: latent diffusion model for chromosome generation and analysis.

The model combines four trainable components with a frozen VAE:

* ``vae``         - maps 256x256 images to 4x32x32 latents (frozen).
* ``controlnet``  - injects the foreground mask as a spatial condition.
* ``unet``        - denoises latents with class + text cross-attention.
* ``class_embed`` - maps class indices to 768-d embeddings.
* ``text_embed``  - maps BioBERT [CLS] tokens to 768-d embeddings.
* ``proj_256``    - projects latents to 256-d vectors for similarity scoring.

All inference procedures (generation, classification, anomaly detection) live
in :mod:`chrm_api`; this module only defines the architecture and its forward
pass used during training.

Note:
    Module and parameter names are kept stable because released checkpoints
    are loaded with ``strict=True``. Do not rename ``proj_256`` or any block.
"""

from __future__ import annotations

import os.path as osp
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import diffusers
import transformers
from diffusers import ControlNetModel, DDIMScheduler, UNet2DConditionModel
from transformers import AutoModel, AutoTokenizer

# Keep the logging noise from transformers/diffusers at error level only
# (e.g. missing-weights notices when loading BioBERT).
transformers.logging.set_verbosity_error()
diffusers.logging.set_verbosity_error()

from .chrm_vae import ChrmVAE


class ClassEmbedder(nn.Module):
    """Map integer class labels to learnable embedding vectors.

    A one-hot label of shape (B, num_classes) is passed through a two-layer
    MLP with SiLU activation to produce a (B, embed_dim) embedding.
    """

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 768,
        hidden_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        """Embed (B,) int64 class labels into (B, embed_dim) vectors."""
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        return self.net(one_hot)


class TextEmbedder:
    """Extract BioBERT [CLS] sentence embeddings.

    The transformer is frozen and evaluated in ``no_grad`` mode. This is a
    plain Python class (not ``nn.Module``) because the HuggingFace model
    manages its own parameters, which are not part of the ChrmDiff state dict.

    Args:
        model_name: Local path or HuggingFace id of the BioBERT checkpoint.
        fixed: Freeze transformer parameters when True.
        device: Device on which to run the encoder.
    """

    def __init__(
        self,
        model_name: str = "checkpoints/biobert_v1.1",
        fixed: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        if fixed:
            for parameter in self.model.parameters():
                parameter.requires_grad = False
        self.model.eval()

    @torch.no_grad()
    def __call__(self, texts: str | Sequence[str]) -> torch.Tensor:
        """Encode one or more strings into (B, hidden_size) embeddings."""
        if isinstance(texts, str):
            texts = [texts]
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :]


class ChrmDiff(nn.Module):
    """Latent diffusion model for chromosome analysis.

    Args:
        img_size: Input image resolution (256 by default).
        vae_channels: Latent channel count (4 by default).
        vae_stride: Spatial downsampling factor of the VAE (8 by default).
        vae_checkpoint: Path to the frozen VAE weights.
        text_encoder_path: Path or id of the BioBERT text encoder.
        num_classes: Number of class indices including the unused index 0.
        num_train_timesteps: Number of diffusion training timesteps.
        device: Device on which to construct the model.
    """

    def __init__(
        self,
        img_size: int = 256,
        vae_channels: int = 4,
        vae_stride: int = 8,
        vae_checkpoint: str = "checkpoints/chrm_vae/final.pth",
        text_encoder_path: str = "checkpoints/biobert_v1.1",
        num_classes: int = 25,
        num_train_timesteps: int = 1000,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.device = device
        self.vae_channels = vae_channels
        self.vae_stride = vae_stride

        # Frozen VAE: 256x256 image <-> 4x32x32 latent.
        self.vae = ChrmVAE(1, vae_channels, img_size)
        self.vae.load_pretrained(vae_checkpoint, device=str(device))
        self.vae.requires_grad_(False)
        self.vae.eval()
        self.vae.to(device)
        self.latent_scale = 1.0

        # Cross-attention conditions: class embedding + BioBERT text embedding.
        self.class_embed = ClassEmbedder(num_classes=num_classes, embed_dim=768).to(device)
        self.txt_embed = TextEmbedder(
            model_name=text_encoder_path, fixed=True, device=device
        )

        # ControlNet injects the binary mask as a spatial condition.
        self.controlnet = ControlNetModel(
            conditioning_channels=1,
            in_channels=vae_channels,
            down_block_types=(
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "DownBlock2D",
            ),
            block_out_channels=(32, 64, 128, 256),
            cross_attention_dim=768,
        ).to(device)

        # UNet denoises the latent with class + text cross-attention.
        self.unet = UNet2DConditionModel(
            sample_size=img_size // vae_stride,
            in_channels=vae_channels,
            out_channels=vae_channels,
            down_block_types=(
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "CrossAttnDownBlock2D",
                "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
                "CrossAttnUpBlock2D",
            ),
            block_out_channels=(32, 64, 128, 256),
            cross_attention_dim=768,
            attention_head_dim=8,
            num_class_embeds=num_classes,
        ).to(device)

        # Projection head: flatten latent -> 1024 -> 256 for similarity scoring.
        latent_spatial = img_size // vae_stride
        self.proj_256 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(vae_channels * latent_spatial ** 2, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 256),
        ).to(device)

        self.scheduler = DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            prediction_type="sample",
        )

    @torch.no_grad()
    def encode_latent(self, image: torch.Tensor) -> torch.Tensor:
        """Encode (B, 1, H, W) images in [-1, 1] into latents."""
        return self.vae.encode(image) * self.latent_scale

    @torch.no_grad()
    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latents back into (B, 1, H, W) images in [-1, 1]."""
        return self.vae.decode(latent / self.latent_scale)

    def forward(
        self,
        latent: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
        texts: Sequence[str],
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Training forward pass: noisy latent -> ControlNet + UNet prediction.

        Args:
            latent: (B, C, H_lat, W_lat) clean latent from the frozen VAE.
            mask: (B, 1, H, W) binary foreground mask.
            labels: (B,) int64 class indices.
            texts: Sequence of B text prompts.
            noise: (B, C, H_lat, W_lat) Gaussian noise.
            timesteps: (B,) diffusion timesteps.

        Returns:
            (B, C, H_lat, W_lat) predicted sample from the UNet.
        """
        noisy_latent = self.scheduler.add_noise(latent, noise, timesteps)

        label_cond = self.class_embed(labels).unsqueeze(1)
        text_cond = self.txt_embed(texts).unsqueeze(1)
        condition = torch.concat([label_cond, text_cond], dim=1)

        control = self.controlnet(
            sample=noisy_latent,
            timestep=timesteps,
            encoder_hidden_states=condition,
            controlnet_cond=mask,
            return_dict=True,
        )
        output = self.unet(
            noisy_latent,
            timesteps,
            encoder_hidden_states=condition,
            class_labels=labels,
            down_block_additional_residuals=control.down_block_res_samples,
            mid_block_additional_residual=control.mid_block_res_sample,
        )
        return output.sample

    def load_pretrained(self, weight_file: str) -> bool:
        """Load ChrmDiff weights from ``weight_file``.

        Returns:
            True if the file existed and weights were loaded; False otherwise.
        """
        if not osp.exists(weight_file):
            print(f"[ChrmDiff] Checkpoint not found: {weight_file}")
            return False
        print(f"[ChrmDiff] Loading weights from {weight_file}")
        state_dict = torch.load(weight_file, map_location=self.device)
        self.load_state_dict(state_dict, strict=True)
        return True


# Backward-compatible alias used by earlier training scripts.
ChrmDiffuser = ChrmDiff


__all__ = ["ClassEmbedder", "TextEmbedder", "ChrmDiff", "ChrmDiffuser"]
