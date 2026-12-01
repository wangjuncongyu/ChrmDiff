"""Channel-wise VAE encoder/decoder for chromosome images.

The VAE compresses a 256x256 grayscale chromosome image into a
4x32x32 latent tensor and reconstructs it with a symmetric decoder.
It is kept frozen inside :class:`models.chrm_diff.ChrmDiff`.

Architecture::
    (1, H, W) --encoder--> (4, H/8, W/8) --decoder--> (1, H, W)
"""

from __future__ import annotations

import os.path as osp

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual block with two convolutions, InstanceNorm and LeakyReLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ChrmVAE(nn.Module):
    """Convolutional VAE for chromosome image compression.

    Encoder: conv (/2) -> conv (/4) -> conv (/8) -> residual blocks -> mu, logvar.
    Decoder: input projection -> residual blocks -> upsample x2 -> x2 -> x2.

    Args:
        in_channels: Number of input image channels (1 for grayscale).
        latent_channels: Number of latent channels (4 by default).
        img_size: Input spatial size; must be divisible by 8.
        num_res_blocks: Number of residual blocks in encoder and decoder.
    """

    def __init__(
        self,
        in_channels: int = 1,
        latent_channels: int = 4,
        img_size: int = 256,
        num_res_blocks: int = 4,
    ) -> None:
        super().__init__()
        if img_size % 8 != 0:
            raise ValueError("img_size must be divisible by 8.")

        self.img_size = img_size
        self.latent_size = img_size // 8
        self.latent_channels = latent_channels

        # ---- Encoder: three stride-2 convolutions reduce H,W by 8x. ----
        self.enc_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc_conv2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc_conv3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc_res = nn.Sequential(
            *[ResidualBlock(512) for _ in range(num_res_blocks)]
        )
        self.enc_mu_logvar = nn.Conv2d(512, latent_channels * 2, kernel_size=3, padding=1)

        # ---- Decoder: mirror of the encoder with transposed convolutions. ----
        self.dec_input = nn.Sequential(
            nn.Conv2d(latent_channels, 512, kernel_size=3, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec_res = nn.Sequential(
            *[ResidualBlock(512) for _ in range(num_res_blocks)]
        )
        self.dec_up0 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec_up1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec_up2 = nn.Sequential(
            nn.ConvTranspose2d(128, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + eps * exp(0.5 * logvar)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full VAE forward pass.

        Returns:
            A tuple ``(reconstruction, mu, logvar)``.
        """
        hidden = self.enc_conv1(x)
        hidden = self.enc_conv2(hidden)
        hidden = self.enc_conv3(hidden)
        hidden = self.enc_res(hidden)
        mu, logvar = torch.chunk(self.enc_mu_logvar(hidden), 2, dim=1)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode an image into a stochastic latent code."""
        hidden = self.enc_conv1(x)
        hidden = self.enc_conv2(hidden)
        hidden = self.enc_conv3(hidden)
        hidden = self.enc_res(hidden)
        mu, logvar = torch.chunk(self.enc_mu_logvar(hidden), 2, dim=1)
        return self.reparameterize(mu, logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode a latent code back into image space (Tanh output in [-1, 1])."""
        hidden = self.dec_input(z)
        hidden = self.dec_res(hidden)
        hidden = self.dec_up0(hidden)
        hidden = self.dec_up1(hidden)
        return self.dec_up2(hidden)

    def load_pretrained(self, weight_file: str, device: str = "cpu") -> bool:
        """Load VAE weights from a checkpoint.

        Returns:
            True when weights were loaded, False when the file does not exist.
        """
        if not osp.exists(weight_file):
            print(f"[ChrmVAE] Checkpoint not found: {weight_file}")
            return False
        state_dict = torch.load(weight_file, map_location=device)
        self.load_state_dict(state_dict, strict=True)
        print(f"[ChrmVAE] Loaded weights from {weight_file}")
        return True

    def requires_grad_(self, require: bool = True) -> None:
        """Enable or disable gradients for all VAE parameters."""
        for param in self.parameters():
            param.requires_grad = require


__all__ = ["ResidualBlock", "ChrmVAE"]
