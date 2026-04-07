"""Convolutional autoencoder for EMNIST Letters.

Architecture:
    28x28 → Conv(1→32, stride=2) → Conv(32→64, stride=2) → Linear(64*7*7→latent)
    latent → Linear(latent→64*7*7) → ConvT(64→32, stride=2) → ConvT(32→1, stride=2) → 28x28

After pre-training on EMNIST Letters, the conv layers learn stroke/edge/curve
features typical of Latin handwriting. These layers are then transplanted into
the GPT bridge so the 2D image-word tokens naturally exhibit letter-like patterns.
"""

import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    """28x28 grayscale image → flat feature vector (64*7*7 = 3136)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # → 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # → 7x7
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)  # (B, 64, 7, 7)


class ConvDecoder(nn.Module):
    """Flat feature vector (64*7*7) → 28x28 grayscale image."""

    def __init__(self):
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # → 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # → 28x28
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)  # (B, 1, 28, 28)


class LetterAutoencoder(nn.Module):
    """Full autoencoder: 28x28 → latent_dim → 28x28."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv_encoder = ConvEncoder()
        self.conv_decoder = ConvDecoder()

        self.fc_encode = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_encoder(x)      # (B, 64, 7, 7)
        feat = feat.flatten(1)            # (B, 3136)
        return self.fc_encode(feat)       # (B, latent_dim)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        feat = self.fc_decode(z)          # (B, 3136)
        feat = feat.view(-1, 64, 7, 7)   # (B, 64, 7, 7)
        return self.conv_decoder(feat)    # (B, 1, 28, 28)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z
