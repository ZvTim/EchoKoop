"""Spatial encoder/decoder for 2-D two-channel CFD fields.

The topology matches the physical-simulation autoencoder shipped by
InformationKoopman, but lives here so both upstream repositories stay untouched.
"""

from __future__ import annotations

import torch
from torch import nn


class FlowEncoder(nn.Module):
    """Encode ``[N, 2, 64, 64]`` fields into compact latent vectors."""

    def __init__(self, in_channels: int = 2, latent_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.hidden_dims = [4096, self.latent_dim]
        channels = (16, 32, 64, 128, 256)
        kernels = (7, 5, 3, 3, 3)
        blocks = []
        previous = self.in_channels
        for index, (current, kernel) in enumerate(zip(channels, kernels)):
            blocks.extend((nn.Conv2d(previous, current, kernel, padding=kernel // 2), nn.ReLU(inplace=True)))
            if index < 4:
                blocks.append(nn.AvgPool2d(kernel_size=2, stride=2))
            previous = current
        blocks.append(nn.Dropout(dropout))
        self.features = nn.Sequential(*blocks)
        self.projection = nn.Linear(channels[-1] * 4 * 4, self.latent_dim)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        if field.ndim != 4 or tuple(field.shape[1:]) != (self.in_channels, 64, 64):
            raise ValueError(f"Expected [N,{self.in_channels},64,64], got {tuple(field.shape)}")
        return self.projection(self.features(field).flatten(start_dim=1))


class FlowDecoder(nn.Module):
    """Decode latent vectors back to ``[N, 2, 64, 64]`` fields."""

    def __init__(self, out_channels: int = 2, latent_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.out_channels = int(out_channels)
        self.latent_dim = int(latent_dim)
        self.hidden_dims = [4096, self.latent_dim]
        self.projection = nn.Sequential(nn.Linear(self.latent_dim, 256 * 4 * 4), nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.decode = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ConvTranspose2d(128, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ConvTranspose2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ConvTranspose2d(32, 16, 5, padding=2), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ConvTranspose2d(16, self.out_channels, 7, padding=3),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(self.out_channels, 64, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, self.out_channels, 1),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected [N,{self.latent_dim}], got {tuple(latent.shape)}")
        features = self.projection(latent).reshape(-1, 256, 4, 4)
        return self.refine(self.decode(features))


class FlowAutoencoder(nn.Module):
    def __init__(self, channels: int = 2, latent_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.encoder = FlowEncoder(channels, latent_dim, dropout)
        self.decoder = FlowDecoder(channels, latent_dim, dropout)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(field))
