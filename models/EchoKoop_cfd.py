"""CFD task adapter around the supplied clean EchoKoop temporal core."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping, Optional

import torch
from torch import nn

from models.EchoKoop import Model as EchoKoopCore
from models.flow_autoencoder import FlowDecoder, FlowEncoder


def _namespace(config: Mapping[str, Any], latent_dim: int) -> SimpleNamespace:
    values = dict(config)
    values["enc_in"] = int(latent_dim)
    return SimpleNamespace(**values)


class EchoKoopCFD(nn.Module):
    """Predict 2-D fields by applying EchoKoop to learned frame latents."""

    def __init__(
        self,
        temporal_config: Mapping[str, Any],
        channels: int = 2,
        latent_dim: int = 512,
        spatial_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.latent_dim = int(latent_dim)
        self.encoder = FlowEncoder(self.channels, self.latent_dim, spatial_dropout)
        self.decoder = FlowDecoder(self.channels, self.latent_dim, spatial_dropout)
        self.temporal = EchoKoopCore(_namespace(temporal_config, self.latent_dim))
        self.seq_len = self.temporal.seq_len
        self.pred_len = self.temporal.pred_len

    def encode_sequence(self, fields: torch.Tensor) -> torch.Tensor:
        self._validate_fields(fields, expected_time=None)
        batch, time = fields.shape[:2]
        latent = self.encoder(fields.reshape(batch * time, self.channels, 64, 64))
        return latent.reshape(batch, time, self.latent_dim)

    def decode_sequence(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 3 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent [B,T,{self.latent_dim}], got {tuple(latent.shape)}")
        batch, time = latent.shape[:2]
        fields = self.decoder(latent.reshape(batch * time, self.latent_dim))
        return fields.reshape(batch, time, self.channels, 64, 64)

    def reconstruct(self, fields: torch.Tensor) -> torch.Tensor:
        return self.decode_sequence(self.encode_sequence(fields))

    def forward(
        self,
        history: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        return_reconstruction: bool = False,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor | dict]:
        self._validate_fields(history, self.seq_len)
        history_latent = self.encode_sequence(history)
        temporal_result = self.temporal(history_latent, return_aux=return_aux)
        latent_prediction = temporal_result["prediction"] if return_aux else temporal_result
        prediction = self.decode_sequence(latent_prediction)
        result: dict[str, torch.Tensor | dict] = {
            "prediction": prediction,
            "latent_prediction": latent_prediction,
            "history_latent": history_latent,
        }
        if target is not None:
            self._validate_fields(target, self.pred_len)
            result["latent_target"] = self.encode_sequence(target)
        if return_reconstruction:
            result["history_reconstruction"] = self.decode_sequence(history_latent)
        if return_aux:
            result["temporal_aux"] = temporal_result
        return result

    @torch.no_grad()
    def rollout(self, history: torch.Tensor, horizon: int) -> torch.Tensor:
        """Autoregress in blocks of ``pred_len`` until ``horizon`` is reached."""
        self._validate_fields(history, self.seq_len)
        if int(horizon) <= 0:
            raise ValueError("horizon must be positive")
        context = history
        blocks = []
        remaining = int(horizon)
        while remaining > 0:
            block = self.forward(context)["prediction"]
            take = min(remaining, self.pred_len)
            blocks.append(block[:, :take])
            remaining -= take
            if remaining:
                context = torch.cat((context, block), dim=1)[:, -self.seq_len :]
        return torch.cat(blocks, dim=1)

    def set_trainable_stage(self, stage: str) -> None:
        stage = stage.lower()
        if stage not in {"autoencoder", "dynamics", "finetune"}:
            raise ValueError(f"Unknown training stage: {stage}")
        spatial_trainable = stage in {"autoencoder", "finetune"}
        temporal_trainable = stage in {"dynamics", "finetune"}
        for parameter in self.encoder.parameters():
            parameter.requires_grad = spatial_trainable
        for parameter in self.decoder.parameters():
            parameter.requires_grad = spatial_trainable
        for parameter in self.temporal.parameters():
            parameter.requires_grad = temporal_trainable

    def _validate_fields(self, fields: torch.Tensor, expected_time: Optional[int]) -> None:
        if fields.ndim != 5 or tuple(fields.shape[2:]) != (self.channels, 64, 64):
            raise ValueError(f"Expected [B,T,{self.channels},64,64], got {tuple(fields.shape)}")
        if expected_time is not None and fields.shape[1] != expected_time:
            raise ValueError(f"Expected T={expected_time}, got T={fields.shape[1]}")
