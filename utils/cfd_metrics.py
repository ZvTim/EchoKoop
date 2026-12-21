"""Streaming physical-field metrics for CFD forecasting."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def vorticity(field: torch.Tensor) -> torch.Tensor:
    """Approximate ``dv/dx - du/dy`` on the interior grid."""
    if field.ndim != 5 or field.shape[2] != 2:
        raise ValueError("field must have shape [B,T,2,H,W]")
    u, v = field[:, :, 0], field[:, :, 1]
    dv_dx = 0.5 * (v[..., 1:-1, 2:] - v[..., 1:-1, :-2])
    du_dy = 0.5 * (u[..., 2:, 1:-1] - u[..., :-2, 1:-1])
    return dv_dx - du_dy


def vorticity_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(vorticity(prediction), vorticity(target))


def _gaussian_kernel(device, dtype, size: int = 11, sigma: float = 1.5):
    coordinate = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    kernel = torch.exp(-(coordinate ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return torch.outer(kernel, kernel)


def ssim_2d(prediction: torch.Tensor, target: torch.Tensor, data_range: torch.Tensor) -> torch.Tensor:
    """Mean local SSIM for ``[N,C,H,W]`` with fixed train-set ranges."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("SSIM inputs must have equal shape [N,C,H,W]")
    channels = prediction.shape[1]
    kernel = _gaussian_kernel(prediction.device, prediction.dtype)
    weight = kernel.expand(channels, 1, *kernel.shape)
    padding = kernel.shape[-1] // 2
    mu_x = F.conv2d(prediction, weight, padding=padding, groups=channels)
    mu_y = F.conv2d(target, weight, padding=padding, groups=channels)
    sigma_x = F.conv2d(prediction.square(), weight, padding=padding, groups=channels) - mu_x.square()
    sigma_y = F.conv2d(target.square(), weight, padding=padding, groups=channels) - mu_y.square()
    sigma_xy = F.conv2d(prediction * target, weight, padding=padding, groups=channels) - mu_x * mu_y
    ranges = data_range.to(device=prediction.device, dtype=prediction.dtype).reshape(1, channels, 1, 1)
    c1, c2 = (0.01 * ranges).square(), (0.03 * ranges).square()
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(torch.finfo(prediction.dtype).eps)).mean()


class CFDMetricAccumulator:
    """Accumulate comparable metrics at selected one-based forecast horizons."""

    def __init__(self, horizons: list[int], channel_range: torch.Tensor) -> None:
        self.horizons = tuple(sorted(set(int(value) for value in horizons)))
        self.channel_range = channel_range.detach().cpu().float().clamp_min(1e-6)
        self.values = {h: self._empty() for h in self.horizons}

    @staticmethod
    def _empty() -> dict:
        return {
            "absolute": 0.0, "squared": 0.0, "true_squared": 0.0, "count": 0,
            "channel_squared": [0.0, 0.0], "channel_count": 0, "ssim": 0.0,
            "vorticity_squared": 0.0, "vorticity_count": 0,
            "kinetic_energy_relative": 0.0, "samples": 0,
        }

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        if prediction.shape != target.shape or prediction.ndim != 5:
            raise ValueError("prediction and target must have equal shape [B,T,2,H,W]")
        for horizon in self.horizons:
            if horizon > prediction.shape[1]:
                raise ValueError(f"horizon {horizon} exceeds prediction length")
            pred = prediction[:, horizon - 1 : horizon].float()
            true = target[:, horizon - 1 : horizon].float()
            error, bucket = pred - true, self.values[horizon]
            bucket["absolute"] += error.abs().sum().item()
            bucket["squared"] += error.square().sum().item()
            bucket["true_squared"] += true.square().sum().item()
            bucket["count"] += error.numel()
            for channel in range(2):
                bucket["channel_squared"][channel] += error[:, :, channel].square().sum().item()
            bucket["channel_count"] += error[:, :, 0].numel()
            omega_error = vorticity(pred) - vorticity(true)
            bucket["vorticity_squared"] += omega_error.square().sum().item()
            bucket["vorticity_count"] += omega_error.numel()
            flat_pred = pred.reshape(-1, 2, pred.shape[-2], pred.shape[-1])
            flat_true = true.reshape_as(flat_pred)
            bucket["ssim"] += ssim_2d(flat_pred, flat_true, self.channel_range).item() * pred.shape[0]
            pred_energy = 0.5 * pred.square().sum(dim=2).mean(dim=(-1, -2))
            true_energy = 0.5 * true.square().sum(dim=2).mean(dim=(-1, -2))
            relative = (pred_energy - true_energy).abs() / true_energy.abs().clamp_min(1e-8)
            bucket["kinetic_energy_relative"] += relative.sum().item()
            bucket["samples"] += pred.shape[0]

    def compute(self) -> dict[str, dict]:
        result = {}
        for horizon, bucket in self.values.items():
            count, samples = max(1, bucket["count"]), max(1, bucket["samples"])
            mse = bucket["squared"] / count
            true_rms = math.sqrt(bucket["true_squared"] / count)
            channel_count = max(1, bucket["channel_count"])
            result[str(horizon)] = {
                "mae": bucket["absolute"] / count, "mse": mse, "rmse": math.sqrt(mse),
                "nrmse": math.sqrt(mse) / max(true_rms, 1e-12),
                "channel_rmse": [math.sqrt(value / channel_count) for value in bucket["channel_squared"]],
                "ssim": bucket["ssim"] / samples,
                "vorticity_rmse": math.sqrt(bucket["vorticity_squared"] / max(1, bucket["vorticity_count"])),
                "kinetic_energy_relative_error": bucket["kinetic_energy_relative"] / samples,
            }
        return result
