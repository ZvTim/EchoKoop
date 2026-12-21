"""Memory-mapped, trajectory-safe loader for InformationKoopman CFD arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


TASK_FILES = {
    "cylinder": ("cylinder/cylinder_train_data.npy", "cylinder/cylinder_val_data.npy"),
    "dam": ("dam/dam_train_data.npy", "dam/dam_val_data.npy"),
}


@dataclass(frozen=True)
class ChannelStats:
    mean: np.ndarray
    std: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "minimum": self.minimum.astype(float).tolist(),
            "maximum": self.maximum.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, values: dict) -> "ChannelStats":
        return cls(*(np.asarray(values[key], dtype=np.float32) for key in (
            "mean", "std", "minimum", "maximum"
        )))


def task_paths(data_root: str | Path, task: str) -> tuple[Path, Path]:
    task = task.lower()
    if task not in TASK_FILES:
        raise ValueError(f"task must be one of {tuple(TASK_FILES)}")
    root = Path(data_root).expanduser().resolve()
    train = root / TASK_FILES[task][0]
    test = root / TASK_FILES[task][1]
    for path in (train, test):
        if not path.is_file():
            raise FileNotFoundError(path)
    return train, test


def split_trajectories(count: int, validation_fraction: float = 0.1, seed: int = 42):
    """Split whole trajectories, never overlapping temporal windows."""
    if count < 2:
        raise ValueError("At least two trajectories are required")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie in (0, 1)")
    order = np.random.default_rng(seed).permutation(count)
    validation_count = min(count - 1, max(1, int(round(count * validation_fraction))))
    return np.sort(order[validation_count:]), np.sort(order[:validation_count])


def compute_channel_stats(
    data_path: str | Path,
    trajectory_indices: Iterable[int],
    frame_chunk: int = 32,
) -> ChannelStats:
    """Compute train-only statistics without materializing the multi-GB array."""
    data = np.load(Path(data_path), mmap_mode="r")
    _validate_array(data, data_path)
    indices = np.asarray(tuple(int(i) for i in trajectory_indices), dtype=np.int64)
    if indices.size == 0:
        raise ValueError("trajectory_indices cannot be empty")
    total = np.zeros(data.shape[2], dtype=np.float64)
    total_sq = np.zeros(data.shape[2], dtype=np.float64)
    minimum = np.full(data.shape[2], np.inf, dtype=np.float64)
    maximum = np.full(data.shape[2], -np.inf, dtype=np.float64)
    count = 0
    for trajectory in indices:
        for start in range(0, data.shape[1], frame_chunk):
            block = np.asarray(data[trajectory, start : start + frame_chunk], dtype=np.float64)
            axes = (0, 2, 3)
            total += block.sum(axis=axes)
            total_sq += np.square(block).sum(axis=axes)
            minimum = np.minimum(minimum, block.min(axis=axes))
            maximum = np.maximum(maximum, block.max(axis=axes))
            count += block.shape[0] * block.shape[2] * block.shape[3]
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return ChannelStats(
        mean.astype(np.float32), std.astype(np.float32),
        minimum.astype(np.float32), maximum.astype(np.float32),
    )


class CFDWindowDataset(Dataset):
    """Return normalized history/target windows from selected trajectories."""

    def __init__(
        self,
        data_path: str | Path,
        trajectory_indices: Sequence[int],
        stats: ChannelStats,
        seq_len: int = 12,
        target_len: int = 20,
        stride: int = 1,
        max_windows_per_trajectory: int | None = None,
    ) -> None:
        self.data_path = str(Path(data_path).resolve())
        self.data = np.load(self.data_path, mmap_mode="r")
        _validate_array(self.data, self.data_path)
        self.trajectory_indices = np.asarray(trajectory_indices, dtype=np.int64)
        self.stats = stats
        self.seq_len = int(seq_len)
        self.target_len = int(target_len)
        self.stride = int(stride)
        if self.seq_len <= 0 or self.target_len <= 0 or self.stride <= 0:
            raise ValueError("seq_len, target_len and stride must be positive")
        possible = 1 + (self.data.shape[1] - self.seq_len - self.target_len) // self.stride
        if possible <= 0:
            raise ValueError(
                f"Not enough frames ({self.data.shape[1]}) for seq_len={self.seq_len}, target_len={self.target_len}"
            )
        self.windows_per_trajectory = possible
        if max_windows_per_trajectory is not None:
            self.windows_per_trajectory = min(possible, int(max_windows_per_trajectory))
        self.total_sample = len(self.trajectory_indices) * self.windows_per_trajectory

    def __len__(self) -> int:
        return self.total_sample

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        trajectory_slot, window_slot = divmod(int(index), self.windows_per_trajectory)
        trajectory = int(self.trajectory_indices[trajectory_slot])
        start = window_slot * self.stride
        stop = start + self.seq_len + self.target_len
        window = np.asarray(self.data[trajectory, start:stop], dtype=np.float32)
        window = self.normalize_numpy(window)
        return {
            "history": torch.from_numpy(window[: self.seq_len].copy()),
            "target": torch.from_numpy(window[self.seq_len :].copy()),
            "trajectory": torch.tensor(trajectory, dtype=torch.int64),
            "start": torch.tensor(start, dtype=torch.int64),
        }

    def normalize_numpy(self, value: np.ndarray) -> np.ndarray:
        mean = self.stats.mean.reshape(1, -1, 1, 1)
        std = self.stats.std.reshape(1, -1, 1, 1)
        return ((value - mean) / std).astype(np.float32, copy=False)

    def denormalize_tensor(self, value: torch.Tensor) -> torch.Tensor:
        shape = (1,) * (value.ndim - 3) + (-1, 1, 1)
        mean = torch.as_tensor(self.stats.mean, device=value.device, dtype=value.dtype).reshape(shape)
        std = torch.as_tensor(self.stats.std, device=value.device, dtype=value.dtype).reshape(shape)
        return value * std + mean


def _validate_array(data: np.ndarray, path: str | Path) -> None:
    if data.ndim != 5 or tuple(data.shape[2:]) != (2, 64, 64):
        raise ValueError(f"Expected {path} shape [trajectories,frames,2,64,64], got {data.shape}")
