"""Abstract environment adapter interface and trajectory dataset container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class TrajectoryDataset:
    """Container holding transition tuples (obs, actions, next_obs, rewards, dones).

    Attributes:
        obs: Observations at time t, shape (N, obs_dim).
        actions: Actions taken at time t, shape (N, action_dim).
        next_obs: Observations at time t+1, shape (N, obs_dim).
        rewards: Scalar rewards at time t, shape (N,).
        dones: Episode termination flags at time t, shape (N,).
        metadata: Optional metadata dictionary (e.g., normalization statistics, source).
    """

    obs: np.ndarray | torch.Tensor
    actions: np.ndarray | torch.Tensor
    next_obs: np.ndarray | torch.Tensor
    rewards: np.ndarray | torch.Tensor
    dones: np.ndarray | torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.obs = self._ensure_2d(self.obs, name="obs")
        self.actions = self._ensure_2d(self.actions, name="actions")
        self.next_obs = self._ensure_2d(self.next_obs, name="next_obs")
        self.rewards = self._ensure_1d(self.rewards, name="rewards")
        self.dones = self._ensure_1d(self.dones, name="dones")

        n = self.obs.shape[0]
        if self.actions.shape[0] != n:
            raise ValueError(
                f"Length mismatch: obs has {n} rows, actions has {self.actions.shape[0]}"
            )
        if self.next_obs.shape != self.obs.shape:
            raise ValueError(
                f"Shape mismatch: next_obs shape {tuple(self.next_obs.shape)} "
                f"does not match obs shape {tuple(self.obs.shape)}"
            )
        if self.rewards.shape[0] != n:
            raise ValueError(
                f"Length mismatch: obs has {n} rows, rewards has {self.rewards.shape[0]}"
            )
        if self.dones.shape[0] != n:
            raise ValueError(
                f"Length mismatch: obs has {n} rows, dones has {self.dones.shape[0]}"
            )

    @staticmethod
    def _ensure_2d(arr: np.ndarray | torch.Tensor, name: str) -> np.ndarray | torch.Tensor:
        if isinstance(arr, torch.Tensor):
            if arr.ndim == 1:
                return arr.unsqueeze(-1)
            if arr.ndim != 2:
                raise ValueError(f"{name} must be 2D, got shape {tuple(arr.shape)}")
            return arr
        np_arr = np.asarray(arr, dtype=np.float32)
        if np_arr.ndim == 1:
            np_arr = np_arr.reshape(-1, 1)
        elif np_arr.ndim != 2:
            raise ValueError(f"{name} must be 2D, got shape {np_arr.shape}")
        return np_arr

    @staticmethod
    def _ensure_1d(arr: np.ndarray | torch.Tensor, name: str) -> np.ndarray | torch.Tensor:
        if isinstance(arr, torch.Tensor):
            if arr.ndim == 2 and arr.shape[1] == 1:
                return arr.squeeze(-1)
            if arr.ndim != 1:
                raise ValueError(f"{name} must be 1D, got shape {tuple(arr.shape)}")
            return arr
        np_arr = np.asarray(arr)
        if np_arr.ndim == 2 and np_arr.shape[1] == 1:
            np_arr = np_arr.reshape(-1)
        elif np_arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {np_arr.shape}")
        if name == "dones":
            return np_arr.astype(bool)
        return np_arr.astype(np.float32)

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    @property
    def obs_dim(self) -> int:
        return int(self.obs.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    def to_tensors(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> TrajectoryDataset:
        """Return a copy of the dataset backed by PyTorch tensors."""

        def _conv(x: np.ndarray | torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
            if isinstance(x, torch.Tensor):
                return x.to(device=device, dtype=target_dtype)
            return torch.as_tensor(x, dtype=target_dtype, device=device)

        return TrajectoryDataset(
            obs=_conv(self.obs, dtype),
            actions=_conv(self.actions, dtype),
            next_obs=_conv(self.next_obs, dtype),
            rewards=_conv(self.rewards, dtype),
            dones=_conv(self.dones, torch.bool),
            metadata=dict(self.metadata),
        )

    def to_numpy(self) -> TrajectoryDataset:
        """Return a copy of the dataset backed by NumPy arrays."""

        def _conv(x: np.ndarray | torch.Tensor, target_dtype: np.dtype[Any]) -> np.ndarray:
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy().astype(target_dtype)
            return np.asarray(x, dtype=target_dtype)

        return TrajectoryDataset(
            obs=_conv(self.obs, np.dtype(np.float32)),
            actions=_conv(self.actions, np.dtype(np.float32)),
            next_obs=_conv(self.next_obs, np.dtype(np.float32)),
            rewards=_conv(self.rewards, np.dtype(np.float32)),
            dones=_conv(self.dones, np.dtype(bool)),
            metadata=dict(self.metadata),
        )


class WorldAdapter(ABC):
    """Domain-agnostic interface for simulated or real-world control environments."""

    name: str = "world-adapter"
    description: str = "Abstract world adapter"

    @property
    @abstractmethod
    def obs_dim(self) -> int:
        """Dimensionality of the observation vector."""

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Dimensionality of the continuous action vector."""

    @property
    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds for actions (defaults to [-1, 1])."""
        low = -np.ones(self.action_dim, dtype=np.float32)
        high = np.ones(self.action_dim, dtype=np.float32)
        return low, high

    @property
    def available_shocks(self) -> dict[str, str]:
        """Mapping of supported chaos shock identifiers to human-readable descriptions."""
        return {}

    @abstractmethod
    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment state and return (initial_obs, info)."""

    @abstractmethod
    def step(
        self, action: np.ndarray | list[float] | float
    ) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Advance environment by one step and return (next_obs, reward, done, info)."""

    @abstractmethod
    def inject_shock(self, shock_config: dict[str, Any] | str) -> dict[str, Any]:
        """Inject an operational chaos shock into the environment."""
