"""Latent dynamics world model and multi-step trainer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aetherworld.adapters.base import TrajectoryDataset


class LatentWorldModel(nn.Module):
    """Domain-agnostic latent dynamics world model with parallel rollout support.

    Encodes observations into a compact latent state ``z_t`` and rolls out
    residual LayerNorm-stabilized dynamics ``z_{t+1}``, step ``reward``, and
    ``done`` probability across candidate action trajectories in parallel.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        gamma: float = 0.99,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma

        self.register_buffer("obs_mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(obs_dim, dtype=torch.float32))

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        self.transition_net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.latent_norm = nn.LayerNorm(latent_dim)

        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.done_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Auxiliary decoder in normalized observation space to prevent latent collapse
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def set_obs_stats(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        """Store observation normalization statistics as registered model buffers."""
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.obs_mean.device).reshape(
            self.obs_dim
        )
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.obs_std.device).reshape(
            self.obs_dim
        )
        std_t = torch.clamp(std_t, min=1e-3)
        self.obs_mean.copy_(mean_t)
        self.obs_std.copy_(std_t)

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Standardize raw observations using stored dataset statistics."""
        return (obs - self.obs_mean) / self.obs_std

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Map observation tensor (..., obs_dim) to latent state z_t (..., latent_dim)."""
        norm_obs = self.normalize_obs(obs)
        return self.encoder(norm_obs)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent state z_t back to normalized observation space."""
        return self.decoder(z)

    def step_latent_with_logits(
        self, z: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance latent state by one step returning (z_next, reward, done_logit)."""
        za = torch.cat([z, action], dim=-1)
        delta_z = self.transition_net(za)
        z_next = self.latent_norm(z + delta_z)
        reward = self.reward_head(za).squeeze(-1)
        done_logit = self.done_head(z_next).squeeze(-1)
        return z_next, reward, done_logit

    def step_latent(
        self, z: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next latent state z_{t+1}, scalar reward, and done probability."""
        z_next, reward, done_logit = self.step_latent_with_logits(z, action)
        done_prob = torch.sigmoid(done_logit)
        return z_next, reward, done_prob

    def rollout_latent(
        self,
        z_0: torch.Tensor,
        action_sequences: torch.Tensor,
        gamma: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll out candidate action sequences in parallel in latent space.

        Args:
            z_0: Initial latent state of shape ``(latent_dim,)``, ``(1, latent_dim)``,
                or ``(num_candidates, latent_dim)``.
            action_sequences: Candidate action plans of shape
                ``(num_candidates, horizon, action_dim)``.
            gamma: Optional discount factor override (defaults to ``self.gamma``).

        Returns:
            Tuple of:
                - ``predicted_latents``: shape ``(num_candidates, horizon, latent_dim)``.
                - ``cumulative_returns``: discounted returns of shape ``(num_candidates,)``.
        """
        if action_sequences.ndim != 3:
            raise ValueError(
                f"action_sequences must be 3D [num_candidates, horizon, action_dim], "
                f"got shape {tuple(action_sequences.shape)}"
            )

        num_candidates, horizon, act_dim = action_sequences.shape
        if act_dim != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got {act_dim}"
            )

        if z_0.ndim == 1:
            z = z_0.unsqueeze(0).expand(num_candidates, -1)
        elif z_0.ndim == 2 and z_0.shape[0] == 1:
            z = z_0.expand(num_candidates, -1)
        elif z_0.ndim == 2 and z_0.shape[0] == num_candidates:
            z = z_0
        else:
            raise ValueError(
                f"Incompatible z_0 shape {tuple(z_0.shape)} for {num_candidates} candidates"
            )

        discount = self.gamma if gamma is None else gamma
        latent_steps: list[torch.Tensor] = []
        cumulative_returns = torch.zeros(
            num_candidates, dtype=z.dtype, device=z.device
        )
        alive = torch.ones(num_candidates, dtype=z.dtype, device=z.device)
        discount_factor = 1.0

        for t in range(horizon):
            act_t = action_sequences[:, t, :]
            z, reward_t, done_prob_t = self.step_latent(z, act_t)
            latent_steps.append(z)
            cumulative_returns = cumulative_returns + discount_factor * alive * reward_t
            alive = alive * (1.0 - done_prob_t)
            discount_factor *= discount

        predicted_latents = torch.stack(latent_steps, dim=1)
        return predicted_latents, cumulative_returns

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode observation and predict one latent transition step."""
        z = self.encode(obs)
        return self.step_latent(z, action)


def save_checkpoint(
    model: LatentWorldModel,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a LatentWorldModel checkpoint to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "obs_dim": model.obs_dim,
            "action_dim": model.action_dim,
            "latent_dim": model.latent_dim,
            "hidden_dim": model.hidden_dim,
            "gamma": model.gamma,
        },
        "state_dict": model.state_dict(),
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[LatentWorldModel, dict[str, Any]]:
    """Load a LatentWorldModel and checkpoint metadata from disk."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = payload["config"]
    model = LatentWorldModel(
        obs_dim=int(cfg["obs_dim"]),
        action_dim=int(cfg["action_dim"]),
        latent_dim=int(cfg["latent_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        gamma=float(cfg.get("gamma", 0.99)),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("metadata", {}))


class WorldModelTrainer:
    """Trains a LatentWorldModel on TrajectoryDataset using 1-step + multi-step losses."""

    def __init__(
        self,
        model: LatentWorldModel,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        rollout_horizon: int = 4,
        consistency_weight: float = 1.0,
        reward_weight: float = 1.0,
        done_weight: float = 0.25,
        recon_weight: float = 0.5,
        max_grad_norm: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.rollout_horizon = max(1, rollout_horizon)
        self.consistency_weight = consistency_weight
        self.reward_weight = reward_weight
        self.done_weight = done_weight
        self.recon_weight = recon_weight
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )

    def _compute_batch_loss(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        next_obs_seq: torch.Tensor,
        rew_seq: torch.Tensor,
        done_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute combined 1-step and multi-step world-model losses on [B, H, ...] windows."""
        batch_size, horizon, _ = act_seq.shape

        # Initial latent state and auxiliary reconstruction
        z_0 = self.model.encode(obs_seq[:, 0])
        norm_obs_0 = self.model.normalize_obs(obs_seq[:, 0])
        recon_loss = F.mse_loss(self.model.decode(z_0), norm_obs_0)

        z_pred = z_0
        alive = torch.ones(batch_size, dtype=obs_seq.dtype, device=self.device)

        consistency_acc = torch.zeros((), dtype=obs_seq.dtype, device=self.device)
        reward_acc = torch.zeros((), dtype=obs_seq.dtype, device=self.device)
        done_acc = torch.zeros((), dtype=obs_seq.dtype, device=self.device)
        recon_step_acc = torch.zeros((), dtype=obs_seq.dtype, device=self.device)
        valid_weight = torch.zeros((), dtype=obs_seq.dtype, device=self.device)

        for t in range(horizon):
            z_pred, rew_pred, done_logit_pred = self.model.step_latent_with_logits(
                z_pred, act_seq[:, t]
            )

            with torch.no_grad():
                z_target = self.model.encode(next_obs_seq[:, t])
                norm_next_obs = self.model.normalize_obs(next_obs_seq[:, t])

            # 1-step and multi-step latent consistency
            step_consistency = F.mse_loss(z_pred, z_target, reduction="none").mean(dim=-1)
            step_reward = F.mse_loss(rew_pred, rew_seq[:, t], reduction="none")
            step_done = F.binary_cross_entropy_with_logits(
                done_logit_pred, done_seq[:, t].float(), reduction="none"
            )
            step_recon = F.mse_loss(self.model.decode(z_pred), norm_next_obs, reduction="none").mean(
                dim=-1
            )

            consistency_acc = consistency_acc + (alive * step_consistency).sum()
            reward_acc = reward_acc + (alive * step_reward).sum()
            done_acc = done_acc + (alive * step_done).sum()
            recon_step_acc = recon_step_acc + (alive * step_recon).sum()
            valid_weight = valid_weight + alive.sum()

            # Stop propagating multi-step loss across episode resets
            alive = alive * (~done_seq[:, t]).float()

        denom = torch.clamp(valid_weight, min=1.0)
        consistency_loss = consistency_acc / denom
        reward_loss = reward_acc / denom
        done_loss = done_acc / denom
        total_recon_loss = recon_loss + recon_step_acc / denom

        total_loss = (
            self.consistency_weight * consistency_loss
            + self.reward_weight * reward_loss
            + self.done_weight * done_loss
            + self.recon_weight * total_recon_loss
        )

        metrics = {
            "total_loss": float(total_loss.item()),
            "consistency_loss": float(consistency_loss.item()),
            "reward_loss": float(reward_loss.item()),
            "done_loss": float(done_loss.item()),
            "recon_loss": float(total_recon_loss.item()),
        }
        return total_loss, metrics

    def train(
        self,
        dataset: TrajectoryDataset,
        epochs: int = 15,
        batch_size: int = 64,
        update_obs_stats: bool = True,
    ) -> dict[str, Any]:
        """Train the latent world model on a TrajectoryDataset."""
        if len(dataset) == 0:
            raise ValueError("Cannot train LatentWorldModel on an empty TrajectoryDataset.")

        tensor_ds = dataset.to_tensors(device=self.device)
        if update_obs_stats:
            obs_mean = tensor_ds.obs.mean(dim=0)
            obs_std = tensor_ds.obs.std(dim=0, unbiased=False)
            self.model.set_obs_stats(obs_mean, obs_std)

        n = len(tensor_ds)
        horizon = min(self.rollout_horizon, n)
        num_windows = max(1, n - horizon + 1)

        # Build contiguous sequence windows [num_windows, horizon, ...]
        starts = torch.arange(num_windows, device=self.device).unsqueeze(1)
        offsets = torch.arange(horizon, device=self.device).unsqueeze(0)
        win_idx = starts + offsets

        obs_seq = tensor_ds.obs[win_idx]
        act_seq = tensor_ds.actions[win_idx]
        next_obs_seq = tensor_ds.next_obs[win_idx]
        rew_seq = tensor_ds.rewards[win_idx]
        done_seq = tensor_ds.dones[win_idx]

        self.model.train()
        loss_history: list[float] = []
        last_metrics: dict[str, float] = {}
        eff_batch = max(1, min(batch_size, num_windows))

        for _ in range(epochs):
            perm = torch.randperm(num_windows, device=self.device)
            epoch_loss = 0.0
            epoch_consistency = 0.0
            epoch_reward = 0.0
            epoch_done = 0.0
            batches = 0

            for start in range(0, num_windows, eff_batch):
                idx = perm[start : start + eff_batch]
                loss, metrics = self._compute_batch_loss(
                    obs_seq=obs_seq[idx],
                    act_seq=act_seq[idx],
                    next_obs_seq=next_obs_seq[idx],
                    rew_seq=rew_seq[idx],
                    done_seq=done_seq[idx],
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                epoch_loss += metrics["total_loss"]
                epoch_consistency += metrics["consistency_loss"]
                epoch_reward += metrics["reward_loss"]
                epoch_done += metrics["done_loss"]
                batches += 1

            denom = max(1, batches)
            avg_loss = epoch_loss / denom
            loss_history.append(avg_loss)
            last_metrics = {
                "total_loss": avg_loss,
                "consistency_loss": epoch_consistency / denom,
                "reward_loss": epoch_reward / denom,
                "done_loss": epoch_done / denom,
            }

        self.model.eval()
        return {
            "epochs": epochs,
            "num_transitions": n,
            "rollout_horizon": horizon,
            "initial_loss": loss_history[0],
            "final_loss": loss_history[-1],
            "loss_history": loss_history,
            "final_metrics": last_metrics,
        }

    def save_checkpoint(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        """Save the trained model checkpoint to disk."""
        return save_checkpoint(self.model, path, metadata=metadata)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple[LatentWorldModel, dict[str, Any]]:
        """Load a saved LatentWorldModel checkpoint from disk."""
        return load_checkpoint(path, device=device)
