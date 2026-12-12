"""Compact PyTorch Actor-Critic PPO baseline and transition collector."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from aetherworld.adapters.base import TrajectoryDataset, WorldAdapter


class PPOAgent(nn.Module):
    """Compact Actor-Critic Proximal Policy Optimization (PPO) agent."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        self.input_norm = nn.LayerNorm(obs_dim)
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute action mean, action std, and state value estimate."""
        normed = self.input_norm(obs)
        action_mean = self.actor_net(normed)
        action_std = torch.exp(self.log_std.clamp(-5.0, 2.0)).expand_as(action_mean)
        value = self.critic_net(normed).squeeze(-1)
        return action_mean, action_std, value

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sample or compute deterministic action in [-1.0, 1.0] for an observation."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)

        mean, std, _ = self.forward(obs_t)
        if deterministic:
            action = mean
        else:
            action = Normal(mean, std).sample()

        action = action.clamp(-1.0, 1.0)
        if single:
            return action.squeeze(0).cpu().numpy().astype(np.float32)
        return action.cpu().numpy().astype(np.float32)

    def __call__(self, obs: np.ndarray | torch.Tensor) -> Any:
        if isinstance(obs, torch.Tensor):
            return self.forward(obs)
        return self.select_action(obs)

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return log-probabilities, distribution entropy, and state values."""
        mean, std, values = self.forward(obs)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy, values

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = rewards.shape[0]
        advantages = torch.zeros(n, dtype=torch.float32, device=self.device)
        last_gae = torch.zeros((), dtype=torch.float32, device=self.device)
        not_done = (~dones).float()

        for t in reversed(range(n)):
            delta = rewards[t] + self.gamma * next_values[t] * not_done[t] - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * not_done[t] * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    def update(
        self,
        dataset: TrajectoryDataset,
        epochs: int = 4,
        batch_size: int = 64,
    ) -> dict[str, float]:
        """Run PPO clipped surrogate updates on a TrajectoryDataset."""
        tensor_ds = dataset.to_tensors(device=self.device)
        obs = tensor_ds.obs
        actions = tensor_ds.actions
        next_obs = tensor_ds.next_obs
        rewards = tensor_ds.rewards
        dones = tensor_ds.dones

        n = len(tensor_ds)
        if n == 0:
            raise ValueError("Cannot update PPOAgent on an empty TrajectoryDataset.")

        with torch.no_grad():
            old_log_probs, _, values = self.evaluate_actions(obs, actions)
            _, _, next_values = self.forward(next_obs)
            advantages, returns = self._compute_gae(rewards, dones, values, next_values)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_loss_acc = 0.0
        num_updates = 0

        eff_batch = max(1, min(batch_size, n))
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, eff_batch):
                idx = perm[start : start + eff_batch]
                log_probs, entropy, pred_values = self.evaluate_actions(obs[idx], actions[idx])

                ratios = torch.exp(log_probs - old_log_probs[idx])
                adv_batch = advantages[idx]
                surr1 = ratios * adv_batch
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_batch
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(pred_values, returns[idx])
                entropy_mean = entropy.mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy_mean.item())
                total_loss_acc += float(loss.item())
                num_updates += 1

        denom = max(1, num_updates)
        return {
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "entropy": total_entropy / denom,
            "total_loss": total_loss_acc / denom,
        }


def collect_transitions(
    env: WorldAdapter,
    policy: Any,
    num_steps: int,
    seed: int | None = None,
) -> TrajectoryDataset:
    """Roll out a policy in an environment for ``num_steps`` and return a TrajectoryDataset."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    next_obs_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[bool] = []

    obs, _ = env.reset(seed=seed)
    episode_idx = 0

    for _ in range(num_steps):
        if hasattr(policy, "select_action"):
            action = policy.select_action(obs)
        else:
            action = policy(obs)

        action_arr = np.asarray(action, dtype=np.float32).reshape(env.action_dim)
        next_obs, reward, done, _ = env.step(action_arr)

        obs_list.append(np.asarray(obs, dtype=np.float32))
        act_list.append(action_arr)
        next_obs_list.append(np.asarray(next_obs, dtype=np.float32))
        rew_list.append(float(reward))
        done_list.append(bool(done))

        if done:
            episode_idx += 1
            next_seed = None if seed is None else seed + episode_idx
            obs, _ = env.reset(seed=next_seed)
        else:
            obs = next_obs

    return TrajectoryDataset(
        obs=np.stack(obs_list, axis=0),
        actions=np.stack(act_list, axis=0),
        next_obs=np.stack(next_obs_list, axis=0),
        rewards=np.asarray(rew_list, dtype=np.float32),
        dones=np.asarray(done_list, dtype=bool),
        metadata={"adapter": getattr(env, "name", type(env).__name__), "num_steps": num_steps},
    )
