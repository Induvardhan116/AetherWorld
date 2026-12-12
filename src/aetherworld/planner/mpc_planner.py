"""Parallel Cross-Entropy Method (CEM) Model Predictive Control planner."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from aetherworld.models.latent_dynamics import LatentWorldModel

RolloutFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class ParallelMPCPlanner:
    """Model Predictive Control planner using parallel CEM optimization in latent space."""

    def __init__(
        self,
        model: LatentWorldModel,
        horizon: int = 12,
        num_candidates: int = 128,
        num_elites: int = 16,
        iterations: int = 3,
        action_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        momentum: float = 0.1,
        min_std: float = 0.05,
        rollout_fn: RolloutFn | None = None,
        seed: int | None = None,
    ) -> None:
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")
        if num_candidates <= 0:
            raise ValueError(f"num_candidates must be positive, got {num_candidates}")
        if not (1 <= num_elites <= num_candidates):
            raise ValueError(
                f"num_elites must be in [1, num_candidates], got {num_elites} vs {num_candidates}"
            )
        if iterations <= 0:
            raise ValueError(f"iterations must be positive, got {iterations}")

        self.model = model
        self.horizon = horizon
        self.num_candidates = num_candidates
        self.num_elites = num_elites
        self.iterations = iterations
        self.momentum = momentum
        self.min_std = min_std
        self.rollout_fn: RolloutFn = rollout_fn if rollout_fn is not None else model.rollout_latent

        self.device = next(model.parameters()).device
        self._generator: torch.Generator | None = None
        if seed is not None:
            self._generator = torch.Generator(device=self.device)
            self._generator.manual_seed(seed)

        if action_bounds is None:
            low_np = -np.ones(model.action_dim, dtype=np.float32)
            high_np = np.ones(model.action_dim, dtype=np.float32)
        else:
            low_np = np.asarray(action_bounds[0], dtype=np.float32).reshape(model.action_dim)
            high_np = np.asarray(action_bounds[1], dtype=np.float32).reshape(model.action_dim)

        self.action_low_np = low_np
        self.action_high_np = high_np
        self.action_low = torch.as_tensor(low_np, dtype=torch.float32, device=self.device)
        self.action_high = torch.as_tensor(high_np, dtype=torch.float32, device=self.device)
        self.last_plan_stats: dict[str, Any] = {}

    @torch.no_grad()
    def plan(self, obs: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Optimize an action sequence via CEM and return (first_action, plan_stats)."""
        self.model.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)

        z_0 = self.model.encode(obs_t).squeeze(0)
        mid = 0.5 * (self.action_low + self.action_high)
        half_span = 0.5 * (self.action_high - self.action_low)

        mean = mid.unsqueeze(0).expand(self.horizon, -1).clone()
        std = torch.clamp(half_span, min=self.min_std).unsqueeze(0).expand(self.horizon, -1).clone()

        initial_mean_return = 0.0
        initial_best_return = 0.0
        best_return = -float("inf")
        best_sequence = mean.clone()
        final_elite_mean = 0.0

        for it in range(self.iterations):
            noise = torch.randn(
                (self.num_candidates, self.horizon, self.model.action_dim),
                generator=self._generator,
                device=self.device,
                dtype=torch.float32,
            )
            candidates = mean.unsqueeze(0) + std.unsqueeze(0) * noise
            if it > 0:
                # Preserve current best sequence and mean for monotonic elitism
                candidates[0] = best_sequence
                if self.num_candidates > 1:
                    candidates[1] = mean
            candidates = torch.clamp(candidates, self.action_low, self.action_high)

            _, returns = self.rollout_fn(z_0, candidates)

            if it == 0:
                initial_mean_return = float(returns.mean().item())
                initial_best_return = float(returns.max().item())

            elite_vals, elite_idx = torch.topk(returns, k=self.num_elites, dim=0)
            elite_seqs = candidates[elite_idx]

            iter_best_val = float(elite_vals[0].item())
            if iter_best_val > best_return:
                best_return = iter_best_val
                best_sequence = elite_seqs[0].clone()

            final_elite_mean = float(elite_vals.mean().item())
            new_mean = elite_seqs.mean(dim=0)
            new_std = elite_seqs.std(dim=0, unbiased=False)

            mean = (1.0 - self.momentum) * new_mean + self.momentum * mean
            std = torch.clamp(
                (1.0 - self.momentum) * new_std + self.momentum * std,
                min=self.min_std,
            )

        selected = torch.clamp(mean[0], self.action_low, self.action_high)
        action_np = selected.detach().cpu().numpy().astype(np.float32)

        stats: dict[str, Any] = {
            "initial_mean_return": initial_mean_return,
            "initial_best_return": initial_best_return,
            "final_best_return": best_return,
            "final_elite_mean_return": final_elite_mean,
            "best_first_action": best_sequence[0].detach().cpu().numpy().astype(np.float32),
        }
        self.last_plan_stats = stats
        return action_np, stats

    def select_action(self, obs: np.ndarray) -> np.ndarray:
        """Select the optimal immediate control action for the current observation."""
        action, _ = self.plan(obs)
        return action

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.select_action(obs)
