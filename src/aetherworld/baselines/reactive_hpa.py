"""Rule-based Kubernetes Horizontal Pod Autoscaler (HPA) baseline."""

from __future__ import annotations

import math

import numpy as np


class ReactiveHPABaseline:
    """Threshold auto-scaler mirroring Kubernetes HPA utilization and latency rules.

    Computes desired replicas using the standard HPA ratio formula:
        desired_replicas = ceil(current_replicas * (metric / target))
    across both CPU utilization and p99 latency, respecting a deadband tolerance
    and step-size bounds.
    """

    def __init__(
        self,
        target_utilization: float = 0.70,
        target_latency_ms: float = 150.0,
        tolerance: float = 0.10,
        max_scale_step: int = 4,
        min_replicas: int = 1,
        max_replicas: int = 50,
        latency_idx: int = 2,
        replicas_idx: int = 3,
        utilization_idx: int = 4,
    ) -> None:
        self.target_utilization = target_utilization
        self.target_latency_ms = target_latency_ms
        self.tolerance = tolerance
        self.max_scale_step = max_scale_step
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.latency_idx = latency_idx
        self.replicas_idx = replicas_idx
        self.utilization_idx = utilization_idx

    def select_action(self, obs: np.ndarray) -> np.ndarray:
        """Return normalized scaling action in [-1.0, 1.0] from an observation vector."""
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        current_replicas = max(self.min_replicas, int(round(float(obs_arr[self.replicas_idx]))))
        utilization = float(obs_arr[self.utilization_idx])
        p99_latency_ms = float(obs_arr[self.latency_idx])

        util_ratio = utilization / max(self.target_utilization, 1e-6)
        latency_ratio = p99_latency_ms / max(self.target_latency_ms, 1e-6)

        # Trigger scaling if either metric breaches the HPA tolerance deadband
        effective_ratio = 1.0
        if abs(util_ratio - 1.0) > self.tolerance:
            effective_ratio = util_ratio
        if latency_ratio > (1.0 + self.tolerance):
            effective_ratio = max(effective_ratio, latency_ratio)

        if effective_ratio == 1.0:
            return np.array([0.0], dtype=np.float32)

        desired_replicas = int(math.ceil(current_replicas * effective_ratio))
        desired_replicas = int(np.clip(desired_replicas, self.min_replicas, self.max_replicas))
        delta = desired_replicas - current_replicas
        action_val = float(np.clip(delta / max(self.max_scale_step, 1), -1.0, 1.0))
        return np.array([action_val], dtype=np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.select_action(obs)
