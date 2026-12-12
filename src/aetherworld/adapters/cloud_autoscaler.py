"""Cloud microservice autoscaling simulator with chaos shock injection."""

from __future__ import annotations

from typing import Any

import numpy as np

from aetherworld.adapters.base import WorldAdapter


class CloudAutoscaleEnv(WorldAdapter):
    """Simulates microservice traffic, queueing, p99 latency, and replica scaling.

    Observation vector (obs_dim = 6):
        0: arrival_rate (requests / sec)
        1: queue_depth (queued requests)
        2: p99_latency_ms (milliseconds)
        3: active_replicas (healthy active containers)
        4: cpu_utilization (ratio in [0, 2+])
        5: compute_cost (per-step dollar/unit cost)

    Action vector (action_dim = 1):
        0: continuous scaling signal in [-1.0, 1.0], mapped to integer delta replicas
           in [-max_scale_step, +max_scale_step].
    """

    name: str = "cloud-autoscaler"
    description: str = (
        "Microservice autoscaling simulator tracking arrival rate, queue depth, "
        "p99 latency, active replicas, utilization, and compute cost."
    )

    OBS_FIELDS: tuple[str, ...] = (
        "arrival_rate",
        "queue_depth",
        "p99_latency_ms",
        "active_replicas",
        "cpu_utilization",
        "compute_cost",
    )

    SHOCK_CATALOG: dict[str, str] = {
        "flash_crowd_5x": "Sudden 5x surge in incoming request arrival rate.",
        "node_outage_50pct": "Abrupt 50% loss of active container replicas and capacity cap.",
        "telemetry_noise": "Corrupts reported observations with high-variance sensor noise.",
    }

    def __init__(
        self,
        max_steps: int = 200,
        min_replicas: int = 1,
        max_replicas: int = 50,
        max_scale_step: int = 4,
        capacity_per_replica: float = 55.0,
        base_arrival_rate: float = 220.0,
        base_latency_ms: float = 18.0,
        sla_latency_ms: float = 200.0,
        cost_per_replica: float = 0.08,
    ) -> None:
        self.max_steps = max_steps
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.max_scale_step = max_scale_step
        self.capacity_per_replica = capacity_per_replica
        self.base_arrival_rate = base_arrival_rate
        self.base_latency_ms = base_latency_ms
        self.sla_latency_ms = sla_latency_ms
        self.cost_per_replica = cost_per_replica

        self._rng = np.random.default_rng(0)
        self._step_count = 0
        self._phase = 0.0
        self._arrival_rate = base_arrival_rate
        self._queue_depth = 0.0
        self._p99_latency_ms = base_latency_ms
        self._active_replicas = 5
        self._cpu_utilization = 0.5
        self._compute_cost = 5 * cost_per_replica
        self._active_shocks: dict[str, dict[str, Any]] = {}

    @property
    def obs_dim(self) -> int:
        return len(self.OBS_FIELDS)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def available_shocks(self) -> dict[str, str]:
        return dict(self.SHOCK_CATALOG)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._phase = float(self._rng.uniform(0.0, 2.0 * np.pi))
        self._active_shocks.clear()

        self._active_replicas = int(np.clip(round(self.base_arrival_rate / (self.capacity_per_replica * 0.7)), self.min_replicas, self.max_replicas))
        self._arrival_rate = float(self.base_arrival_rate + self._rng.normal(0.0, 10.0))
        self._arrival_rate = max(10.0, self._arrival_rate)
        self._queue_depth = 0.0
        self._update_derived_metrics(delta_replicas=0)

        return self._get_obs(), self._build_info(sla_violation=False, dropped=0.0)

    def step(
        self, action: np.ndarray | list[float] | float
    ) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if act_arr.size != self.action_dim:
            raise ValueError(f"Expected action of size {self.action_dim}, got {act_arr.size}")

        clipped_action = float(np.clip(act_arr[0], -1.0, 1.0))
        delta_replicas = int(np.round(clipped_action * self.max_scale_step))

        self._step_count += 1

        # Determine effective replica cap if node_outage_50pct is active
        effective_max_replicas = self.max_replicas
        if "node_outage_50pct" in self._active_shocks:
            outage_cfg = self._active_shocks["node_outage_50pct"]
            outage_fraction = float(outage_cfg.get("outage_fraction", 0.5))
            effective_max_replicas = max(
                self.min_replicas, int(np.floor(self.max_replicas * (1.0 - outage_fraction)))
            )

        prev_replicas = self._active_replicas
        self._active_replicas = int(
            np.clip(prev_replicas + delta_replicas, self.min_replicas, effective_max_replicas)
        )
        actual_delta = self._active_replicas - prev_replicas

        # Nominal traffic with smooth diurnal wave and stochastic jitter
        diurnal = 1.0 + 0.25 * np.sin(self._phase + 0.08 * self._step_count)
        noise = float(self._rng.normal(0.0, 12.0))
        nominal_rate = max(15.0, self.base_arrival_rate * diurnal + noise)

        # Apply flash crowd multiplier if active
        traffic_mult = 1.0
        if "flash_crowd_5x" in self._active_shocks:
            traffic_mult *= float(self._active_shocks["flash_crowd_5x"].get("multiplier", 5.0))

        self._arrival_rate = float(nominal_rate * traffic_mult)

        # Service capacity & queue dynamics
        total_capacity = max(1.0, self._active_replicas * self.capacity_per_replica)
        net_backlog = self._queue_depth + self._arrival_rate - total_capacity
        self._queue_depth = float(np.clip(net_backlog, 0.0, 5000.0))
        dropped = max(0.0, net_backlog - 5000.0)

        self._update_derived_metrics(delta_replicas=actual_delta)

        # Tick down finite-duration shocks
        self._tick_shocks()

        sla_violation = self._p99_latency_ms > self.sla_latency_ms
        latency_penalty = max(0.0, (self._p99_latency_ms - self.sla_latency_ms) / 100.0)
        queue_penalty = 0.002 * self._queue_depth
        thrash_penalty = 0.05 * abs(actual_delta)
        drop_penalty = 0.01 * dropped
        reward = -float(self._compute_cost + latency_penalty + queue_penalty + thrash_penalty + drop_penalty)

        done = self._step_count >= self.max_steps
        return self._get_obs(), reward, done, self._build_info(sla_violation=sla_violation, dropped=dropped)

    def inject_shock(self, shock_config: dict[str, Any] | str) -> dict[str, Any]:
        """Inject a chaos shock into the running environment.

        Supported shock types:
            - ``flash_crowd_5x``: multiplies arrival rate by ``multiplier`` (default 5.0).
            - ``node_outage_50pct``: immediately drops active replicas by ``outage_fraction``
              (default 0.5) and caps maximum healthy replicas during the outage.
            - ``telemetry_noise``: adds Gaussian noise with scale ``noise_std`` (default 0.25)
              to returned observations.
            - ``clear``: clears all active shocks.
        """
        if isinstance(shock_config, str):
            cfg: dict[str, Any] = {"type": shock_config}
        elif isinstance(shock_config, dict):
            cfg = dict(shock_config)
        else:
            raise TypeError(f"shock_config must be dict or str, got {type(shock_config).__name__}")

        shock_type = str(cfg.get("type", "")).strip()
        if shock_type == "clear":
            self._active_shocks.clear()
            return {"cleared": True, "active_shocks": []}

        if shock_type not in self.SHOCK_CATALOG:
            raise ValueError(
                f"Unknown shock '{shock_type}'. Supported shocks: {sorted(self.SHOCK_CATALOG)}"
            )

        remaining = cfg.get("duration")
        entry: dict[str, Any] = {
            "type": shock_type,
            "remaining_steps": int(remaining) if remaining is not None else None,
        }

        if shock_type == "flash_crowd_5x":
            multiplier = float(cfg.get("multiplier", 5.0))
            entry["multiplier"] = multiplier
            self._active_shocks[shock_type] = entry
        elif shock_type == "node_outage_50pct":
            outage_fraction = float(np.clip(cfg.get("outage_fraction", 0.5), 0.05, 0.95))
            entry["outage_fraction"] = outage_fraction
            self._active_shocks[shock_type] = entry
            # Apply immediate node loss to currently running replicas
            surviving = int(np.floor(self._active_replicas * (1.0 - outage_fraction)))
            self._active_replicas = max(self.min_replicas, surviving)
            self._update_derived_metrics(delta_replicas=0)
        elif shock_type == "telemetry_noise":
            noise_std = float(cfg.get("noise_std", 0.25))
            entry["noise_std"] = noise_std
            self._active_shocks[shock_type] = entry

        return {
            "injected": shock_type,
            "active_shocks": list(self._active_shocks.keys()),
            "active_replicas": self._active_replicas,
        }

    def _update_derived_metrics(self, delta_replicas: int) -> None:
        total_capacity = max(1.0, self._active_replicas * self.capacity_per_replica)
        demand = self._arrival_rate + 0.5 * self._queue_depth
        self._cpu_utilization = float(np.clip(demand / total_capacity, 0.0, 3.0))

        # Nonlinear queueing delay + utilization tail effect
        queue_delay_ms = (self._queue_depth / total_capacity) * 280.0
        util_tail_ms = 22.0 * (max(0.0, self._cpu_utilization - 0.55) ** 2) * 10.0
        scale_jitter_ms = 4.0 * abs(delta_replicas)
        self._p99_latency_ms = float(
            np.clip(self.base_latency_ms + queue_delay_ms + util_tail_ms + scale_jitter_ms, 5.0, 5000.0)
        )
        self._compute_cost = float(self._active_replicas * self.cost_per_replica)

    def _tick_shocks(self) -> None:
        expired = []
        for name, cfg in self._active_shocks.items():
            rem = cfg.get("remaining_steps")
            if rem is not None:
                rem -= 1
                cfg["remaining_steps"] = rem
                if rem <= 0:
                    expired.append(name)
        for name in expired:
            del self._active_shocks[name]

    def _get_obs(self) -> np.ndarray:
        obs = np.array(
            [
                self._arrival_rate,
                self._queue_depth,
                self._p99_latency_ms,
                float(self._active_replicas),
                self._cpu_utilization,
                self._compute_cost,
            ],
            dtype=np.float32,
        )
        if "telemetry_noise" in self._active_shocks:
            noise_std = float(self._active_shocks["telemetry_noise"].get("noise_std", 0.25))
            rel_noise = self._rng.normal(0.0, noise_std, size=obs.shape).astype(np.float32)
            obs = np.maximum(0.0, obs * (1.0 + rel_noise)).astype(np.float32)
        return obs

    def _build_info(self, sla_violation: bool, dropped: float) -> dict[str, Any]:
        return {
            "step": self._step_count,
            "arrival_rate": self._arrival_rate,
            "queue_depth": self._queue_depth,
            "p99_latency_ms": self._p99_latency_ms,
            "active_replicas": self._active_replicas,
            "cpu_utilization": self._cpu_utilization,
            "compute_cost": self._compute_cost,
            "sla_violation": sla_violation,
            "dropped_requests": dropped,
            "active_shocks": list(self._active_shocks.keys()),
        }
