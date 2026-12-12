"""Zero-shot chaos evaluation suite comparing ReactiveHPA, NominalPPO, and AetherWorldMPC."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from aetherworld.adapters.cloud_autoscaler import CloudAutoscaleEnv
from aetherworld.baselines.ppo_agent import PPOAgent, collect_transitions
from aetherworld.baselines.reactive_hpa import ReactiveHPABaseline
from aetherworld.kernels.triton_rollout import make_rollout_fn
from aetherworld.models.latent_dynamics import LatentWorldModel
from aetherworld.planner.mpc_planner import ParallelMPCPlanner

CHAOS_SCENARIOS: tuple[str, ...] = (
    "nominal",
    "flash_crowd_5x",
    "node_outage_50pct",
    "telemetry_noise",
)

CONTROLLER_NAMES: tuple[str, ...] = (
    "ReactiveHPA",
    "NominalPPO",
    "AetherWorldMPC",
)


def _train_nominal_ppo(
    obs_dim: int,
    action_dim: int,
    total_steps: int,
    seed: int,
    episode_steps: int,
) -> PPOAgent:
    """Train a compact PPO baseline solely on nominal CloudAutoscaleEnv dynamics."""
    torch.manual_seed(seed)
    env = CloudAutoscaleEnv(max_steps=episode_steps)
    agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=64, lr=3e-4)

    chunk_size = max(1, min(256, total_steps))
    remaining = max(1, total_steps)
    rollout_idx = 0

    while remaining > 0:
        steps_now = min(chunk_size, remaining)
        dataset = collect_transitions(
            env=env,
            policy=agent,
            num_steps=steps_now,
            seed=seed + rollout_idx * 17,
        )
        agent.update(dataset, epochs=4, batch_size=min(64, len(dataset)))
        remaining -= steps_now
        rollout_idx += 1

    agent.eval()
    return agent


def _evaluate_policy_episode(
    env: CloudAutoscaleEnv,
    policy: Any,
    steps: int,
    seed: int,
    scenario: str,
    shock_step: int,
) -> dict[str, float]:
    obs, _ = env.reset(seed=seed)
    total_return = 0.0
    sla_violations = 0
    replicas_sum = 0.0
    latency_sum = 0.0
    steps_taken = 0

    for t in range(steps):
        if scenario != "nominal" and t == shock_step:
            env.inject_shock({"type": scenario})

        if isinstance(policy, PPOAgent):
            action = policy.select_action(obs, deterministic=True)
        else:
            action = policy.select_action(obs)

        obs, reward, done, info = env.step(action)
        total_return += float(reward)
        replicas_sum += float(info["active_replicas"])
        latency_sum += float(info["p99_latency_ms"])
        if info["sla_violation"]:
            sla_violations += 1
        steps_taken += 1

        if done:
            break

    denom = max(1, steps_taken)
    return {
        "return": total_return,
        "sla_violation_rate": sla_violations / denom,
        "mean_replicas": replicas_sum / denom,
        "mean_p99_ms": latency_sum / denom,
    }


def run_zero_shot_chaos_suite(
    world_model: LatentWorldModel,
    episodes_per_scenario: int = 5,
    train_ppo_steps: int = 1500,
    seed: int = 42,
    episode_steps: int = 100,
    shock_step: int = 25,
    horizon: int = 12,
    num_candidates: int = 128,
    num_elites: int = 16,
    iterations: int = 3,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate ReactiveHPA, NominalPPO, and AetherWorldMPC across zero-shot shocks.

    None of the evaluated controllers are fine-tuned on the chaos shocks.

    Returns:
        Nested dictionary ``results[scenario][controller]`` containing
        ``mean_return``, ``sla_violation_rate``, ``mean_replicas``, and ``mean_p99_ms``.
    """
    if episodes_per_scenario <= 0:
        raise ValueError(f"episodes_per_scenario must be positive, got {episodes_per_scenario}")

    world_model.eval()
    eval_env = CloudAutoscaleEnv(max_steps=episode_steps)

    hpa = ReactiveHPABaseline()
    ppo = _train_nominal_ppo(
        obs_dim=eval_env.obs_dim,
        action_dim=eval_env.action_dim,
        total_steps=train_ppo_steps,
        seed=seed,
        episode_steps=episode_steps,
    )
    rollout_fn = make_rollout_fn(world_model, prefer_triton=True)
    mpc = ParallelMPCPlanner(
        model=world_model,
        horizon=horizon,
        num_candidates=num_candidates,
        num_elites=num_elites,
        iterations=iterations,
        action_bounds=eval_env.action_bounds,
        rollout_fn=rollout_fn,
        seed=seed,
    )

    controllers: dict[str, Any] = {
        "ReactiveHPA": hpa,
        "NominalPPO": ppo,
        "AetherWorldMPC": mpc,
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for sc_idx, scenario in enumerate(CHAOS_SCENARIOS):
        scenario_res: dict[str, dict[str, float]] = {}
        for ctrl_name, policy in controllers.items():
            ep_metrics: list[dict[str, float]] = []
            for ep in range(episodes_per_scenario):
                ep_seed = seed + sc_idx * 100 + ep
                ep_metrics.append(
                    _evaluate_policy_episode(
                        env=eval_env,
                        policy=policy,
                        steps=episode_steps,
                        seed=ep_seed,
                        scenario=scenario,
                        shock_step=shock_step,
                    )
                )

            n = len(ep_metrics)
            scenario_res[ctrl_name] = {
                "mean_return": float(sum(m["return"] for m in ep_metrics) / n),
                "sla_violation_rate": float(
                    sum(m["sla_violation_rate"] for m in ep_metrics) / n
                ),
                "mean_replicas": float(sum(m["mean_replicas"] for m in ep_metrics) / n),
                "mean_p99_ms": float(sum(m["mean_p99_ms"] for m in ep_metrics) / n),
            }
        results[scenario] = scenario_res

    return results


def format_chaos_markdown(results: dict[str, dict[str, dict[str, float]]]) -> str:
    """Format zero-shot chaos suite evaluation metrics as a Markdown comparison table."""
    lines = [
        "| Scenario | Controller | Mean Return | SLA Violation Rate | Mean Replicas | Mean p99 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for scenario, ctrl_map in results.items():
        for ctrl_name, metrics in ctrl_map.items():
            sla_pct = 100.0 * float(metrics["sla_violation_rate"])
            lines.append(
                f"| {scenario} | {ctrl_name} | {metrics['mean_return']:.2f} "
                f"| {sla_pct:.1f}% | {metrics['mean_replicas']:.2f} "
                f"| {metrics['mean_p99_ms']:.1f} |"
            )
    return "\n".join(lines)
