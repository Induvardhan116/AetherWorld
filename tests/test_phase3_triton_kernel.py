"""Phase 3 unit tests for TritonRolloutEngine, fallback parity, MPC integration, and latency benchmark."""

from __future__ import annotations

import numpy as np
import torch

from aetherworld.adapters import CloudAutoscaleEnv
from aetherworld.benchmarks import benchmark_rollout_latency, format_benchmark_markdown
from aetherworld.kernels import TritonRolloutEngine, make_rollout_fn
from aetherworld.models import LatentWorldModel
from aetherworld.planner import ParallelMPCPlanner


def test_triton_rollout_engine_cpu_fallback_and_parity() -> None:
    torch.manual_seed(0)
    model = LatentWorldModel(obs_dim=6, action_dim=1, latent_dim=32, hidden_dim=128)
    model.eval()

    engine = TritonRolloutEngine(world_model=model, prefer_triton=True)
    assert engine.backend_name == "pytorch_fallback"

    rollout_fn = make_rollout_fn(model, prefer_triton=True)
    assert getattr(rollout_fn, "backend_name", None) == "pytorch_fallback"

    num_candidates = 64
    horizon = 12
    action_sequences = torch.randn(num_candidates, horizon, 1)

    for z_0 in (
        torch.randn(32),
        torch.randn(1, 32),
        torch.randn(num_candidates, 32),
    ):
        with torch.no_grad():
            ref_latents, ref_returns = model.rollout_latent(z_0, action_sequences)
            eng_latents, eng_returns = rollout_fn(z_0, action_sequences)

        assert eng_latents.shape == (num_candidates, horizon, 32)
        assert eng_returns.shape == (num_candidates,)
        torch.testing.assert_close(eng_latents, ref_latents)
        torch.testing.assert_close(eng_returns, ref_returns)


def test_triton_rollout_integrates_with_mpc_planner() -> None:
    torch.manual_seed(7)
    env = CloudAutoscaleEnv(max_steps=50)
    model = LatentWorldModel(obs_dim=env.obs_dim, action_dim=env.action_dim, latent_dim=24, hidden_dim=64)
    rollout_fn = make_rollout_fn(model, prefer_triton=True)

    planner = ParallelMPCPlanner(
        model=model,
        horizon=10,
        num_candidates=64,
        num_elites=8,
        iterations=3,
        action_bounds=env.action_bounds,
        rollout_fn=rollout_fn,
        seed=42,
    )

    obs, _ = env.reset(seed=42)
    action = planner.select_action(obs)
    assert action.shape == (env.action_dim,)
    assert action.dtype == np.float32
    assert np.all(action >= -1.0) and np.all(action <= 1.0)


def test_benchmark_rollout_latency_and_markdown() -> None:
    torch.manual_seed(11)
    model = LatentWorldModel(obs_dim=6, action_dim=1, latent_dim=16, hidden_dim=64)

    results = benchmark_rollout_latency(
        world_model=model,
        batch_sizes=(16, 64),
        horizon=8,
        warmup=2,
        iters=5,
    )

    assert len(results) == 4  # 2 batch sizes x 2 backends
    for row in results:
        assert row["mean_ms"] > 0.0
        assert row["p95_ms"] >= row["mean_ms"] or np.isclose(row["p95_ms"], row["mean_ms"], rtol=0.5)
        assert row["trajectories_per_sec"] > 0.0
        assert row["backend"] in {"pytorch_reference", "pytorch_fallback", "triton"}

    md = format_benchmark_markdown(results)
    assert "| Batch Size |" in md
    assert "pytorch_reference" in md
    assert "pytorch_fallback" in md
