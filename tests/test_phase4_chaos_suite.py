"""Phase 4 unit tests for Zero-Shot Chaos Suite and benchmark CLI."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aetherworld.adapters import CloudAutoscaleEnv
from aetherworld.baselines import ReactiveHPABaseline, collect_transitions
from aetherworld.benchmarks import (
    CHAOS_SCENARIOS,
    CONTROLLER_NAMES,
    format_chaos_markdown,
    run_zero_shot_chaos_suite,
)
from aetherworld.cli import main as cli_main
from aetherworld.models import LatentWorldModel, WorldModelTrainer


def test_run_zero_shot_chaos_suite_and_markdown() -> None:
    torch.manual_seed(0)
    env = CloudAutoscaleEnv(max_steps=40)
    dataset = collect_transitions(env, ReactiveHPABaseline(), num_steps=120, seed=3)

    model = LatentWorldModel(obs_dim=env.obs_dim, action_dim=env.action_dim, latent_dim=16, hidden_dim=64)
    trainer = WorldModelTrainer(model=model, lr=2e-3, rollout_horizon=3)
    trainer.train(dataset, epochs=4, batch_size=32)

    results = run_zero_shot_chaos_suite(
        world_model=model,
        episodes_per_scenario=1,
        train_ppo_steps=64,
        seed=42,
        episode_steps=25,
        shock_step=10,
        horizon=6,
        num_candidates=32,
        num_elites=8,
        iterations=2,
    )

    assert tuple(results.keys()) == CHAOS_SCENARIOS
    for scenario in CHAOS_SCENARIOS:
        ctrl_map = results[scenario]
        assert tuple(ctrl_map.keys()) == CONTROLLER_NAMES
        for ctrl_name in CONTROLLER_NAMES:
            metrics = ctrl_map[ctrl_name]
            assert set(metrics.keys()) == {
                "mean_return",
                "sla_violation_rate",
                "mean_replicas",
                "mean_p99_ms",
            }
            assert np.isfinite(metrics["mean_return"])
            assert 0.0 <= metrics["sla_violation_rate"] <= 1.0
            assert metrics["mean_replicas"] >= 1.0
            assert metrics["mean_p99_ms"] > 0.0

    md = format_chaos_markdown(results)
    assert "| Scenario | Controller | Mean Return |" in md
    for scenario in CHAOS_SCENARIOS:
        assert scenario in md
    for ctrl_name in CONTROLLER_NAMES:
        assert ctrl_name in md


def test_cli_benchmark_execution(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "benchmark",
            "--steps",
            "120",
            "--epochs",
            "2",
            "--episodes",
            "1",
            "--ppo-steps",
            "64",
            "--episode-steps",
            "25",
            "--candidates",
            "32",
            "--latent-dim",
            "16",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Zero-Shot Chaos Suite" in out
    assert "ReactiveHPA" in out
    assert "NominalPPO" in out
    assert "AetherWorldMPC" in out
    assert "flash_crowd_5x" in out
    assert "node_outage_50pct" in out
    assert "telemetry_noise" in out
