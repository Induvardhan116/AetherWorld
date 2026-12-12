"""Phase 1 unit tests for adapters, baselines, and starter CLI."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from aetherworld.adapters import CloudAutoscaleEnv, CSVTrajectoryLoader, TrajectoryDataset
from aetherworld.baselines import PPOAgent, ReactiveHPABaseline, collect_transitions
from aetherworld.cli import main as cli_main


def test_cloud_autoscale_deterministic_reset_and_step() -> None:
    env_a = CloudAutoscaleEnv()
    env_b = CloudAutoscaleEnv()

    obs_a0, info_a0 = env_a.reset(seed=123)
    obs_b0, info_b0 = env_b.reset(seed=123)

    assert obs_a0.shape == (env_a.obs_dim,)
    assert obs_a0.dtype == np.float32
    np.testing.assert_allclose(obs_a0, obs_b0)
    assert info_a0["active_replicas"] == info_b0["active_replicas"]

    actions = [0.0, 0.5, -0.25, 1.0, 0.0]
    for act in actions:
        next_a, rew_a, done_a, _ = env_a.step([act])
        next_b, rew_b, done_b, _ = env_b.step([act])
        np.testing.assert_allclose(next_a, next_b)
        assert rew_a == pytest.approx(rew_b)
        assert done_a is done_b


def test_cloud_autoscale_flash_crowd_5x_shock() -> None:
    nominal_env = CloudAutoscaleEnv()
    shock_env = CloudAutoscaleEnv()

    nominal_env.reset(seed=7)
    shock_env.reset(seed=7)

    # Advance a couple nominal steps
    for _ in range(3):
        nominal_env.step([0.0])
        shock_env.step([0.0])

    shock_env.inject_shock({"type": "flash_crowd_5x"})

    nom_obs, nom_rew, _, nom_info = nominal_env.step([0.0])
    shk_obs, shk_rew, _, shk_info = shock_env.step([0.0])

    # Arrival rate should jump ~5x and drive up queue depth & p99 latency
    assert shk_info["arrival_rate"] > 4.0 * nom_info["arrival_rate"]
    assert shk_obs[0] > 4.0 * nom_obs[0]
    assert shk_obs[1] > nom_obs[1]
    assert shk_obs[2] > nom_obs[2]
    assert shk_rew < nom_rew


def test_cloud_autoscale_node_outage_50pct_shock() -> None:
    env = CloudAutoscaleEnv(base_arrival_rate=440.0)
    obs_init, info_init = env.reset(seed=99)
    initial_replicas = info_init["active_replicas"]
    assert initial_replicas >= 4

    shock_result = env.inject_shock({"type": "node_outage_50pct"})
    assert shock_result["injected"] == "node_outage_50pct"

    after_obs, _, _, after_info = env.step([0.0])
    assert after_info["active_replicas"] <= max(1, initial_replicas // 2)
    assert after_obs[3] < obs_init[3]
    assert after_obs[4] > obs_init[4]  # utilization increases after losing half the nodes


def test_csv_trajectory_loader_parsing_and_validation(tmp_path: Path) -> None:
    csv_file = tmp_path / "telemetry.csv"
    csv_file.write_text(
        "\n".join(
            [
                "state_cpu,state_mem,state_lat,action_scale,reward",
                "0.40,0.50,20.0,0.0,-0.2",
                "0.60,0.55,35.0,0.5,-0.3",
                "0.80,0.60,90.0,1.0,-0.8",
                "0.55,0.52,28.0,-0.25,-0.25",
            ]
        ),
        encoding="utf-8",
    )

    loader = CSVTrajectoryLoader(normalize=True)
    dataset = loader.load(csv_file)

    assert isinstance(dataset, TrajectoryDataset)
    assert len(dataset) == 3
    assert dataset.obs_dim == 3
    assert dataset.action_dim == 1
    assert dataset.obs.shape == (3, 3)
    assert dataset.actions.shape == (3, 1)
    assert dataset.next_obs.shape == (3, 3)
    assert dataset.rewards.shape == (3,)
    assert dataset.dones.shape == (3,)
    assert bool(dataset.dones[-1]) is True
    assert dataset.metadata["normalized"] is True

    # Normalized observations should have ~0 mean across rows
    np.testing.assert_allclose(dataset.obs.mean(axis=0), np.zeros(3), atol=1e-5)

    # Tensor conversion preserves shapes
    tensor_ds = dataset.to_tensors()
    assert isinstance(tensor_ds.obs, torch.Tensor)
    assert tensor_ds.obs.shape == (3, 3)

    # Validation error when required columns are missing
    bad_csv = tmp_path / "bad_telemetry.csv"
    bad_csv.write_text("state_cpu,reward\n0.5,-0.1\n0.6,-0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="action_\\*"):
        loader.load(bad_csv)

    # Validation error when TrajectoryDataset has mismatched shapes
    with pytest.raises(ValueError, match="Length mismatch"):
        TrajectoryDataset(
            obs=np.zeros((4, 3), dtype=np.float32),
            actions=np.zeros((3, 1), dtype=np.float32),
            next_obs=np.zeros((4, 3), dtype=np.float32),
            rewards=np.zeros((4,), dtype=np.float32),
            dones=np.zeros((4,), dtype=bool),
        )


def test_reactive_hpa_baseline_scaling_rules() -> None:
    hpa = ReactiveHPABaseline(target_utilization=0.70, target_latency_ms=150.0, tolerance=0.10)

    # Nominal observation within tolerance -> no scaling
    nominal_obs = np.array([220.0, 0.0, 25.0, 6.0, 0.70, 0.48], dtype=np.float32)
    np.testing.assert_allclose(hpa.select_action(nominal_obs), np.array([0.0], dtype=np.float32))

    # High utilization & high p99 latency -> positive scale-up action
    overloaded_obs = np.array([900.0, 300.0, 320.0, 6.0, 1.40, 0.48], dtype=np.float32)
    up_action = hpa.select_action(overloaded_obs)
    assert up_action.shape == (1,)
    assert up_action[0] > 0.0

    # Very low utilization & low latency -> negative scale-down action
    underloaded_obs = np.array([40.0, 0.0, 18.0, 10.0, 0.15, 0.80], dtype=np.float32)
    down_action = hpa.select_action(underloaded_obs)
    assert down_action.shape == (1,)
    assert down_action[0] < 0.0


def test_ppo_agent_forward_update_and_collect_transitions() -> None:
    env = CloudAutoscaleEnv(max_steps=40)
    agent = PPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, hidden_dim=32)

    # Forward pass check
    sample_obs = torch.randn(4, env.obs_dim)
    mean, std, value = agent.forward(sample_obs)
    assert mean.shape == (4, env.action_dim)
    assert std.shape == (4, env.action_dim)
    assert value.shape == (4,)

    # Collect transitions check
    dataset = collect_transitions(env, agent, num_steps=48, seed=11)
    assert isinstance(dataset, TrajectoryDataset)
    assert len(dataset) == 48
    assert dataset.obs.shape == (48, env.obs_dim)
    assert dataset.actions.shape == (48, env.action_dim)
    assert dataset.next_obs.shape == (48, env.obs_dim)
    assert dataset.rewards.shape == (48,)
    assert dataset.dones.shape == (48,)

    # PPO update check
    metrics = agent.update(dataset, epochs=2, batch_size=16)
    assert set(metrics.keys()) == {"policy_loss", "value_loss", "entropy", "total_loss"}
    for val in metrics.values():
        assert np.isfinite(val)


def test_cli_info_and_baseline_eval(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["info"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "cloud-autoscaler" in captured.out
    assert "flash_crowd_5x" in captured.out
    assert "node_outage_50pct" in captured.out

    # Also verify installed console script if present in the active Python environment
    exe_candidate = Path(sys.executable).parent / ("aether-mpc.exe" if sys.platform == "win32" else "aether-mpc")
    cli_bin = str(exe_candidate) if exe_candidate.is_file() else shutil.which("aether-mpc")
    if cli_bin is not None:
        proc = subprocess.run([cli_bin, "info"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        assert "flash_crowd_5x" in proc.stdout

    eval_code = cli_main(["baseline-eval", "--steps", "40", "--shock", "node_outage_50pct", "--shock-step", "10"])
    assert eval_code == 0
