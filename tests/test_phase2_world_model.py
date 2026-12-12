"""Phase 2 unit tests for LatentWorldModel, WorldModelTrainer, ParallelMPCPlanner, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from aetherworld.adapters import CloudAutoscaleEnv, TrajectoryDataset
from aetherworld.baselines import ReactiveHPABaseline, collect_transitions
from aetherworld.cli import main as cli_main
from aetherworld.models import LatentWorldModel, WorldModelTrainer, load_checkpoint
from aetherworld.planner import ParallelMPCPlanner


def test_latent_world_model_forward_and_rollout_shapes() -> None:
    model = LatentWorldModel(obs_dim=6, action_dim=1, latent_dim=32, hidden_dim=64)

    obs = torch.randn(4, 6)
    action = torch.randn(4, 1)

    z = model.encode(obs)
    assert z.shape == (4, 32)

    z_next, reward, done_prob = model.step_latent(z, action)
    assert z_next.shape == (4, 32)
    assert reward.shape == (4,)
    assert done_prob.shape == (4,)
    assert torch.all((done_prob >= 0.0) & (done_prob <= 1.0))

    z_fwd, rew_fwd, done_fwd = model.forward(obs, action)
    assert z_fwd.shape == (4, 32)
    assert rew_fwd.shape == (4,)
    assert done_fwd.shape == (4,)

    z_0 = z[0]  # (32,)
    action_sequences = torch.randn(128, 12, 1)
    pred_latents, cum_returns = model.rollout_latent(z_0, action_sequences)
    assert pred_latents.shape == (128, 12, 32)
    assert cum_returns.shape == (128,)
    assert torch.isfinite(pred_latents).all()
    assert torch.isfinite(cum_returns).all()


def test_world_model_trainer_loss_decreases_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    env = CloudAutoscaleEnv(max_steps=50)
    policy = ReactiveHPABaseline()
    dataset = collect_transitions(env, policy, num_steps=200, seed=7)

    model = LatentWorldModel(obs_dim=env.obs_dim, action_dim=env.action_dim, latent_dim=16, hidden_dim=64)
    trainer = WorldModelTrainer(model=model, lr=2e-3, rollout_horizon=4)

    history = trainer.train(dataset, epochs=10, batch_size=32)
    assert history["final_loss"] < history["initial_loss"]

    ckpt_path = tmp_path / "world_model.pt"
    trainer.save_checkpoint(ckpt_path, metadata={"tag": "phase2-test"})
    assert ckpt_path.is_file()

    loaded_model, meta = load_checkpoint(ckpt_path)
    assert meta["tag"] == "phase2-test"

    sample_obs = torch.as_tensor(dataset.obs[:5], dtype=torch.float32)
    sample_act = torch.as_tensor(dataset.actions[:5], dtype=torch.float32)
    with torch.no_grad():
        z_orig, r_orig, d_orig = model(sample_obs, sample_act)
        z_load, r_load, d_load = loaded_model(sample_obs, sample_act)

    torch.testing.assert_close(z_orig, z_load)
    torch.testing.assert_close(r_orig, r_load)
    torch.testing.assert_close(d_orig, d_load)


def test_parallel_mpc_planner_bounds_hook_and_cem_improvement() -> None:
    torch.manual_seed(42)
    env = CloudAutoscaleEnv(max_steps=60)
    dataset = collect_transitions(env, ReactiveHPABaseline(), num_steps=160, seed=5)

    model = LatentWorldModel(obs_dim=env.obs_dim, action_dim=env.action_dim, latent_dim=16, hidden_dim=64)
    trainer = WorldModelTrainer(model=model, lr=2e-3, rollout_horizon=3)
    trainer.train(dataset, epochs=6, batch_size=32)

    low = np.array([-0.5], dtype=np.float32)
    high = np.array([0.8], dtype=np.float32)
    planner = ParallelMPCPlanner(
        model=model,
        horizon=8,
        num_candidates=64,
        num_elites=8,
        iterations=4,
        action_bounds=(low, high),
        seed=123,
    )

    obs, _ = env.reset(seed=9)
    action, stats = planner.plan(obs)
    assert action.shape == (env.action_dim,)
    assert action.dtype == np.float32
    assert np.all(action >= low - 1e-6) and np.all(action <= high + 1e-6)

    # CEM refinement must improve over the initial random sample mean (and >= initial best)
    assert stats["final_elite_mean_return"] > stats["initial_mean_return"]
    assert stats["final_best_return"] >= stats["initial_best_return"]

    # Verify select_action delegates cleanly and custom rollout_fn hook is invoked
    hook_calls = 0

    def custom_rollout(z_0: torch.Tensor, act_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal hook_calls
        hook_calls += 1
        return model.rollout_latent(z_0, act_seq)

    hooked_planner = ParallelMPCPlanner(
        model=model,
        horizon=6,
        num_candidates=32,
        num_elites=8,
        iterations=2,
        action_bounds=env.action_bounds,
        rollout_fn=custom_rollout,
        seed=7,
    )
    hook_action = hooked_planner.select_action(obs)
    assert hook_calls == 2
    assert hook_action.shape == (env.action_dim,)
    assert np.all(hook_action >= -1.0) and np.all(hook_action <= 1.0)


def test_cli_train_and_plan_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt_path = tmp_path / "cli_world_model.pt"

    train_rc = cli_main(
        [
            "train",
            "--steps",
            "120",
            "--epochs",
            "3",
            "--batch-size",
            "32",
            "--latent-dim",
            "16",
            "--out",
            str(ckpt_path),
        ]
    )
    assert train_rc == 0
    assert ckpt_path.is_file()
    train_out = capsys.readouterr().out
    assert "LatentWorldModel Training Summary" in train_out

    # Test training from CSV data as well
    csv_path = tmp_path / "train_telemetry.csv"
    csv_path.write_text(
        "\n".join(
            [
                "state_a,state_b,action_u,reward",
                "1.0,2.0,0.1,-0.5",
                "1.2,1.8,0.2,-0.4",
                "1.4,1.6,-0.1,-0.3",
                "1.1,1.9,0.0,-0.4",
                "1.0,2.0,0.3,-0.2",
            ]
        ),
        encoding="utf-8",
    )
    csv_ckpt = tmp_path / "csv_world_model.pt"
    csv_rc = cli_main(
        [
            "train",
            "--data",
            str(csv_path),
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--latent-dim",
            "8",
            "--out",
            str(csv_ckpt),
        ]
    )
    assert csv_rc == 0
    assert csv_ckpt.is_file()
    _ = capsys.readouterr()

    # Test plan subcommand on CPU (using saved checkpoint and small rollout budget)
    plan_rc = cli_main(
        [
            "plan",
            "--episodes",
            "1",
            "--steps",
            "25",
            "--shock",
            "flash_crowd_5x",
            "--shock-step",
            "10",
            "--horizon",
            "6",
            "--candidates",
            "32",
            "--elites",
            "8",
            "--iterations",
            "2",
            "--checkpoint",
            str(ckpt_path),
        ]
    )
    assert plan_rc == 0
    plan_out = capsys.readouterr().out
    assert "ParallelMPC" in plan_out
    assert "ReactiveHPA" in plan_out
