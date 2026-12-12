"""Train LatentWorldModel and benchmark PyTorch vs. Triton MPC rollout latency.

Designed to run on Kaggle GPU T4 x2 (``--device cuda``) or local CPU.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from aetherworld.adapters import CloudAutoscaleEnv, TrajectoryDataset
from aetherworld.baselines import ReactiveHPABaseline
from aetherworld.benchmarks import benchmark_rollout_latency, format_benchmark_markdown
from aetherworld.kernels import TRITON_AVAILABLE
from aetherworld.models import LatentWorldModel, WorldModelTrainer


def collect_exploratory_data(steps: int, seed: int) -> TrajectoryDataset:
    rng = np.random.default_rng(seed)
    env = CloudAutoscaleEnv(max_steps=100)
    hpa = ReactiveHPABaseline()

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    next_obs_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[bool] = []

    obs, _ = env.reset(seed=seed)
    ep_idx = 0
    for _ in range(steps):
        if rng.random() < 0.6:
            act = np.clip(
                hpa.select_action(obs) + rng.normal(0.0, 0.3, size=(env.action_dim,)),
                -1.0,
                1.0,
            ).astype(np.float32)
        else:
            act = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)

        next_obs, rew, done, _ = env.step(act)
        obs_list.append(obs.astype(np.float32))
        act_list.append(act)
        next_obs_list.append(next_obs.astype(np.float32))
        rew_list.append(float(rew))
        done_list.append(bool(done))

        if done:
            ep_idx += 1
            obs, _ = env.reset(seed=seed + ep_idx)
        else:
            obs = next_obs

    return TrajectoryDataset(
        obs=np.stack(obs_list, axis=0),
        actions=np.stack(act_list, axis=0),
        next_obs=np.stack(next_obs_list, axis=0),
        rewards=np.asarray(rew_list, dtype=np.float32),
        dones=np.asarray(done_list, dtype=bool),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AetherWorld GPU/CPU Rollout Benchmark")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device ('cuda' or 'cpu').",
    )
    parser.add_argument("--steps", type=int, default=1500, help="Training transitions.")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument("--latent-dim", type=int, default=32, help="Latent state size.")
    parser.add_argument("--horizon", type=int, default=12, help="Rollout horizon.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=25, help="Timed iterations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    dataset = collect_exploratory_data(steps=args.steps, seed=args.seed)
    model = LatentWorldModel(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        latent_dim=args.latent_dim,
    )
    trainer = WorldModelTrainer(model=model, device=device)
    history = trainer.train(dataset=dataset, epochs=args.epochs, batch_size=64)

    hw_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    results = benchmark_rollout_latency(
        world_model=model,
        batch_sizes=(64, 256, 1024),
        horizon=args.horizon,
        warmup=args.warmup,
        iters=args.iters,
    )

    print(f"# AetherWorld Latent Rollout Benchmark\n")
    print(f"- **Device**: `{device}` ({hw_name})")
    print(f"- **PyTorch**: `{torch.__version__}`")
    print(f"- **Triton Available**: `{TRITON_AVAILABLE}`")
    print(f"- **World Model Training Loss**: `{history['initial_loss']:.4f}` -> `{history['final_loss']:.4f}`\n")
    print(format_benchmark_markdown(results))


if __name__ == "__main__":
    main()
