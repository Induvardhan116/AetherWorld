"""Command-line interface (aether-mpc) for AetherWorld."""

from __future__ import annotations

import argparse
from typing import Any, Sequence

import numpy as np
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aetherworld import __version__
from aetherworld.adapters.base import TrajectoryDataset
from aetherworld.adapters.cloud_autoscaler import CloudAutoscaleEnv
from aetherworld.adapters.csv_adapter import CSVTrajectoryLoader
from aetherworld.baselines.reactive_hpa import ReactiveHPABaseline
from aetherworld.benchmarks.chaos_suite import run_zero_shot_chaos_suite
from aetherworld.models.latent_dynamics import (
    LatentWorldModel,
    WorldModelTrainer,
    load_checkpoint,
)
from aetherworld.planner.mpc_planner import ParallelMPCPlanner


ADAPTER_REGISTRY: dict[str, dict[str, str]] = {
    "cloud-autoscaler": {
        "class": "CloudAutoscaleEnv",
        "dims": "obs_dim=6, action_dim=1",
        "description": CloudAutoscaleEnv.description,
    },
    "csv-trajectory-loader": {
        "class": "CSVTrajectoryLoader",
        "dims": "dynamic (state_*, action_*)",
        "description": "Imports external time-series CSV telemetry logs into TrajectoryDataset.",
    },
}


def _run_episode(
    env: CloudAutoscaleEnv,
    policy: Any,
    steps: int,
    seed: int,
    shock_type: str | None = None,
    shock_step: int = 30,
) -> dict[str, float]:
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    total_cost = 0.0
    latencies: list[float] = []
    replicas: list[float] = []
    sla_violations = 0

    for t in range(steps):
        if shock_type is not None and shock_type != "none" and t == shock_step:
            env.inject_shock({"type": shock_type})

        action = policy.select_action(obs)
        obs, reward, done, info = env.step(action)

        total_reward += reward
        total_cost += float(info["compute_cost"])
        latencies.append(float(info["p99_latency_ms"]))
        replicas.append(float(info["active_replicas"]))
        if info["sla_violation"]:
            sla_violations += 1

        if done:
            break

    n = max(1, len(latencies))
    return {
        "steps": float(n),
        "total_reward": total_reward,
        "mean_p99_ms": sum(latencies) / n,
        "max_p99_ms": max(latencies) if latencies else 0.0,
        "sla_violation_pct": 100.0 * sla_violations / n,
        "total_cost": total_cost,
        "mean_replicas": sum(replicas) / n,
    }


def _collect_training_dataset(
    num_steps: int,
    seed: int,
    episode_len: int = 100,
) -> TrajectoryDataset:
    """Collect exploratory transitions across nominal dynamics without chaos shocks."""
    rng = np.random.default_rng(seed)
    hpa = ReactiveHPABaseline()

    def _make_env(ep: int) -> CloudAutoscaleEnv:
        base_rate = float(180.0 + (ep % 5) * 90.0)
        return CloudAutoscaleEnv(max_steps=episode_len, base_arrival_rate=base_rate)

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    next_obs_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[bool] = []

    ep_idx = 0
    env = _make_env(ep_idx)
    obs, _ = env.reset(seed=seed)

    for _ in range(num_steps):
        if rng.random() < 0.55:
            base_act = hpa.select_action(obs)
            noise = rng.normal(0.0, 0.35, size=(env.action_dim,)).astype(np.float32)
            action = np.clip(base_act + noise, -1.0, 1.0).astype(np.float32)
        else:
            action = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)

        next_obs, reward, done, _ = env.step(action)
        obs_list.append(obs.astype(np.float32))
        act_list.append(action)
        next_obs_list.append(next_obs.astype(np.float32))
        rew_list.append(float(reward))
        done_list.append(bool(done))

        if done:
            ep_idx += 1
            env = _make_env(ep_idx)
            obs, _ = env.reset(seed=seed + ep_idx)
        else:
            obs = next_obs

    return TrajectoryDataset(
        obs=np.stack(obs_list, axis=0),
        actions=np.stack(act_list, axis=0),
        next_obs=np.stack(next_obs_list, axis=0),
        rewards=np.asarray(rew_list, dtype=np.float32),
        dones=np.asarray(done_list, dtype=bool),
        metadata={"adapter": env.name, "num_steps": num_steps},
    )


def cmd_info(console: Console) -> int:
    """Display available adapters and chaos shocks."""
    console.print(
        Panel.fit(
            f"[bold cyan]AetherWorld[/bold cyan] v{__version__} — "
            "Latent Dynamics World Model & MPC CLI",
            border_style="cyan",
        )
    )

    adapter_table = Table(title="Available World Adapters", show_header=True, header_style="bold magenta")
    adapter_table.add_column("Adapter ID", style="cyan", no_wrap=True)
    adapter_table.add_column("Class", style="green")
    adapter_table.add_column("Dimensions", style="yellow")
    adapter_table.add_column("Description")

    for adapter_id, meta in ADAPTER_REGISTRY.items():
        adapter_table.add_row(adapter_id, meta["class"], meta["dims"], meta["description"])

    console.print(adapter_table)

    shock_table = Table(title="Available Chaos Shocks", show_header=True, header_style="bold red")
    shock_table.add_column("Shock ID", style="red", no_wrap=True)
    shock_table.add_column("Adapter", style="cyan")
    shock_table.add_column("Effect")

    for shock_id, desc in CloudAutoscaleEnv.SHOCK_CATALOG.items():
        shock_table.add_row(shock_id, "cloud-autoscaler", desc)

    console.print(shock_table)
    return 0


def cmd_baseline_eval(args: argparse.Namespace, console: Console) -> int:
    """Run nominal vs. shock evaluation with ReactiveHPABaseline on CloudAutoscaleEnv."""
    env = CloudAutoscaleEnv(max_steps=args.steps)
    policy = ReactiveHPABaseline()

    nominal_stats = _run_episode(
        env=env,
        policy=policy,
        steps=args.steps,
        seed=args.seed,
        shock_type=None,
    )
    shock_stats = _run_episode(
        env=env,
        policy=policy,
        steps=args.steps,
        seed=args.seed,
        shock_type=args.shock,
        shock_step=args.shock_step,
    )

    table = Table(
        title=f"ReactiveHPA Baseline Evaluation (nominal vs. {args.shock} @ step {args.shock_step})",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Scenario", style="bold", no_wrap=True)
    table.add_column("Total Reward", justify="right")
    table.add_column("Mean p99 (ms)", justify="right")
    table.add_column("Max p99 (ms)", justify="right")
    table.add_column("SLA Violations", justify="right")
    table.add_column("Compute Cost", justify="right")
    table.add_column("Mean Replicas", justify="right")

    for label, stats in [("nominal", nominal_stats), (args.shock, shock_stats)]:
        table.add_row(
            label,
            f"{stats['total_reward']:.2f}",
            f"{stats['mean_p99_ms']:.1f}",
            f"{stats['max_p99_ms']:.1f}",
            f"{stats['sla_violation_pct']:.1f}%",
            f"{stats['total_cost']:.2f}",
            f"{stats['mean_replicas']:.2f}",
        )

    console.print(table)
    return 0


def cmd_train(args: argparse.Namespace, console: Console) -> int:
    """Train LatentWorldModel from CloudAutoscaleEnv or a telemetry CSV and save checkpoint."""
    torch.manual_seed(args.seed)

    if args.data is not None:
        loader = CSVTrajectoryLoader(normalize=True)
        dataset = loader.load(args.data)
        source_label = str(args.data)
    else:
        dataset = _collect_training_dataset(num_steps=args.steps, seed=args.seed)
        source_label = "cloud-autoscaler (exploratory)"

    model = LatentWorldModel(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        latent_dim=args.latent_dim,
    )
    trainer = WorldModelTrainer(model=model, lr=args.lr)
    history = trainer.train(
        dataset=dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    ckpt_path = trainer.save_checkpoint(
        args.out,
        metadata={
            "source": source_label,
            "num_transitions": len(dataset),
            "epochs": args.epochs,
            "final_loss": history["final_loss"],
        },
    )

    table = Table(title="LatentWorldModel Training Summary", show_header=True, header_style="bold green")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Source", source_label)
    table.add_row("Transitions", str(len(dataset)))
    table.add_row("Obs / Action / Latent Dim", f"{dataset.obs_dim} / {dataset.action_dim} / {args.latent_dim}")
    table.add_row("Epochs", str(args.epochs))
    table.add_row("Initial Loss", f"{history['initial_loss']:.4f}")
    table.add_row("Final Loss", f"{history['final_loss']:.4f}")
    table.add_row("Checkpoint", str(ckpt_path))
    console.print(table)
    return 0


def cmd_plan(args: argparse.Namespace, console: Console) -> int:
    """Train or load a world model, evaluate ParallelMPCPlanner vs ReactiveHPABaseline."""
    torch.manual_seed(args.seed)
    env = CloudAutoscaleEnv(max_steps=args.steps)

    if args.checkpoint is not None:
        model, _ = load_checkpoint(args.checkpoint)
    else:
        dataset = _collect_training_dataset(num_steps=args.train_steps, seed=args.seed)
        model = LatentWorldModel(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            latent_dim=args.latent_dim,
        )
        trainer = WorldModelTrainer(model=model, lr=1e-3)
        trainer.train(dataset=dataset, epochs=args.epochs, batch_size=64)

    mpc = ParallelMPCPlanner(
        model=model,
        horizon=args.horizon,
        num_candidates=args.candidates,
        num_elites=args.elites,
        iterations=args.iterations,
        action_bounds=env.action_bounds,
        seed=args.seed,
    )
    hpa = ReactiveHPABaseline()

    shock_arg = None if args.shock == "none" else args.shock
    results: dict[str, list[dict[str, float]]] = {
        "ReactiveHPA": [],
        "ParallelMPC": [],
    }

    for ep in range(args.episodes):
        ep_seed = args.seed + ep
        results["ReactiveHPA"].append(
            _run_episode(
                env=env,
                policy=hpa,
                steps=args.steps,
                seed=ep_seed,
                shock_type=shock_arg,
                shock_step=args.shock_step,
            )
        )
        results["ParallelMPC"].append(
            _run_episode(
                env=env,
                policy=mpc,
                steps=args.steps,
                seed=ep_seed,
                shock_type=shock_arg,
                shock_step=args.shock_step,
            )
        )

    shock_label = args.shock if shock_arg is not None else "nominal"
    table = Table(
        title=f"MPC vs. ReactiveHPA ({args.episodes} episodes, scenario={shock_label})",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Controller", style="bold", no_wrap=True)
    table.add_column("Mean Reward", justify="right")
    table.add_column("Mean p99 (ms)", justify="right")
    table.add_column("Max p99 (ms)", justify="right")
    table.add_column("SLA Violations", justify="right")
    table.add_column("Mean Cost", justify="right")
    table.add_column("Mean Replicas", justify="right")

    for name, ep_list in results.items():
        n_ep = max(1, len(ep_list))
        table.add_row(
            name,
            f"{sum(e['total_reward'] for e in ep_list) / n_ep:.2f}",
            f"{sum(e['mean_p99_ms'] for e in ep_list) / n_ep:.1f}",
            f"{max(e['max_p99_ms'] for e in ep_list):.1f}",
            f"{sum(e['sla_violation_pct'] for e in ep_list) / n_ep:.1f}%",
            f"{sum(e['total_cost'] for e in ep_list) / n_ep:.2f}",
            f"{sum(e['mean_replicas'] for e in ep_list) / n_ep:.2f}",
        )

    console.print(table)
    return 0


def cmd_benchmark(args: argparse.Namespace, console: Console) -> int:
    """Run Zero-Shot Chaos Suite evaluating ReactiveHPA, NominalPPO, and AetherWorldMPC."""
    torch.manual_seed(args.seed)
    env = CloudAutoscaleEnv()

    if args.checkpoint is not None:
        model, _ = load_checkpoint(args.checkpoint)
    else:
        dataset = _collect_training_dataset(num_steps=args.steps, seed=args.seed)
        model = LatentWorldModel(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            latent_dim=args.latent_dim,
        )
        trainer = WorldModelTrainer(model=model, lr=1e-3)
        trainer.train(dataset=dataset, epochs=args.epochs, batch_size=64)

    results = run_zero_shot_chaos_suite(
        world_model=model,
        episodes_per_scenario=args.episodes,
        train_ppo_steps=args.ppo_steps,
        seed=args.seed,
        episode_steps=args.episode_steps,
        num_candidates=args.candidates,
    )

    table = Table(
        title=f"Zero-Shot Chaos Suite ({args.episodes} episodes/scenario)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Scenario", style="bold magenta", no_wrap=True)
    table.add_column("Controller", style="bold cyan", no_wrap=True)
    table.add_column("Mean Return", justify="right")
    table.add_column("SLA Violation Rate", justify="right")
    table.add_column("Mean Replicas", justify="right")
    table.add_column("Mean p99 (ms)", justify="right")

    for scenario, ctrl_map in results.items():
        for ctrl_name, metrics in ctrl_map.items():
            table.add_row(
                scenario,
                ctrl_name,
                f"{metrics['mean_return']:.2f}",
                f"{100.0 * metrics['sla_violation_rate']:.1f}%",
                f"{metrics['mean_replicas']:.2f}",
                f"{metrics['mean_p99_ms']:.1f}",
            )

    console.print(table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aether-mpc",
        description="AetherWorld Latent Dynamics World Model & MPC CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="List available adapters and chaos shocks.")

    eval_parser = subparsers.add_parser(
        "baseline-eval",
        help="Run nominal vs. chaos shock evaluation with ReactiveHPABaseline.",
    )
    eval_parser.add_argument("--steps", type=int, default=120, help="Steps per rollout.")
    eval_parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    eval_parser.add_argument(
        "--shock",
        type=str,
        default="flash_crowd_5x",
        choices=sorted(CloudAutoscaleEnv.SHOCK_CATALOG.keys()),
        help="Chaos shock to inject during the shock rollout.",
    )
    eval_parser.add_argument(
        "--shock-step",
        type=int,
        default=30,
        help="Step index at which to inject the chaos shock.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train LatentWorldModel on simulated or CSV telemetry trajectories.",
    )
    train_parser.add_argument("--steps", type=int, default=2000, help="Transitions to collect when --data is omitted.")
    train_parser.add_argument("--epochs", type=int, default=15, help="Training epochs.")
    train_parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size.")
    train_parser.add_argument("--latent-dim", type=int, default=32, help="Latent state dimensionality.")
    train_parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    train_parser.add_argument("--data", type=str, default=None, help="Optional CSV telemetry file path.")
    train_parser.add_argument(
        "--out",
        type=str,
        default="artifacts/world_model.pt",
        help="Output checkpoint path.",
    )

    plan_parser = subparsers.add_parser(
        "plan",
        help="Evaluate ParallelMPCPlanner against ReactiveHPABaseline.",
    )
    plan_parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes.")
    plan_parser.add_argument("--steps", type=int, default=100, help="Steps per evaluation episode.")
    plan_parser.add_argument(
        "--shock",
        type=str,
        default="flash_crowd_5x",
        choices=["none", *sorted(CloudAutoscaleEnv.SHOCK_CATALOG.keys())],
        help="Chaos shock to inject during evaluation.",
    )
    plan_parser.add_argument("--shock-step", type=int, default=25, help="Step index to inject shock.")
    plan_parser.add_argument("--train-steps", type=int, default=1000, help="Transitions for quick training.")
    plan_parser.add_argument("--epochs", type=int, default=12, help="Quick training epochs.")
    plan_parser.add_argument("--latent-dim", type=int, default=32, help="Latent state dimensionality.")
    plan_parser.add_argument("--horizon", type=int, default=12, help="MPC planning horizon.")
    plan_parser.add_argument("--candidates", type=int, default=128, help="CEM candidate rollouts.")
    plan_parser.add_argument("--elites", type=int, default=16, help="CEM elite count.")
    plan_parser.add_argument("--iterations", type=int, default=3, help="CEM optimization iterations.")
    plan_parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    plan_parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained checkpoint path.")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run Zero-Shot Chaos Suite comparing ReactiveHPA, NominalPPO, and AetherWorldMPC.",
    )
    bench_parser.add_argument("--steps", type=int, default=2500, help="World model training transitions.")
    bench_parser.add_argument("--epochs", type=int, default=15, help="World model training epochs.")
    bench_parser.add_argument("--episodes", type=int, default=3, help="Evaluation episodes per scenario.")
    bench_parser.add_argument("--ppo-steps", type=int, default=1500, help="Nominal PPO training steps.")
    bench_parser.add_argument("--episode-steps", type=int, default=100, help="Steps per evaluation episode.")
    bench_parser.add_argument("--candidates", type=int, default=128, help="CEM candidate rollouts for MPC.")
    bench_parser.add_argument("--latent-dim", type=int, default=32, help="Latent state dimensionality.")
    bench_parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    bench_parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained checkpoint path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = Console()

    if args.command == "info":
        return cmd_info(console)
    if args.command == "baseline-eval":
        return cmd_baseline_eval(args, console)
    if args.command == "train":
        return cmd_train(args, console)
    if args.command == "plan":
        return cmd_plan(args, console)
    if args.command == "benchmark":
        return cmd_benchmark(args, console)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
