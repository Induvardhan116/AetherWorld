"""Command-line interface (aether-mpc) for AetherWorld."""

from __future__ import annotations

import argparse
from typing import Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aetherworld import __version__
from aetherworld.adapters.cloud_autoscaler import CloudAutoscaleEnv
from aetherworld.baselines.reactive_hpa import ReactiveHPABaseline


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
    policy: ReactiveHPABaseline,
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
        if shock_type is not None and t == shock_step:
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
    table.add_column("Scenario", style="bold")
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = Console()

    if args.command == "info":
        return cmd_info(console)
    if args.command == "baseline-eval":
        return cmd_baseline_eval(args, console)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
