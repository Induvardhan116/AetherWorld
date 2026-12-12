"""Latency and throughput benchmark comparing PyTorch and Triton latent rollouts."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from aetherworld.kernels.triton_rollout import TritonRolloutEngine
from aetherworld.models.latent_dynamics import LatentWorldModel


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_fn(
    fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    z_0: torch.Tensor,
    action_sequences: torch.Tensor,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, float]:
    with torch.no_grad():
        for _ in range(warmup):
            fn(z_0, action_sequences)
        _sync_if_cuda(device)

        latencies_ms: list[float] = []
        for _ in range(iters):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            fn(z_0, action_sequences)
            _sync_if_cuda(device)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    batch_size = int(action_sequences.shape[0])
    trajectories_per_sec = float(batch_size / max(mean_ms / 1000.0, 1e-9))
    return {
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "trajectories_per_sec": trajectories_per_sec,
    }


def benchmark_rollout_latency(
    world_model: LatentWorldModel,
    batch_sizes: Sequence[int] = (64, 256, 1024),
    horizon: int = 12,
    warmup: int = 5,
    iters: int = 25,
) -> list[dict[str, Any]]:
    """Benchmark PyTorch reference rollout vs. TritonRolloutEngine across batch sizes.

    Returns a list of benchmark rows, two per batch size (``pytorch_reference`` and
    the active ``TritonRolloutEngine`` backend), containing ``mean_ms``, ``p95_ms``,
    ``trajectories_per_sec``, and ``speedup``.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if iters <= 0:
        raise ValueError(f"iters must be positive, got {iters}")

    world_model.eval()
    device = next(world_model.parameters()).device
    engine = TritonRolloutEngine(world_model=world_model, prefer_triton=True)

    results: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        z_0 = torch.randn((batch_size, world_model.latent_dim), dtype=torch.float32, device=device)
        action_sequences = torch.empty(
            (batch_size, horizon, world_model.action_dim),
            dtype=torch.float32,
            device=device,
        ).uniform_(-1.0, 1.0)

        ref_stats = _measure_fn(
            fn=world_model.rollout_latent,
            z_0=z_0,
            action_sequences=action_sequences,
            warmup=warmup,
            iters=iters,
            device=device,
        )
        eng_stats = _measure_fn(
            fn=engine,
            z_0=z_0,
            action_sequences=action_sequences,
            warmup=warmup,
            iters=iters,
            device=device,
        )

        speedup = ref_stats["mean_ms"] / max(eng_stats["mean_ms"], 1e-9)

        results.append(
            {
                "batch_size": int(batch_size),
                "horizon": int(horizon),
                "backend": "pytorch_reference",
                "device": str(device),
                **ref_stats,
                "speedup": 1.0,
            }
        )
        results.append(
            {
                "batch_size": int(batch_size),
                "horizon": int(horizon),
                "backend": engine.backend_name,
                "device": str(device),
                **eng_stats,
                "speedup": float(speedup),
            }
        )

    return results


def format_benchmark_markdown(results: Sequence[dict[str, Any]]) -> str:
    """Format rollout latency benchmark rows as a Markdown table."""
    lines = [
        "| Batch Size | Horizon | Backend | Device | Mean (ms) | p95 (ms) | Trajectories/sec | Speedup |",
        "| ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            f"| {row['batch_size']} | {row['horizon']} | {row['backend']} | {row['device']} "
            f"| {row['mean_ms']:.3f} | {row['p95_ms']:.3f} "
            f"| {row['trajectories_per_sec']:,.1f} | {row['speedup']:.2f}x |"
        )
    return "\n".join(lines)
