# AetherWorld

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![OpenAI Triton](https://img.shields.io/badge/OpenAI%20Triton-3.2%2B-76b900.svg)](https://triton-lang.org/)
[![CI Status](https://github.com/Induvardhan116/AetherWorld/actions/workflows/ci.yml/badge.svg)](https://github.com/Induvardhan116/AetherWorld/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**AetherWorld** is a domain-agnostic **Latent Dynamics World Model** and **GPU-accelerated Model Predictive Control (MPC)** library and CLI (`aether-mpc`).

## The Problem & How AetherWorld Solves It

1. **Reactive Controllers & Model-Free RL Struggle Under Out-of-Distribution Shocks**:
   Rule-based scalers (like Kubernetes HPA) only react *after* latency or utilization breaches a threshold, while model-free RL policies (like PPO) trained on nominal trajectories overfit to steady-state operating regimes and degrade when hit by sudden 5x flash crowds, 50% node outages, or noisy telemetry.
2. **Sequential PyTorch MPC Rollouts Bottleneck on GPU Launch Overhead**:
   Evaluating hundreds of candidate trajectories across a multi-step lookahead horizon in eager PyTorch launches dozens of small sequential kernels per planning step.

**AetherWorld** solves both by:
- Learning a compact, LayerNorm-stabilized residual **LatentWorldModel** (`encode`, `step_latent`, `rollout_latent`) from any `WorldAdapter` or custom CSV telemetry log.
- Optimizing trajectories in parallel via **Cross-Entropy Method (CEM)** (`ParallelMPCPlanner`) backed by a **fused OpenAI `@triton.jit` GPU rollout kernel** (`_triton_step_and_score_kernel`) with automatic PyTorch fallback on CPU or non-CUDA environments.
- Achieving an **8.07x speedup** on NVIDIA Tesla T4 (`0.897 ms` vs. `7.240 ms` for 256 rollouts over a 12-step horizon, reaching **772,402.7 trajectories/sec** at batch size 1024). See [BENCHMARK.md](BENCHMARK.md) for full latency and zero-shot chaos results.

---

## Architecture

```mermaid
flowchart TD
    A["Pluggable Adapters: CloudAutoscaleEnv / CSVTrajectoryLoader"] --> B["TrajectoryDataset (obs, actions, next_obs, rewards, dones)"]
    B --> C["WorldModelTrainer (1-step + multi-step latent consistency)"]
    C --> D["LatentWorldModel (Encoder, Residual Transition, Reward & Done Heads)"]
    D --> E["ParallelMPCPlanner (CEM: 128 candidates x 12 horizon)"]
    E --> F{"CUDA + Triton Available?"}
    F -- "Yes" --> G["Fused @triton.jit Kernel (0.897 ms @ B=256 on T4)"]
    F -- "No" --> H["PyTorch Fallback (rollout_latent)"]
    G --> I["Zero-Shot Chaos Suite (nominal, flash_crowd_5x, node_outage_50pct, telemetry_noise)"]
    H --> I
```

---

## Repository Structure

```text
AetherWorld/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.11 & 3.12)
├── pyproject.toml                  # Package config, CLI entry point, optional [gpu] extra
├── BENCHMARK.md                    # Tesla T4 Triton latency & Zero-Shot Chaos Suite results
├── scripts/
│   └── run_gpu_benchmark.py        # Kaggle T4 / CPU rollout latency benchmark script
├── src/aetherworld/
│   ├── adapters/
│   │   ├── base.py                 # WorldAdapter ABC & TrajectoryDataset
│   │   ├── cloud_autoscaler.py     # CloudAutoscaleEnv with chaos shock injection
│   │   └── csv_adapter.py          # CSVTrajectoryLoader for custom telemetry logs
│   ├── baselines/
│   │   ├── reactive_hpa.py         # Kubernetes-style ReactiveHPABaseline
│   │   └── ppo_agent.py            # Actor-Critic PPOAgent & collect_transitions
│   ├── models/
│   │   └── latent_dynamics.py      # LatentWorldModel, WorldModelTrainer, checkpoints
│   ├── planner/
│   │   └── mpc_planner.py          # ParallelMPCPlanner (CEM with rollout_fn hook)
│   ├── kernels/
│   │   └── triton_rollout.py       # Tiled @triton.jit kernel & TritonRolloutEngine
│   ├── benchmarks/
│   │   ├── latency_bench.py        # PyTorch vs. Triton latency/throughput profiler
│   │   └── chaos_suite.py          # Zero-Shot Chaos Suite (HPA vs. PPO vs. MPC)
│   └── cli.py                      # Rich + argparse CLI (aether-mpc)
└── tests/
    ├── test_phase1_adapters.py
    ├── test_phase2_world_model.py
    ├── test_phase3_triton_kernel.py
    └── test_phase4_chaos_suite.py
```

---

## Installation

### Local CPU / Development
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -e .
# Linux / macOS:
# ./.venv/bin/python -m pip install -e .
```

### Linux CUDA + OpenAI Triton (`[gpu]` Extra)
```bash
pip install -e ".[gpu]"
```

---

## CLI Quickstart (`aether-mpc`)

```bash
# 1. Inspect available world adapters and chaos shocks
aether-mpc info

# 2. Evaluate the reactive Kubernetes HPA baseline under a 5x flash crowd
aether-mpc baseline-eval --steps 120 --shock flash_crowd_5x

# 3. Train LatentWorldModel on simulated trajectories (or pass --data telemetry.csv)
aether-mpc train --steps 2000 --epochs 15 --out artifacts/world_model.pt

# 4. Run ParallelMPCPlanner vs. ReactiveHPA under chaos shocks
aether-mpc plan --episodes 3 --shock flash_crowd_5x

# 5. Run the full Zero-Shot Chaos Suite (ReactiveHPA vs. NominalPPO vs. AetherWorldMPC)
aether-mpc benchmark --steps 2500 --epochs 15 --episodes 3
```

---

## Python SDK Usage

### 1. Train & Plan on `CloudAutoscaleEnv`
```python
from aetherworld.adapters import CloudAutoscaleEnv
from aetherworld.baselines import ReactiveHPABaseline, collect_transitions
from aetherworld.kernels import make_rollout_fn
from aetherworld.models import LatentWorldModel, WorldModelTrainer
from aetherworld.planner import ParallelMPCPlanner

env = CloudAutoscaleEnv(max_steps=100)
dataset = collect_transitions(env, ReactiveHPABaseline(), num_steps=1000, seed=42)

model = LatentWorldModel(obs_dim=env.obs_dim, action_dim=env.action_dim, latent_dim=32)
trainer = WorldModelTrainer(model=model)
trainer.train(dataset, epochs=15, batch_size=64)

planner = ParallelMPCPlanner(
    model=model,
    horizon=12,
    num_candidates=128,
    num_elites=16,
    iterations=3,
    action_bounds=env.action_bounds,
    rollout_fn=make_rollout_fn(model, prefer_triton=True),
)

obs, _ = env.reset(seed=0)
env.inject_shock({"type": "flash_crowd_5x"})
action = planner.select_action(obs)
next_obs, reward, done, info = env.step(action)
```

### 2. Import External Time-Series CSV Telemetry (`CSVTrajectoryLoader`)
```python
from aetherworld.adapters import CSVTrajectoryLoader
from aetherworld.models import LatentWorldModel, WorldModelTrainer

# CSV columns: state_*, action_*, reward (plus optional next_state_*, done, episode_id)
dataset = CSVTrajectoryLoader(normalize=True).load("telemetry.csv")

model = LatentWorldModel(obs_dim=dataset.obs_dim, action_dim=dataset.action_dim)
trainer = WorldModelTrainer(model=model)
history = trainer.train(dataset, epochs=15, batch_size=64)
```

---

## Roadmap

- [x] **Phase 1 — Domain-Agnostic Adapters & Baselines**: `WorldAdapter`, `TrajectoryDataset`, `CloudAutoscaleEnv`, `CSVTrajectoryLoader`, `ReactiveHPABaseline`, `PPOAgent`, and starter `aether-mpc` CLI.
- [x] **Phase 2 — Latent Dynamics World Model & Parallel MPC**: `LatentWorldModel`, `WorldModelTrainer` (multi-step consistency + checkpoints), `ParallelMPCPlanner` (CEM), and `train`/`plan` CLI subcommands.
- [x] **Phase 3 — Fused OpenAI Triton GPU Kernel & Latency Benchmark**: Tiled `@triton.jit` rollout kernel (`num_stages=1` for 64 KB T4 SRAM), automatic PyTorch fallback, and `benchmark_rollout_latency` (**8.07x** speedup on Tesla T4).
- [x] **Phase 4 — Zero-Shot Chaos Suite, CI & Documentation**: `run_zero_shot_chaos_suite`, `aether-mpc benchmark`, GitHub Actions CI, `BENCHMARK.md`, and `README.md`.
