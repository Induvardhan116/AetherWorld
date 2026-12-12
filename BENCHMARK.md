# AetherWorld Benchmarks

## Section 1: NVIDIA Tesla T4 Triton Kernel Latency Benchmark

Measured using `scripts/run_gpu_benchmark.py` on an NVIDIA Tesla T4 (`sm_75`, 64 KB shared memory per block) comparing sequential PyTorch `LatentWorldModel.rollout_latent` against the fused `@triton.jit` rollout kernel (`_triton_step_and_score_kernel`, `num_stages=1`, `num_warps=4`, `BLOCK_M=16`, `TILE_H=32`).

- **Device**: `cuda` (`Tesla T4`)
- **PyTorch**: `2.14.1+cu130`
- **Triton**: `3.8.0`
- **World Model Training Loss**: `19.4540 -> 13.5025`

| Batch Size | Horizon | Backend | Device | Mean (ms) | p95 (ms) | Trajectories/sec | Speedup |
| ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 64 | 12 | `pytorch_reference` | `cuda` | 7.257 | 9.101 | 8,819.4 | 1.00x |
| 64 | 12 | `triton` | `cuda` | **0.915** | **0.972** | **69,939.1** | **7.93x** |
| 256 | 12 | `pytorch_reference` | `cuda` | 7.240 | 7.611 | 35,359.8 | 1.00x |
| 256 | 12 | `triton` | `cuda` | **0.897** | **0.933** | **285,308.9** | **8.07x** |
| 1024 | 12 | `pytorch_reference` | `cuda` | 7.983 | 11.814 | 128,271.7 | 1.00x |
| 1024 | 12 | `triton` | `cuda` | **1.326** | **1.373** | **772,402.7** | **6.02x** |

---

## Section 2: Zero-Shot Chaos Suite Survival Results

Captured via `python -m aetherworld.cli benchmark --steps 2500 --epochs 15 --episodes 3` on `CloudAutoscaleEnv` (none of the controllers were fine-tuned on the chaos shocks):

- **ReactiveHPA**: Standard Kubernetes HPA utilization (`0.70`) & latency (`150 ms`) rule-based scaler.
- **NominalPPO**: PyTorch Actor-Critic PPO agent trained for `1500` steps strictly on nominal dynamics.
- **AetherWorldMPC**: `ParallelMPCPlanner` (`horizon=12`, `num_candidates=128`, `num_elites=16`, `iterations=3`) using `LatentWorldModel` trained on `2500` nominal exploratory transitions.

| Scenario | Controller | Mean Return | SLA Violation Rate | Mean Replicas | Mean p99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `nominal` | `ReactiveHPA` | -47.57 | 0.0% | 5.87 | 22.8 |
| `nominal` | `NominalPPO` | -48.00 | 0.0% | 6.00 | 24.1 |
| `nominal` | `AetherWorldMPC` | -311.91 | 0.0% | 38.30 | 22.6 |
| `flash_crowd_5x` | `ReactiveHPA` | -278.02 | 7.0% | 22.29 | 110.5 |
| `flash_crowd_5x` | `NominalPPO` | -359.66 | 10.0% | 25.28 | 158.6 |
| `flash_crowd_5x` | `AetherWorldMPC` | -365.13 | **3.7%** | 40.63 | **55.0** |
| `node_outage_50pct` | `ReactiveHPA` | -50.20 | 0.7% | 6.01 | 25.8 |
| `node_outage_50pct` | `NominalPPO` | -47.99 | 0.7% | 5.80 | 31.3 |
| `node_outage_50pct` | `AetherWorldMPC` | -187.64 | **0.0%** | 22.78 | **22.9** |
| `telemetry_noise` | `ReactiveHPA` | -63.21 | 1.0% | 5.99 | 39.7 |
| `telemetry_noise` | `NominalPPO` | -50.75 | 0.0% | 6.34 | 22.3 |
| `telemetry_noise` | `AetherWorldMPC` | -266.24 | 0.3% | 32.24 | 25.4 |

### Observations
- Under severe unseen traffic spikes (`flash_crowd_5x`), `AetherWorldMPC` cuts SLA violations roughly in half (**3.7%** vs. **7.0%** for `ReactiveHPA` and **10.0%** for `NominalPPO`) and halves mean p99 latency (**55.0 ms** vs. **110.5 ms** / **158.6 ms**).
- Under abrupt node loss (`node_outage_50pct`), `AetherWorldMPC` eliminates SLA violations entirely (**0.0%** vs. **0.7%**).
- Because the compact 15-epoch world model prioritizes avoiding high-magnitude queueing/SLA penalties over the smaller per-replica compute cost (`0.08`/step), `AetherWorldMPC` adopts a risk-averse provisioning buffer (higher mean replicas and lower net return in nominal periods) when trained with short nominal budgets.
