"""CSV trajectory loader for importing external time-series telemetry logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aetherworld.adapters.base import TrajectoryDataset


class CSVTrajectoryLoader:
    """Loads time-series CSV telemetry logs into a normalized TrajectoryDataset.

    Expected CSV schema:
        - ``state_*`` columns (at least one): system state / observation features.
        - ``action_*`` columns (at least one): control action features.
        - ``reward`` column: scalar reward signal.
        - Optional ``next_state_*`` columns: explicit next-step observations; when omitted,
          consecutive rows (t -> t+1) are paired automatically.
        - Optional ``done`` column: boolean or 0/1 termination flags.
        - Optional ``episode_id`` column: separates independent trajectories when pairing rows.
    """

    def __init__(
        self,
        normalize: bool = True,
        normalize_actions: bool = False,
        eps: float = 1e-6,
    ) -> None:
        self.normalize = normalize
        self.normalize_actions = normalize_actions
        self.eps = eps

    def load(self, csv_path: str | Path) -> TrajectoryDataset:
        """Read and validate a telemetry CSV file and return a TrajectoryDataset."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Telemetry CSV file not found: {path}")

        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"Telemetry CSV file is empty: {path}")

        state_cols = [c for c in df.columns if c.startswith("state_")]
        action_cols = [c for c in df.columns if c.startswith("action_")]
        next_state_cols = [c for c in df.columns if c.startswith("next_state_")]

        if not state_cols:
            raise ValueError("CSV must contain at least one 'state_*' column.")
        if not action_cols:
            raise ValueError("CSV must contain at least one 'action_*' column.")
        if "reward" not in df.columns:
            raise ValueError("CSV must contain a 'reward' column.")

        required_cols = state_cols + action_cols + ["reward"] + next_state_cols
        if df[required_cols].isna().any().any():
            raise ValueError("CSV contains NaN values in state, action, or reward columns.")

        states = df[state_cols].to_numpy(dtype=np.float32)
        actions = df[action_cols].to_numpy(dtype=np.float32)
        rewards = df["reward"].to_numpy(dtype=np.float32)

        if "done" in df.columns:
            dones_raw = df["done"].astype(bool).to_numpy()
        else:
            dones_raw = None

        if next_state_cols:
            if len(next_state_cols) != len(state_cols):
                raise ValueError(
                    f"Mismatch between state_* columns ({len(state_cols)}) and "
                    f"next_state_* columns ({len(next_state_cols)})."
                )
            obs = states
            next_obs = df[next_state_cols].to_numpy(dtype=np.float32)
            act = actions
            rew = rewards
            dones = dones_raw if dones_raw is not None else np.zeros(len(df), dtype=bool)
        else:
            obs, act, next_obs, rew, dones = self._pair_consecutive_rows(
                df=df,
                states=states,
                actions=actions,
                rewards=rewards,
                dones_raw=dones_raw,
            )

        metadata: dict[str, Any] = {
            "source": str(path),
            "state_columns": state_cols,
            "action_columns": action_cols,
            "normalized": self.normalize,
            "normalized_actions": self.normalize_actions,
        }

        if self.normalize:
            obs_mean = obs.mean(axis=0)
            obs_std = obs.std(axis=0)
            obs_std = np.where(obs_std < self.eps, 1.0, obs_std)
            obs = ((obs - obs_mean) / obs_std).astype(np.float32)
            next_obs = ((next_obs - obs_mean) / obs_std).astype(np.float32)
            metadata["obs_mean"] = obs_mean.astype(np.float32)
            metadata["obs_std"] = obs_std.astype(np.float32)

        if self.normalize_actions:
            act_mean = act.mean(axis=0)
            act_std = act.std(axis=0)
            act_std = np.where(act_std < self.eps, 1.0, act_std)
            act = ((act - act_mean) / act_std).astype(np.float32)
            metadata["action_mean"] = act_mean.astype(np.float32)
            metadata["action_std"] = act_std.astype(np.float32)

        return TrajectoryDataset(
            obs=obs,
            actions=act,
            next_obs=next_obs,
            rewards=rew,
            dones=dones,
            metadata=metadata,
        )

    @staticmethod
    def _pair_consecutive_rows(
        df: pd.DataFrame,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones_raw: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(df) < 2:
            raise ValueError(
                "CSV must contain at least 2 rows to construct transitions without 'next_state_*'."
            )

        if "episode_id" in df.columns:
            episode_ids = df["episode_id"].to_numpy()
            valid_mask = episode_ids[:-1] == episode_ids[1:]
        else:
            valid_mask = np.ones(len(df) - 1, dtype=bool)

        if dones_raw is not None:
            valid_mask = valid_mask & (~dones_raw[:-1])

        indices = np.nonzero(valid_mask)[0]
        if indices.size == 0:
            raise ValueError("No valid consecutive transitions found in CSV.")

        obs = states[indices]
        act = actions[indices]
        next_obs = states[indices + 1]
        rew = rewards[indices]

        if dones_raw is not None:
            dones = dones_raw[indices + 1]
        else:
            dones = np.zeros(indices.size, dtype=bool)
            if "episode_id" in df.columns:
                ep = df["episode_id"].to_numpy()
                # Mark transition as terminal if the next row ends its episode
                for pos, idx in enumerate(indices):
                    if idx + 1 == len(df) - 1 or ep[idx + 1] != ep[idx + 2]:
                        dones[pos] = True
            else:
                dones[-1] = True

        return obs, act, next_obs, rew, dones
