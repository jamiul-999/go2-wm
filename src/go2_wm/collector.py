"""Simulator-independent collection contract; implement an adapter against a pinned mjlab checkout."""
from __future__ import annotations

from typing import Protocol, Any
import numpy as np

from .data import write_episode, validate_episode


class Go2Adapter(Protocol):
    """Project interface. This is not a native mjlab API."""

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Return the initial policy observation."""
        ...

    def step(self, command: np.ndarray) -> dict[str, Any]:
        """Return next_obs, action, reward, terminated, truncated.

        Optional per-transition fields: ground_truth_obs (state at t),
        high_level_command, low_level_action, sim_timestamp. A fixed verified
        locomotion policy must map the command to actuator actions.
        """
        ...

    def metadata(self) -> dict[str, Any]:
        ...

    def close(self) -> None:
        ...


def collect_episode(adapter: Go2Adapter, episode_id: str, command_schedule,
                    max_steps: int, seed: int | None = None):
    """Collect one episode from an implemented adapter.

    command_schedule(step_index) returns a high-level command vector. No random
    actuator-space fallback is provided. The adapter owns the pinned mjlab API
    integration and must preserve terminal observations before vector auto-reset.
    """
    reset_result = adapter.reset(seed=seed)
    obs = np.asarray(reset_result["obs"], dtype=np.float32)
    records = {key: [] for key in (
        "obs", "actions", "rewards", "next_obs", "terminated", "truncated"
    )}
    optional_map = {
        "ground_truth_obs": "ground_truth_obs",
        "high_level_commands": "high_level_command",
        "low_level_actions": "low_level_action",
        "sim_timestamps": "sim_timestamp",
    }
    for key in optional_map:
        records[key] = []
    for step_idx in range(max_steps):
        command = np.asarray(command_schedule(step_idx), dtype=np.float32)
        transition = adapter.step(command)
        next_obs = np.asarray(transition["next_obs"], dtype=np.float32)
        records["obs"].append(obs)
        records["actions"].append(np.asarray(transition["action"], dtype=np.float32))
        records["rewards"].append(float(transition["reward"]))
        records["next_obs"].append(next_obs)
        records["terminated"].append(bool(transition["terminated"]))
        records["truncated"].append(bool(transition.get("truncated", False)))
        for dataset_key, transition_key in optional_map.items():
            if transition_key in transition:
                records[dataset_key].append(np.asarray(transition[transition_key]))
        # Always retain the command passed to the adapter.
        if len(records["high_level_commands"]) < len(records["obs"]):
            records["high_level_commands"].append(np.asarray(transition.get("high_level_command", command)))
        obs = next_obs
        if transition["terminated"] or transition.get("truncated", False):
            break
    # Optional transition streams must be complete and aligned; omit sparse
    # values rather than silently writing arrays with different transition counts.
    n = len(records["obs"])
    for key in optional_map:
        if len(records[key]) != n:
            records.pop(key)
    validate_episode(records)
    metadata = adapter.metadata()
    metadata.update({"episode_id": episode_id, "seed": seed, "steps": n})
    return records, metadata


def collect_and_write(adapter: Go2Adapter, shard_path, episode_id, command_schedule,
                      max_steps, seed=None):
    records, metadata = collect_episode(adapter, episode_id, command_schedule, max_steps, seed)
    write_episode(shard_path, episode_id, records, metadata)
    return metadata
