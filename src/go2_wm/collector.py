"""Simulator-independent collection contract; implement an adapter against a pinned mjlab checkout."""
from __future__ import annotations

from typing import Protocol, Any
import numpy as np

from .data import write_episode, validate_episode


class Go2Adapter(Protocol):
    """Project interface. This is not a native mjlab API."""

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Return {'obs': policy_observation, optional 'ground_truth_obs': ...}."""
        ...

    def step(self, command: np.ndarray) -> dict[str, Any]:
        """Return obs_next, action, reward, terminated, truncated and optional sensor fields.

        Must capture terminal obs before a vectorized environment auto-resets.
        'action' is the model action; also return 'low_level_action' and/or
        'high_level_command' to preserve their semantics separately.
        """
        ...

    def metadata(self) -> dict[str, Any]:
        ...

    def close(self) -> None:
        ...


def collect_episode(adapter: Go2Adapter, episode_id: str, command_schedule,
                    max_steps: int, seed: int | None = None):
    """Collect one episode from an already-implemented adapter.

    command_schedule(step_index) returns a high-level command vector. No random
    actuator-space fallback is provided: the adapter must use a verified policy.
    """
    initial = adapter.reset(seed=seed)
    obs = np.asarray(initial["obs"], dtype=np.float32)
    records = {key: [] for key in (
        "obs", "actions", "rewards", "next_obs", "terminated", "truncated"
    )}
    optional = ("ground_truth_obs", "high_level_commands", "low_level_actions",
                "rgb", "depth", "frame_timestamps", "sim_timestamps")
    records.update({key: [] for key in optional})
    present = {key: key in initial for key in optional}
    for key in optional:
        if present[key] and key == "ground_truth_obs":
            # Ground truth is state at t, retained only for evaluation.
            records[key].append(np.asarray(initial[key]))
    for step_idx in range(max_steps):
        command = np.asarray(command_schedule(step_idx), dtype=np.float32)
        transition = adapter.step(command)
        next_obs = np.asarray(transition["next_obs"], dtype=np.float32)
        action = np.asarray(transition["action"], dtype=np.float32)
        records["obs"].append(obs)
        records["actions"].append(action)
        records["rewards"].append(float(transition["reward"]))
        records["next_obs"].append(next_obs)
        records["terminated"].append(bool(transition["terminated"]))
        records["truncated"].append(bool(transition.get("truncated", False)))
        for key in optional:
            if key in transition:
                if key not in ("ground_truth_obs", "high_level_commands", "low_level_actions"):
                    # Sensor streams can run slower than control; they are stored as
                    # episode-level aligned samples with their own timestamps.
                    records[key].append(np.asarray(transition[key]))
                else:
                    records[key].append(np.asarray(transition[key]))
                present[key] = True
            elif key in ("high_level_commands", "low_level_actions") and key in transition:
                records[key].append(np.asarray(transition[key]))
        obs = next_obs
        if transition["terminated"] or transition.get("truncated", False):
            break
    # Keep only optional fields that were emitted on every transition. A slower
    # camera stream should be aggregated by the adapter and returned separately
    # after rollout, with matching frame_timestamps.
    for key in optional:
        if not records[key]:
            records.pop(key)
        elif key in ("rgb", "depth", "frame_timestamps") and len(records[key]) != len(records["obs"]):
            # Camera stream may be lower-rate; adapter should provide a complete
            # episode-level sequence via final_episode_sensors().
            records.pop(key)
    validate_episode(records)
    metadata = adapter.metadata()
    metadata.update({"episode_id": episode_id, "seed": seed, "steps": len(records["obs"])})
    return records, metadata


def collect_and_write(adapter: Go2Adapter, shard_path, episode_id, command_schedule,
                      max_steps, seed=None):
    records, metadata = collect_episode(adapter, episode_id, command_schedule, max_steps, seed)
    write_episode(shard_path, episode_id, records, metadata)
    return metadata
