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


def _manifest_json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize manifest value of type {type(value).__name__}")


def collect_batch(adapter_factory, episode_specs, shard_path, command_schedule_factory,
                  max_steps, manifest_path=None, resume=True):
    """Collect a resumable batch of complete episodes using caller-supplied adapters.

    Each spec must contain a stable episode_id and may contain seed plus
    arbitrary JSON-serializable provenance under metadata. The adapter factory
    receives the complete spec, allowing per-episode domain randomization
    without coupling this module to a version-sensitive Mjlab API.

    Existing episode IDs are skipped when resume=True and rejected otherwise.
    The HDF5 shard is the source of truth; the JSONL manifest is append-only.
    """
    from pathlib import Path
    import json
    import os
    from .data import list_episodes

    specs = list(episode_specs)
    ids = [str(spec.get("episode_id", "")) for spec in specs]
    if any(not episode_id for episode_id in ids):
        raise ValueError("Every episode spec must provide a non-empty episode_id")
    if len(ids) != len(set(ids)):
        raise ValueError("episode_specs contains duplicate episode_id values")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    shard = Path(shard_path)
    existing = set(list_episodes(shard)) if shard.exists() else set()
    already_present = existing.intersection(ids)
    if already_present and not resume:
        raise ValueError(f"Episode IDs already exist in shard: {sorted(already_present)}")

    manifest = Path(manifest_path) if manifest_path else shard.with_suffix(".manifest.jsonl")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for spec, episode_id in zip(specs, ids):
        if episode_id in existing:
            skipped.append(episode_id)
            continue
        seed = spec.get("seed")
        adapter = adapter_factory(spec)
        try:
            schedule = command_schedule_factory(spec)
            records, metadata = collect_episode(
                adapter, episode_id, schedule, max_steps=max_steps, seed=seed
            )
        finally:
            adapter.close()
        metadata = dict(metadata)
        metadata["collection_spec"] = dict(spec)
        write_episode(shard, episode_id, records, metadata)
        row = {"episode_id": episode_id, "seed": seed,
               "transitions": int(len(records["obs"])), "shard": str(shard),
               "metadata": metadata}
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, default=_manifest_json_default) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        existing.add(episode_id)
        written.append(episode_id)

    return {"shard": str(shard), "manifest": str(manifest),
            "written_episode_ids": written,
            "skipped_existing_episode_ids": skipped,
            "episodes_written": len(written),
            "episodes_skipped": len(skipped)}
