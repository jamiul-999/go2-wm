"""Resumable collection orchestration over a pinned simulator adapter."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol

import h5py
import numpy as np

from .data import list_episodes, validate_episode, write_episode


class Go2Adapter(Protocol):
    """Project interface implemented by the pinned Unitree Mjlab adapter."""

    def reset(self, seed: int | None = None) -> dict[str, Any]: ...
    def step(self, command: np.ndarray) -> dict[str, Any]: ...
    def metadata(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


_OPTIONAL_TRANSITIONS = {
    "high_level_commands": "high_level_command",
    "low_level_actions": "low_level_action",
    "policy_actions_raw": "policy_action_raw",
    "sim_timestamps": "sim_timestamp",
    "next_sim_timestamps": "next_sim_timestamp",
    "ground_truth_joint_pos": "ground_truth_joint_pos",
    "ground_truth_joint_vel": "ground_truth_joint_vel",
    "ground_truth_joint_acc": "ground_truth_joint_acc",
    "ground_truth_joint_pos_target": "ground_truth_joint_pos_target",
    "ground_truth_joint_vel_target": "ground_truth_joint_vel_target",
    "ground_truth_joint_effort_target": "ground_truth_joint_effort_target",
    "actuator_ctrl": "actuator_ctrl",
    "ground_truth_base_pose_w": "ground_truth_base_pose_w",
    "ground_truth_base_velocity_w": "ground_truth_base_velocity_w",
    "next_ground_truth_joint_pos": "next_ground_truth_joint_pos",
    "next_ground_truth_joint_vel": "next_ground_truth_joint_vel",
    "next_ground_truth_joint_acc": "next_ground_truth_joint_acc",
    "next_ground_truth_joint_pos_target": "next_ground_truth_joint_pos_target",
    "next_ground_truth_joint_vel_target": "next_ground_truth_joint_vel_target",
    "next_ground_truth_joint_effort_target": "next_ground_truth_joint_effort_target",
    "next_actuator_ctrl": "next_actuator_ctrl",
    "next_ground_truth_base_pose_w": "next_ground_truth_base_pose_w",
    "next_ground_truth_base_velocity_w": "next_ground_truth_base_velocity_w",
    "foot_found": "foot_found",
    "foot_force": "foot_force",
    "foot_current_air_time": "foot_current_air_time",
    "foot_last_air_time": "foot_last_air_time",
    "foot_current_contact_time": "foot_current_contact_time",
    "foot_last_contact_time": "foot_last_contact_time",
    "foot_site_pose_w": "foot_site_pose_w",
    "foot_site_velocity_w": "foot_site_velocity_w",
    "next_foot_found": "next_foot_found",
    "next_foot_force": "next_foot_force",
    "next_foot_current_air_time": "next_foot_current_air_time",
    "next_foot_last_air_time": "next_foot_last_air_time",
    "next_foot_current_contact_time": "next_foot_current_contact_time",
    "next_foot_last_contact_time": "next_foot_last_contact_time",
    "next_foot_site_pose_w": "next_foot_site_pose_w",
    "next_foot_site_velocity_w": "next_foot_site_velocity_w",
    "imu_accel": "imu_accel",
    "imu_gyro": "imu_gyro",
    "imu_timestamps": "imu_timestamp",
    "observation_timestamps": "planner_observation_timestamp",
    "next_observation_timestamps": "next_planner_observation_timestamp",
}


def collect_episode(adapter: Go2Adapter, episode_id: str, command_schedule,
                    max_steps: int, seed: int | None = None):
    """Collect one complete trajectory using high-level twist commands."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    reset_result = adapter.reset(seed=seed)
    obs = np.asarray(reset_result["obs"], dtype=np.float32)
    if obs.ndim != 1 or not np.isfinite(obs).all():
        raise ValueError(f"Adapter reset returned invalid obs with shape {obs.shape}")

    records = {
        key: [] for key in (
            "obs", "actions", "rewards", "next_obs", "terminated", "truncated",
            *_OPTIONAL_TRANSITIONS.keys(),
        )
    }
    # Camera frames are asynchronous streams; they do not have one image per action.
    camera_streams = {
        "rgb": ([], []),
        "depth": ([], []),
        "depth_valid": ([], []),
    }
    for stream_name, (sample_key, time_key) in {
        "rgb": ("rgb_frame", "rgb_timestamps"),
        "depth": ("depth_frame", "depth_timestamps"),
        "depth_valid": ("depth_valid_frame", "depth_timestamps"),
    }.items():
        if sample_key in reset_result:
            camera_streams[stream_name][0].append(np.asarray(reset_result[sample_key]).copy())
            camera_streams[stream_name][1].append(float(reset_result["camera_timestamp"]))
    for step_index in range(max_steps):
        command = np.asarray(command_schedule(step_index), dtype=np.float32)
        if command.ndim != 1 or not np.isfinite(command).all():
            raise ValueError("command_schedule must return a finite 1-D command")
        transition = adapter.step(command)
        next_obs = np.asarray(transition["next_obs"], dtype=np.float32)
        action = np.asarray(transition.get("action", command), dtype=np.float32)
        if (next_obs.shape != obs.shape or not np.isfinite(next_obs).all()
                or action.ndim != 1 or not np.isfinite(action).all()):
            raise ValueError("Adapter returned invalid next_obs/action")
        reward = float(transition["reward"])
        if not np.isfinite(reward):
            raise ValueError("Adapter returned a non-finite reward")

        records["obs"].append(obs.copy())
        records["actions"].append(action.copy())
        records["rewards"].append(reward)
        records["next_obs"].append(next_obs.copy())
        records["terminated"].append(bool(transition["terminated"]))
        records["truncated"].append(bool(transition.get("truncated", False)))
        for dataset_key, transition_key in _OPTIONAL_TRANSITIONS.items():
            if transition_key in transition:
                records[dataset_key].append(np.asarray(transition[transition_key]).copy())
        for stream_name, (sample_key, time_key) in {
            "rgb": ("rgb_frame", "rgb_timestamps"),
            "depth": ("depth_frame", "depth_timestamps"),
            "depth_valid": ("depth_valid_frame", "depth_timestamps"),
        }.items():
            if sample_key in transition:
                camera_streams[stream_name][0].append(np.asarray(transition[sample_key]).copy())
                camera_streams[stream_name][1].append(float(transition["camera_timestamp"]))
        if len(records["high_level_commands"]) < step_index + 1:
            records["high_level_commands"].append(
                np.asarray(transition.get("high_level_command", command)).copy()
            )
        obs = next_obs
        if transition["terminated"] or transition.get("truncated", False):
            break

    # Reaching the collector's configured horizon is a valid truncation, not an
    # incomplete episode. Preserve termination from the simulator when present.
    if (len(records["truncated"]) == max_steps and records["truncated"]
            and not records["terminated"][-1]):
        records["truncated"][-1] = True

    n = len(records["obs"])
    for key in list(_OPTIONAL_TRANSITIONS):
        if not records[key]:
            records.pop(key)
        elif len(records[key]) != n:
            raise ValueError(
                f"Optional transition field {key!r} has {len(records[key])} rows; expected {n}"
            )
    records = {key: np.asarray(value) for key, value in records.items()}
    for stream_name, (samples, timestamps) in camera_streams.items():
        if samples:
            records[stream_name] = np.stack(samples, axis=0)
            # The depth validity mask shares the depth clock; only one canonical
            # timestamp array is stored for the paired depth/depth_valid streams.
            if stream_name != "depth_valid":
                records[f"{stream_name}_timestamps"] = np.asarray(timestamps, dtype=np.float64)
    validate_episode(records)
    metadata = dict(adapter.metadata())
    metadata.update({"episode_id": str(episode_id), "seed": seed, "steps": n})
    return records, metadata


def collect_and_write(adapter, shard_path, episode_id, command_schedule, max_steps, seed=None):
    records, metadata = collect_episode(adapter, episode_id, command_schedule, max_steps, seed)
    write_episode(shard_path, episode_id, records, metadata)
    return metadata


def _manifest_json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize manifest value of type {type(value).__name__}")


def collection_spec_fingerprint(spec, max_steps):
    """Hash the complete declared collection configuration for safe resume."""
    payload = {"spec": dict(spec), "max_steps": max_steps}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           default=_manifest_json_default, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_manifest_ids(manifest: Path) -> set[str]:
    return set(_read_manifest_records(manifest))


def _read_manifest_records(manifest: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not manifest.exists():
        return records
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        episode_id = str(row.get("episode_id", ""))
        if not episode_id:
            raise ValueError(f"Manifest line {line_number} has no episode_id")
        if episode_id in records:
            raise ValueError(f"Duplicate episode_id {episode_id!r} in manifest")
        records[episode_id] = row
    return records


def _reconcile_manifest(shard: Path, manifest: Path) -> dict[str, int]:
    """Recover manifest rows for committed episodes and discard abandoned staging groups."""
    if not shard.exists():
        return {"recovered_manifest_rows": 0, "discarded_pending_groups": 0}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_records = _read_manifest_records(manifest)
    manifest_ids = set(manifest_records)
    recovered = 0
    discarded = 0
    with h5py.File(shard, "a") as h5:
        groups = h5.get("episodes")
        if groups is None:
            return {"recovered_manifest_rows": 0, "discarded_pending_groups": 0}
        pending = [name for name in groups if name.startswith("_pending_")]
        for name in pending:
            del groups[name]
            discarded += 1
        if pending:
            h5.flush()
        committed = {
            name: group for name, group in groups.items()
            if str(group.attrs.get("commit_state", "complete")) == "complete"
        }
        orphaned = sorted(set(manifest_ids) - set(committed))
        if orphaned:
            raise ValueError(
                "Manifest references episodes absent from the HDF5 shard: "
                f"{orphaned[:10]}"
            )
        for episode_id in sorted(set(manifest_ids) & set(committed)):
            group = committed[episode_id]
            metadata = json.loads(group.attrs.get("metadata_json", "{}"))
            stored = metadata.get("collection_spec_fingerprint")
            declared = manifest_records[episode_id].get("collection_spec_fingerprint")
            if not stored or declared != stored:
                raise ValueError(
                    f"Manifest/HDF5 collection fingerprint mismatch for {episode_id!r}"
                )
        with manifest.open("a", encoding="utf-8") as stream:
            for episode_id in sorted(set(committed) - manifest_ids):
                group = committed[episode_id]
                metadata = json.loads(group.attrs.get("metadata_json", "{}"))
                row = {
                    "episode_id": episode_id,
                    "seed": metadata.get("seed"),
                    "collection_spec_fingerprint": metadata.get("collection_spec_fingerprint"),
                    "transitions": int(group.attrs.get("num_transitions", -1)),
                    "shard": str(shard),
                    "metadata": metadata,
                    "recovered_from_hdf5_commit": True,
                }
                stream.write(json.dumps(row, sort_keys=True, default=_manifest_json_default) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                recovered += 1
    return {
        "recovered_manifest_rows": recovered,
        "discarded_pending_groups": discarded,
    }


def collect_batch(adapter_factory, episode_specs, shard_path, command_schedule_factory,
                  max_steps, manifest_path=None, resume=True):
    """Collect episodes into one HDF5 shard, safely resuming by immutable episode ID."""
    specs = list(episode_specs)
    ids = [str(spec.get("episode_id", "")) for spec in specs]
    if any(not episode_id for episode_id in ids):
        raise ValueError("Every episode spec must provide a non-empty episode_id")
    if len(ids) != len(set(ids)):
        raise ValueError("episode_specs contains duplicate episode_id values")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    shard = Path(shard_path)
    shard.parent.mkdir(parents=True, exist_ok=True)
    manifest = Path(manifest_path) if manifest_path else shard.with_suffix(".manifest.jsonl")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    reconciliation = _reconcile_manifest(shard, manifest)
    existing = set(list_episodes(shard)) if shard.exists() else set()
    already_present = existing.intersection(ids)
    if already_present and not resume:
        raise ValueError(f"Episode IDs already exist in shard: {sorted(already_present)}")

    written, skipped = [], []
    for spec, episode_id in zip(specs, ids):
        fingerprint = collection_spec_fingerprint(spec, max_steps)
        if episode_id in existing:
            with h5py.File(shard, "r") as h5:
                group = h5["episodes"][episode_id]
                metadata = json.loads(group.attrs.get("metadata_json", "{}"))
            stored = metadata.get("collection_spec_fingerprint")
            if stored != fingerprint:
                raise ValueError(
                    f"Episode {episode_id!r} exists with a missing or incompatible "
                    "collection-spec fingerprint; refusing resume."
                )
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
        metadata["collection_spec_fingerprint"] = fingerprint
        write_episode(shard, episode_id, records, metadata)
        row = {
            "episode_id": episode_id,
            "seed": seed,
            "collection_spec_fingerprint": fingerprint,
            "transitions": len(records["obs"]),
            "shard": str(shard),
            "metadata": metadata,
        }
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, default=_manifest_json_default) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        existing.add(episode_id)
        written.append(episode_id)

    return {
        "shard": str(shard),
        "manifest": str(manifest),
        "written_episode_ids": written,
        "skipped_existing_episode_ids": skipped,
        "episodes_written": len(written),
        "episodes_skipped": len(skipped),
        **reconciliation,
    }
