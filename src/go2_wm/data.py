"""Episode-oriented HDF5 storage. Each episode is an atomic split unit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import h5py
import numpy as np

REQUIRED = ("obs", "actions", "rewards", "next_obs", "terminated", "truncated")
OPTIONAL = ("ground_truth_obs", "high_level_commands", "low_level_actions", "rgb", "depth", "frame_timestamps", "sim_timestamps", "timestamps",
            "ground_truth_joint_pos", "ground_truth_joint_vel", "ground_truth_base_pose_w", "ground_truth_base_velocity_w",
            "next_ground_truth_joint_pos", "next_ground_truth_joint_vel", "next_ground_truth_base_pose_w", "next_ground_truth_base_velocity_w",
            "foot_found", "foot_force", "foot_site_pose_w", "foot_site_velocity_w")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize metadata value of type {type(value).__name__}")


def _array(value, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind in "fc" and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def validate_episode(record: Mapping[str, object]) -> int:
    missing = [key for key in REQUIRED if key not in record]
    if missing:
        raise ValueError(f"Missing required episode fields: {missing}")
    arrays = {key: _array(record[key], key) for key in REQUIRED}
    n = len(arrays["obs"])
    if n < 1:
        raise ValueError("An episode must contain at least one transition")
    for key, arr in arrays.items():
        if len(arr) != n:
            raise ValueError(f"{key} has {len(arr)} rows; expected {n}")
    if arrays["obs"].ndim != 2 or arrays["next_obs"].ndim != 2:
        raise ValueError("obs and next_obs must be [transitions, features]")
    if arrays["actions"].ndim != 2:
        raise ValueError("actions must be [transitions, action_features]")
    if arrays["rewards"].reshape(n, -1).shape[1] != 1:
        raise ValueError("rewards must contain one scalar per transition")
    for key in ("terminated", "truncated"):
        if arrays[key].reshape(n, -1).shape[1] != 1:
            raise ValueError(f"{key} must contain one boolean per transition")
    if arrays["obs"].shape != arrays["next_obs"].shape:
        raise ValueError("obs and next_obs must have identical feature dimensions")
    for key in ("ground_truth_obs", "high_level_commands", "low_level_actions", "sim_timestamps", "timestamps",
                "ground_truth_joint_pos", "ground_truth_joint_vel", "ground_truth_base_pose_w", "ground_truth_base_velocity_w",
                "next_ground_truth_joint_pos", "next_ground_truth_joint_vel", "next_ground_truth_base_pose_w", "next_ground_truth_base_velocity_w",
                "foot_found", "foot_force", "foot_site_pose_w", "foot_site_velocity_w"):
        if key in record and len(_array(record[key], key)) != n:
            raise ValueError(f"{key} must have one row per transition ({n})")
    for key in ("rgb", "depth", "frame_timestamps"):
        if key in record and len(_array(record[key], key)) == 0:
            raise ValueError(f"{key} is present but empty")
    if "rgb" in record and "frame_timestamps" in record and len(record["rgb"]) != len(record["frame_timestamps"]):
        raise ValueError("rgb and frame_timestamps must have equal frame counts")
    if "depth" in record and "frame_timestamps" in record and len(record["depth"]) != len(record["frame_timestamps"]):
        raise ValueError("depth and frame_timestamps must have equal frame counts")
    return n


def write_episode(shard_path: str | Path, episode_id: str, record: Mapping[str, object],
                  episode_metadata: Mapping[str, object] | None = None) -> None:
    """Write one complete episode. Existing episode IDs are rejected, never overwritten."""
    n = validate_episode(record)
    path = Path(shard_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as h5:
        root = h5.require_group("episodes")
        if episode_id in root:
            raise ValueError(f"Episode {episode_id!r} already exists in {path}")
        group = root.create_group(str(episode_id))
        group.attrs["num_transitions"] = n
        group.attrs["metadata_json"] = json.dumps(dict(episode_metadata or {}), sort_keys=True, default=_json_default)
        for key in REQUIRED + OPTIONAL:
            if key not in record:
                continue
            arr = _array(record[key], key)
            compression = "gzip" if arr.ndim >= 1 and arr.size > 64 else None
            group.create_dataset(key, data=arr, compression=compression, shuffle=bool(compression))
        h5.attrs["schema_version"] = "1.0"
        h5.attrs["episode_storage"] = "one group per complete episode"


def list_episodes(shard_path: str | Path) -> list[str]:
    with h5py.File(shard_path, "r") as h5:
        if "episodes" not in h5:
            return []
        return sorted(h5["episodes"].keys())


def load_episodes(shard_path: str | Path, episode_ids: list[str] | None = None):
    """Yield (episode_id, dict-of-arrays, metadata-dict) from a shard."""
    with h5py.File(shard_path, "r") as h5:
        if "episodes" not in h5:
            return
        ids = sorted(h5["episodes"].keys()) if episode_ids is None else episode_ids
        for eid in ids:
            group = h5["episodes"][eid]
            record = {key: group[key][...] for key in group.keys()}
            metadata = json.loads(group.attrs.get("metadata_json", "{}"))
            yield eid, record, metadata
