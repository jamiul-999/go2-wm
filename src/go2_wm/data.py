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
            "foot_found", "foot_force", "foot_site_pose_w", "foot_site_velocity_w",
            "imu_accel", "imu_gyro", "imu_timestamps", "rgb_timestamps", "depth_timestamps",
            "contact_state", "contact_force", "contact_timestamps")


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
    # Asynchronous modalities retain their native sample count and clock.
    stream_pairs = {
        "imu_accel": "imu_timestamps", "imu_gyro": "imu_timestamps",
        "rgb": "rgb_timestamps", "depth": "depth_timestamps",
        "contact_state": "contact_timestamps", "contact_force": "contact_timestamps",
    }
    for stream, timestamp_key in stream_pairs.items():
        if stream not in record:
            continue
        values = _array(record[stream], stream)
        if values.ndim < 1 or len(values) == 0:
            raise ValueError(f"{stream} is present but empty")
        if stream in ("rgb", "depth") and timestamp_key not in record and "frame_timestamps" in record:
            timestamp_key = "frame_timestamps"
        if timestamp_key not in record:
            raise ValueError(f"{stream} requires {timestamp_key} for temporal alignment")
        timestamps = _array(record[timestamp_key], timestamp_key).reshape(-1)
        if len(values) != len(timestamps):
            raise ValueError(f"{stream} has {len(values)} samples but {timestamp_key} has {len(timestamps)}")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
            raise ValueError(f"{timestamp_key} must be strictly increasing")
    for timestamp_key in ("imu_timestamps", "rgb_timestamps", "depth_timestamps", "contact_timestamps", "frame_timestamps"):
        if timestamp_key in record and len(_array(record[timestamp_key], timestamp_key)) == 0:
            raise ValueError(f"{timestamp_key} is present but empty")
    for key in ("imu_accel", "imu_gyro", "contact_force"):
        if key in record and (np.asarray(record[key]).ndim != 2 or np.asarray(record[key]).shape[1] != 3):
            raise ValueError(f"{key} must have shape [samples, 3]")
    if "rgb" in record and "frame_timestamps" in record and "rgb_timestamps" not in record and len(record["rgb"]) != len(record["frame_timestamps"]):
        raise ValueError("rgb and frame_timestamps must have equal frame counts")
    if "depth" in record and "frame_timestamps" in record and "depth_timestamps" not in record and len(record["depth"]) != len(record["frame_timestamps"]):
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
        v11_fields = {"imu_accel", "imu_gyro", "imu_timestamps", "rgb_timestamps", "depth_timestamps", "contact_state", "contact_force", "contact_timestamps"}
        version = "1.1" if v11_fields.intersection(record) else "1.0"
        previous = str(h5.attrs.get("schema_version", version))
        h5.attrs["schema_version"] = "1.1" if "1.1" in (previous, version) else "1.0"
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
