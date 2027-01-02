"""Episode-oriented, interruption-safe HDF5 storage.

Each complete episode is an atomic split unit. Writes first go to a private
pending group and become visible only after all arrays and metadata are flushed.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np

REQUIRED = ("obs", "actions", "rewards", "next_obs", "terminated", "truncated")
OPTIONAL = (
    "ground_truth_obs", "next_ground_truth_obs",
    "high_level_commands", "low_level_actions", "policy_actions_raw",
    "rgb", "depth", "depth_valid", "frame_timestamps", "sim_timestamps", "next_sim_timestamps", "timestamps",
    "ground_truth_joint_pos", "ground_truth_joint_vel", "ground_truth_joint_acc",
    "ground_truth_joint_pos_target", "ground_truth_joint_vel_target",
    "ground_truth_joint_effort_target", "actuator_ctrl",
    "ground_truth_base_pose_w", "ground_truth_base_velocity_w",
    "next_ground_truth_joint_pos", "next_ground_truth_joint_vel", "next_ground_truth_joint_acc",
    "next_ground_truth_joint_pos_target", "next_ground_truth_joint_vel_target",
    "next_ground_truth_joint_effort_target", "next_actuator_ctrl",
    "next_ground_truth_base_pose_w", "next_ground_truth_base_velocity_w",
    "foot_found", "foot_force", "foot_current_air_time", "foot_last_air_time",
    "foot_current_contact_time", "foot_last_contact_time",
    "foot_site_pose_w", "foot_site_velocity_w",
    "next_foot_found", "next_foot_force", "next_foot_current_air_time",
    "next_foot_last_air_time", "next_foot_current_contact_time",
    "next_foot_last_contact_time", "next_foot_site_pose_w", "next_foot_site_velocity_w",
    "imu_accel", "imu_gyro", "imu_timestamps", "rgb_timestamps", "depth_timestamps",
    "observation_timestamps", "next_observation_timestamps",
    "contact_state", "contact_force", "contact_timestamps",
)

_TRANSITION_ALIGNED = tuple(
    key for key in OPTIONAL
    if key not in {
        "rgb", "depth", "depth_valid", "frame_timestamps", "imu_accel", "imu_gyro",
        "imu_timestamps", "rgb_timestamps", "depth_timestamps",
        "contact_state", "contact_force", "contact_timestamps",
    }
)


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
    for key in _TRANSITION_ALIGNED:
        if key in record and len(_array(record[key], key)) != n:
            raise ValueError(f"{key} must have one row per transition ({n})")

    # Asynchronous modalities retain their native sample count and clock.
    stream_pairs = {
        "imu_accel": "imu_timestamps", "imu_gyro": "imu_timestamps",
        "rgb": "rgb_timestamps", "depth": "depth_timestamps",
        "depth_valid": "depth_timestamps",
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
    for timestamp_key in (
        "sim_timestamps", "next_sim_timestamps", "timestamps", "imu_timestamps",
        "rgb_timestamps", "depth_timestamps", "contact_timestamps", "frame_timestamps",
    ):
        if timestamp_key in record:
            timestamps = _array(record[timestamp_key], timestamp_key).reshape(-1)
            if len(timestamps) == 0:
                raise ValueError(f"{timestamp_key} is present but empty")
            if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
                raise ValueError(f"{timestamp_key} must be strictly increasing")
    for timestamp_key in ("observation_timestamps", "next_observation_timestamps"):
        if timestamp_key in record:
            timestamps = _array(record[timestamp_key], timestamp_key).reshape(-1)
            if len(timestamps) != n or np.any(np.diff(timestamps) < 0):
                raise ValueError(f"{timestamp_key} must be non-decreasing with one value per transition")
    for key in ("imu_accel", "imu_gyro", "contact_force"):
        if key in record and (
            np.asarray(record[key]).ndim != 2 or np.asarray(record[key]).shape[1] != 3
        ):
            raise ValueError(f"{key} must have shape [samples, 3]")
    if "rgb" in record:
        rgb = np.asarray(record["rgb"])
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("rgb must be uint8 with shape [frames, height, width, 3]")
    if "depth" in record:
        depth = np.asarray(record["depth"])
        if depth.ndim not in (3, 4) or (depth.ndim == 4 and depth.shape[-1] != 1):
            raise ValueError("depth must have shape [frames, height, width] or [frames, height, width, 1]")
    if "depth_valid" in record:
        if "depth" not in record or np.asarray(record["depth_valid"]).shape != np.asarray(record["depth"]).shape:
            raise ValueError("depth_valid must have the same shape as depth")
        valid = np.asarray(record["depth_valid"])
        if not np.isin(valid, (0, 1, False, True)).all():
            raise ValueError("depth_valid must contain only binary validity values")
    if "rgb" in record and "depth" in record:
        # Each camera stream has its own clock and must share image geometry.
        required = ("rgb_timestamps", "depth_timestamps", "depth_valid")
        missing = [key for key in required if key not in record]
        if missing:
            raise ValueError(f"RGB-D record is missing required arrays: {missing}")
        rgb, depth = np.asarray(record["rgb"]), np.asarray(record["depth"])
        depth_hw = depth.shape[1:3]
        if rgb.shape[1:3] != depth_hw:
            raise ValueError("RGB and depth image dimensions must match")
        if np.asarray(record["depth_valid"]).shape not in (depth.shape, (*depth.shape[:3],)):
            raise ValueError("depth_valid must match depth frame dimensions")
        if not np.isfinite(depth).all() or np.any(depth < 0):
            raise ValueError("depth must contain finite non-negative metric values")
        validity=np.asarray(record["depth_valid"],dtype=bool)
        depth_for_mask=depth[...,0] if depth.ndim==4 else depth
        if validity.ndim==4: validity=validity[...,0]
        if np.any(validity & (depth_for_mask<=0)):
            raise ValueError("valid depth pixels must have positive metric depth")
        rt = np.asarray(record["rgb_timestamps"], dtype=np.float64).reshape(-1)
        dt = np.asarray(record["depth_timestamps"], dtype=np.float64).reshape(-1)
        if not np.isfinite(rt).all() or not np.isfinite(dt).all():
            raise ValueError("RGB-D timestamps must be finite")
        tolerance = float(record.get("sync_tolerance_seconds", 0.051))
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("sync_tolerance_seconds must be finite and non-negative")
        nearest = np.min(np.abs(rt[:, None] - dt[None, :]), axis=1)
        if np.any(nearest > tolerance):
            raise ValueError("RGB-D streams exceed synchronization tolerance")
    if ("rgb" in record and "frame_timestamps" in record and "rgb_timestamps" not in record
            and len(record["frame_timestamps"]) != len(record["rgb"])):
        raise ValueError("rgb and frame_timestamps must have equal frame counts")
    if ("depth" in record and "frame_timestamps" in record and "depth_timestamps" not in record
            and len(record["frame_timestamps"]) != len(record["depth"])):
        raise ValueError("depth and frame_timestamps must have equal frame counts")
    return n


def _validate_episode_id(episode_id: str) -> str:
    value = str(episode_id)
    if not value or "/" in value or value.startswith("_pending_"):
        raise ValueError("episode_id must be a non-empty HDF5 group name without '/'")
    return value


def write_episode(
    shard_path: str | Path,
    episode_id: str,
    record: Mapping[str, object],
    episode_metadata: Mapping[str, object] | None = None,
) -> None:
    """Atomically publish one complete episode; never replace a committed ID."""
    episode_id = _validate_episode_id(episode_id)
    n = validate_episode(record)
    path = Path(shard_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending_id = f"_pending_{episode_id}"
    with h5py.File(path, "a") as h5:
        root = h5.require_group("episodes")
        if episode_id in root:
            raise ValueError(f"Episode {episode_id!r} already exists in {path}")
        # A pending group is never a completed episode. A previous interrupted
        # attempt with the same ID can safely be discarded and regenerated.
        if pending_id in root:
            del root[pending_id]
            h5.flush()
        group = root.create_group(pending_id)
        group.attrs["num_transitions"] = n
        group.attrs["commit_state"] = "pending"
        group.attrs["episode_id"] = episode_id
        try:
            group.attrs["metadata_json"] = json.dumps(
                dict(episode_metadata or {}), sort_keys=True, default=_json_default
            )
            for key in REQUIRED + OPTIONAL:
                if key not in record:
                    continue
                arr = _array(record[key], key)
                compression = "gzip" if arr.ndim >= 1 and arr.size > 64 else None
                group.create_dataset(
                    key, data=arr, compression=compression, shuffle=bool(compression)
                )
            v11_fields = {
                "imu_accel", "imu_gyro", "imu_timestamps", "rgb_timestamps",
                "depth_timestamps", "observation_timestamps", "next_observation_timestamps",
                "contact_state", "contact_force", "contact_timestamps",
            }
            version = "1.1" if v11_fields.intersection(record) else "1.0"
            previous = str(h5.attrs.get("schema_version", version))
            h5.attrs["schema_version"] = "1.1" if "1.1" in (previous, version) else "1.0"
            group.attrs["commit_state"] = "complete"
            h5.flush()
            # HDF5 link move is the publication point: readers never see a partly
            # populated group under the stable episode ID.
            root.move(pending_id, episode_id)
            h5.flush()
        except Exception:
            if pending_id in root:
                del root[pending_id]
                h5.flush()
            raise
        h5.attrs["episode_storage"] = "atomic staging group per complete episode"


def list_episodes(shard_path: str | Path) -> list[str]:
    with h5py.File(shard_path, "r") as h5:
        if "episodes" not in h5:
            return []
        return sorted(
            name for name, group in h5["episodes"].items()
            if not name.startswith("_pending_")
            and str(group.attrs.get("commit_state", "complete")) == "complete"
        )


def load_episodes(shard_path: str | Path, episode_ids: list[str] | None = None):
    """Yield (episode_id, dict-of-arrays, metadata-dict) for committed episodes."""
    with h5py.File(shard_path, "r") as h5:
        if "episodes" not in h5:
            return
        ids = (
            sorted(name for name in h5["episodes"] if not name.startswith("_pending_"))
            if episode_ids is None else episode_ids
        )
        for eid in ids:
            if eid not in h5["episodes"] or eid.startswith("_pending_"):
                raise KeyError(f"Episode {eid!r} is not a committed episode in {shard_path}")
            group = h5["episodes"][eid]
            if str(group.attrs.get("commit_state", "complete")) != "complete":
                raise ValueError(f"Episode {eid!r} is not committed")
            record = {key: group[key][...] for key in group}
            metadata = json.loads(group.attrs.get("metadata_json", "{}"))
            yield eid, record, metadata
