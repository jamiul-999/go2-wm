#!/usr/bin/env python3
"""Extract canonical 50-Hz Go2 proprioception from a QuadSLAM ROS1 bag.

Requires ROS1 rosbag and the QuadSLAM unitree_legged_msgs package sourced.
Only /low_state is read. Measured velocity is never substituted for a command.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def _get(obj, *names):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise AttributeError(f"None of {names} exists on {type(obj).__name__}")


def _vec3(value):
    if all(hasattr(value, k) for k in ("x", "y", "z")):
        return np.asarray([value.x, value.y, value.z], np.float64)
    return np.asarray(value, np.float64).reshape(3)


def _quat_wxyz(value, order):
    if all(hasattr(value, k) for k in ("x", "y", "z", "w")):
        return np.asarray([value.w, value.x, value.y, value.z], np.float64)
    q = np.asarray(value, np.float64).reshape(4)
    return q if order == "wxyz" else q[[3, 0, 1, 2]]


def _message_timestamp(msg, bag_stamp):
    """Prefer QuadSLAM's added synchronized LowState.time field when readable."""
    for name in ("time", "stamp"):
        if not hasattr(msg, name):
            continue
        value = getattr(msg, name)
        if hasattr(value, "to_sec"):
            result = float(value.to_sec())
        elif hasattr(value, "secs"):
            result = float(value.secs) + float(getattr(value, "nsecs", 0)) * 1e-9
        elif isinstance(value, (int, float, np.integer, np.floating)):
            result = float(value)
        else:
            continue
        if np.isfinite(result):
            return result, f"LowState.{name}"
    return float(bag_stamp.to_sec()), "ROS bag record timestamp"


def _gravity_body(q):
    q = np.asarray(q, np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid IMU quaternion")
    w, x, y, z = q / norm
    R = np.asarray([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return R.T @ np.asarray([0., 0., -1.])


def _downsample(t, arrays, hz):
    t = np.asarray(t, np.float64)
    dt = 1.0 / hz
    grid = np.arange(t[0], t[-1] + 1e-9, dt)
    idx = np.searchsorted(t, grid)
    idx = np.clip(idx, 0, len(t)-1)
    prev = np.maximum(idx-1, 0)
    idx = np.where(np.abs(t[prev]-grid) < np.abs(t[idx]-grid), prev, idx)
    keep = np.concatenate(([True], np.diff(idx) > 0))
    idx = idx[keep]
    sampled_t = t[idx]
    if len(sampled_t) < 3:
        raise ValueError("Fewer than 3 samples after downsampling")
    if np.any(np.diff(sampled_t) > dt*1.5):
        raise ValueError("Large timestamp gap after downsampling; split the sequence")
    return sampled_t, [np.asarray(a)[idx] for a in arrays]


def extract_bag(bag_path, output, topic="/low_state", target_hz=50.0,
                quaternion_order="wxyz", bag_sha256=None):
    try:
        import rosbag
    except ImportError as exc:
        raise RuntimeError("Run in a sourced ROS1 environment with rosbag installed") from exc
    ts, gyros, gravities, qpos, qvel = [], [], [], [], []
    timestamp_sources = set()
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _topic, msg, stamp in bag.read_messages(topics=[topic]):
            imu = _get(msg, "imu", "imu_state")
            gyro = _vec3(_get(imu, "gyroscope", "gyro", "angular_velocity"))
            quat = _quat_wxyz(_get(imu, "quaternion", "quat", "orientation"), quaternion_order)
            motors = list(_get(msg, "motorState", "motor_state"))
            if len(motors) < 12:
                raise ValueError(f"{bag_path}: expected >=12 motor states, got {len(motors)}")
            # Unitree Go2 SDK order: FR, FL, RR, RL; hip, thigh, calf.
            q = np.asarray([float(m.q) for m in motors[:12]], np.float32)
            dq = np.asarray([float(m.dq) for m in motors[:12]], np.float32)
            sample_time, time_source = _message_timestamp(msg, stamp)
            ts.append(sample_time)
            timestamp_sources.add(time_source)
            gyros.append(gyro); gravities.append(_gravity_body(quat))
            qpos.append(q); qvel.append(dq)
    if len(ts) < 10:
        raise ValueError(f"{bag_path}: too few /low_state messages")
    if len(timestamp_sources) != 1:
        raise ValueError(f"{bag_path}: mixed timestamp sources in one sequence: {sorted(timestamp_sources)}")
    ts = np.asarray(ts, np.float64)
    order = np.argsort(ts)
    ts = ts[order]
    arrays = [np.asarray(x)[order] for x in (gyros, gravities, qpos, qvel)]
    if np.any(np.diff(ts) <= 0):
        raise ValueError("Bag timestamps are duplicated or non-monotonic")
    ts, arrays = _downsample(ts, arrays, target_hz)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, timestamps=ts, gyro_body=arrays[0].astype(np.float32),
                        gravity_body=arrays[1].astype(np.float32),
                        joint_pos=arrays[2].astype(np.float32),
                        joint_vel=arrays[3].astype(np.float32))
    manifest = {"source_dataset": "Quadruped-SLAM / QuadSLAM",
        "source_dataset_url": "https://github.com/EN3D-Lab/Quadruped-SLAM-dataset",
        "source_bag": str(bag_path), "bag_sha256": bag_sha256,
        "extractor": "phase11_extract_quadslam_ros1.py", "extractor_version": 1,
        "samples": len(ts), "target_hz": target_hz, "topic": topic,
        "joint_order": "FR_hip,FR_thigh,FR_calf,FL_hip,FL_thigh,FL_calf,RR_hip,RR_thigh,RR_calf,RL_hip,RL_thigh,RL_calf",
        "timestamp_source": sorted(timestamp_sources), "quaternion_order": quaternion_order,
        "license_status": "Check current dataset repository license and citation terms before use."}
    Path(output).with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    return {"bag": str(bag_path), "output": str(output), "manifest": str(Path(output).with_suffix(".json")),
            "samples": len(ts), "target_hz": target_hz, "topic": topic,
            "joint_order": manifest["joint_order"], "timestamp_source": manifest["timestamp_source"],
            "quaternion_order": quaternion_order, "bag_sha256": bag_sha256}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bag", required=True); p.add_argument("--output", required=True)
    p.add_argument("--topic", default="/low_state"); p.add_argument("--target-hz", type=float, default=50.0)
    p.add_argument("--quaternion-order", choices=["wxyz", "xyzw"], default="wxyz")
    p.add_argument("--bag-sha256", default=None)
    a = p.parse_args()
    print(extract_bag(a.bag, a.output, a.topic, a.target_hz, a.quaternion_order, a.bag_sha256))


if __name__ == "__main__":
    main()
