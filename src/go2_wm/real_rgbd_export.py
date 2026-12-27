#!/usr/bin/env python3
"""Decode the public realworld_go2_task0 LeRobot RGB-D episodes to NPZ.

Install/pin LeRobot separately in Kaggle; the exporter makes one episode-sized
NPZ at a time and retains the source action only as measured velocity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ID = "nullPointerExcept1on/realworld_go2_task0"


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _hwc(value, channels):
    a = _array(value)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 3 and a.shape[0] == channels:
        a = np.moveaxis(a, 0, -1)
    if a.ndim != 3 or a.shape[-1] != channels:
        raise ValueError(f"Expected decoded image with {channels} channels, got {a.shape}")
    return a


def export(repo_id=REPO_ID, output_dir="outputs/real_rgbd_npz", revision=None,
           episode_limit=None):
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("Install a pinned LeRobot release that reads LeRobot v3 datasets") from exc
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = LeRobotDataset(repo_id, revision=revision, depth_output_unit="m")
    meta = dataset.meta
    features = getattr(meta, "features", {}) or {}
    rgb_key = "observation.images.front"
    depth_key = "observation.images.front_depth"
    if rgb_key not in features or depth_key not in features:
        raise ValueError(f"Expected dataset camera keys {rgb_key!r} and {depth_key!r}")
    episodes = int(meta.total_episodes)
    if episode_limit is not None:
        episodes = min(episodes, int(episode_limit))
    outputs = []
    for episode_id in range(episodes):
        # Public LeRobotDataset supports episode selection; this bounds memory to
        # one episode while retaining the dataset's native video decoder.
        ep = LeRobotDataset(repo_id, episodes=[episode_id], revision=revision,
                            depth_output_unit="m")
        rgbs, depths, stamps, measured = [], [], [], []
        for i in range(len(ep)):
            sample = ep[i]
            if int(_array(sample["episode_index"]).reshape(-1)[0]) != episode_id:
                raise ValueError("LeRobot episode selection returned a mismatched episode")
            rgb = _hwc(sample[rgb_key], 3)
            depth = _hwc(sample[depth_key], 1)
            stamp = float(_array(sample["timestamp"]).reshape(-1)[0])
            action = _array(sample["action"]).astype(np.float32).reshape(-1)
            if action.shape != (3,):
                raise ValueError("Published velocity field must have 3 entries")
            rgbs.append(rgb.astype(np.uint8, copy=False))
            depths.append(depth[..., 0].astype(np.float32, copy=False))
            stamps.append(stamp)
            measured.append(action)
        if len(stamps) < 2:
            raise ValueError(f"Episode {episode_id} has fewer than two decoded frames")
        ts = np.asarray(stamps, dtype=np.float64)
        if np.any(np.diff(ts) <= 0):
            raise ValueError(f"Episode {episode_id} timestamps are not strictly increasing")
        npz_path = output / f"episode_{episode_id:03d}.npz"
        np.savez_compressed(npz_path, rgb=np.stack(rgbs), depth=np.stack(depths),
            rgb_timestamps=ts, depth_timestamps=ts,
            measured_velocity=np.stack(measured).astype(np.float32),
            episode_ids=np.asarray([str(episode_id)]))
        outputs.append(str(npz_path))
        del ep, rgbs, depths, stamps, measured
    info = getattr(meta, "info", {}) or {}
    depth_feature = features[depth_key]
    depth_info = depth_feature.get("info", {}) if isinstance(depth_feature, dict) else {}
    provenance = {"source_dataset": repo_id,
        "source_url": f"https://huggingface.co/datasets/{repo_id}",
        "source_revision": str(getattr(meta, "revision", revision or "unresolved")),
        "license": "apache-2.0", "citation": "Dataset card currently lists [More Information Needed].",
        "episode_id_namespace": "LeRobot episode_index; stringified integer",
        "timestamp_convention": "LeRobot per-row timestamp in seconds within each episode; RGB and depth are read from the same indexed row.",
        "fps": int(getattr(meta, "fps", info.get("fps", 10))),
        "camera_metadata": {"rgb_key": rgb_key, "rgb_feature": features.get(rgb_key),
                            "depth_key": depth_key, "depth_feature": depth_feature},
        "depth_encoding": {"unit": "m", "source_unit": depth_info.get("depth_unit", "mm"),
            "decoder": "LeRobotDataset depth_output_unit=m", "video_info": depth_info},
        "action_semantics": "Dataset action is measured body velocity [vx, vy, vyaw] from the robot remote recording; not a commanded action.",
        "proprioception_available": False,
        "note": "Source observation.state is a 7-D task state and is not a Go2 proprioceptive joint/IMU record; it is not imported."}
    metadata_path = output / "dataset_metadata.json"
    if metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite metadata: {metadata_path}")
    metadata_path.write_text(json.dumps(provenance, indent=2))
    return {"episode_npz": outputs, "metadata": str(metadata_path),
            "source_revision": provenance["source_revision"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default=REPO_ID)
    p.add_argument("--revision", default=None, help="Pin a Hugging Face dataset commit")
    p.add_argument("--output-dir", default="outputs/real_rgbd_npz")
    p.add_argument("--episode-limit", type=int, default=None)
    a = p.parse_args()
    print(json.dumps(export(a.repo_id, a.output_dir, a.revision, a.episode_limit), indent=2))


if __name__ == "__main__":
    main()
