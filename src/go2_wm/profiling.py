"""Profile HDF5 dataset size, modality coverage and collection-scale estimates."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

IMAGE_KEYS = {"rgb", "depth", "depth_valid"}
TIMESTAMP_KEYS = {
    "sim_timestamps", "next_sim_timestamps", "imu_timestamps",
    "rgb_timestamps", "depth_timestamps", "timestamps", "frame_timestamps",
    "contact_timestamps",
}


def profile_dataset(shard_path, target_episodes=None, target_steps_per_episode=None):
    shard = Path(shard_path)
    if not shard.is_file():
        raise FileNotFoundError(shard)
    episodes = []
    profiles = Counter()
    roles = Counter()
    modality_bytes = defaultdict(int)
    dataset_samples = Counter()
    lengths = []
    image_shapes = defaultdict(set)
    with h5py.File(shard, "r") as h5:
        if "episodes" not in h5:
            raise ValueError("HDF5 shard is missing /episodes")
        for episode_id, group in h5["episodes"].items():
            if episode_id.startswith("_pending_"):
                continue
            if str(group.attrs.get("commit_state", "complete")) != "complete":
                continue
            episodes.append(episode_id)
            transitions = int(group.attrs.get("num_transitions", len(group["rewards"])))
            lengths.append(transitions)
            metadata = json.loads(group.attrs.get("metadata_json", "{}"))
            spec = metadata.get("collection_spec", {})
            profile_name = str(spec.get("profile", metadata.get("randomization_profile", "unspecified")))
            role = str(spec.get("metadata", {}).get(
                "split_role", "ood" if profile_name.startswith("ood_") else "id"
            ))
            profiles[profile_name] += 1
            roles[role] += 1
            for key, dataset in group.items():
                stored = int(dataset.id.get_storage_size())
                if key in IMAGE_KEYS:
                    family = "images"
                    image_shapes[key].add(tuple(dataset.shape[1:]))
                elif key in TIMESTAMP_KEYS:
                    family = "timestamps"
                elif key.startswith("ground_truth") or key.startswith("next_ground_truth"):
                    family = "simulator_ground_truth"
                elif key.startswith("foot_") or key.startswith("next_foot_") or key.startswith("contact_"):
                    family = "contacts"
                elif key.startswith("imu_"):
                    family = "imu"
                elif key in {"obs", "next_obs"}:
                    family = "model_observation"
                elif key in {"actions", "high_level_commands", "low_level_actions", "policy_actions_raw"}:
                    family = "actions"
                else:
                    family = "other"
                modality_bytes[family] += stored
                dataset_samples[key] += int(dataset.shape[0]) if dataset.ndim else 1
    if not episodes:
        raise ValueError("No committed episodes found")
    file_bytes = shard.stat().st_size
    count = len(episodes)
    transitions = int(sum(lengths))
    scale = None
    if target_episodes is not None:
        if target_episodes < 1:
            raise ValueError("target_episodes must be positive")
        multiplier = target_episodes / count
        if target_steps_per_episode is not None:
            if target_steps_per_episode < 1:
                raise ValueError("target_steps_per_episode must be positive")
            multiplier *= target_steps_per_episode / float(np.mean(lengths))
        estimated = int(file_bytes * multiplier)
        scale = {
            "target_episodes": int(target_episodes),
            "target_steps_per_episode": target_steps_per_episode,
            "estimated_file_bytes": estimated,
            "estimated_file_gib": float(estimated / (1024 ** 3)),
            "method": (
                "linear extrapolation from observed HDF5 size; actual compression, "
                "episode length and camera occupancy may differ"
            ),
        }
    modality_total = max(sum(modality_bytes.values()), 1)
    return {
        "shard": str(shard.resolve()),
        "episode_count": count,
        "transition_count": transitions,
        "episode_length": {
            "min": int(min(lengths)),
            "median": float(np.median(lengths)),
            "mean": float(np.mean(lengths)),
            "max": int(max(lengths)),
        },
        "file_bytes": int(file_bytes),
        "file_gib": float(file_bytes / (1024 ** 3)),
        "mean_bytes_per_episode": float(file_bytes / count),
        "mean_bytes_per_transition": float(file_bytes / max(transitions, 1)),
        "modality_storage_bytes": dict(sorted(modality_bytes.items())),
        "modality_storage_fraction": {
            key: float(value / modality_total)
            for key, value in sorted(modality_bytes.items())
        },
        "dataset_sample_counts": dict(sorted(dataset_samples.items())),
        "image_frame_shapes": {
            key: [list(shape) for shape in sorted(values)]
            for key, values in sorted(image_shapes.items())
        },
        "collection_profiles": dict(sorted(profiles.items())),
        "split_roles": dict(sorted(roles.items())),
        "scale_estimate": scale,
        "warning": (
            "This estimates storage, not collection runtime or statistical sufficiency. "
            "Profile simulator throughput separately before scaling."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True)
    parser.add_argument("--target-episodes", type=int, default=None)
    parser.add_argument("--target-steps-per-episode", type=int, default=None)
    parser.add_argument("--output", default="outputs/dataset_storage_profile.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing storage profile: {output}")
    result = profile_dataset(
        args.shard, args.target_episodes, args.target_steps_per_episode
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "episodes": result["episode_count"],
        "transitions": result["transition_count"],
        "file_gib": result["file_gib"],
        "scale_estimate": result["scale_estimate"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
