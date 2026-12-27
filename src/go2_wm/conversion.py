"""Convert checkpoint-backed Go2 rollout NPZ files to episode-oriented HDF5."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import write_episode


def _profile_from_manifest(manifest: dict) -> tuple[str, str]:
    """Recover the profile label from current or legacy Phase 3 manifests."""
    spec = manifest.get("collection_spec") or {}
    explicit = spec.get("profile") or manifest.get("randomization_profile")
    if explicit:
        return str(explicit), "manifest"
    overrides = manifest.get("domain_randomization_overrides") or {}
    name = str(overrides.get("name", ""))
    if name == "ood_low_foot_friction":
        return "ood_low_friction", "legacy_manifest_override_name"
    if not overrides:
        # The recovered Phase 3 ID pilot predates collection_spec metadata.
        return "train_randomized", "legacy_phase3_empty_overrides"
    return "unknown", "unresolved_manifest_profile"


def convert_one(npz_path, shard_path, episode_id=None):
    src = Path(npz_path)
    manifest_path = src.parent / "rollout_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    with np.load(src, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}

    required = (
        "obs__actor", "next_obs__actor", "command_twist",
        "rewards", "terminated", "truncated",
    )
    missing = [key for key in required if key not in d]
    if missing:
        raise ValueError(f"{src} missing {missing}")

    actor = np.asarray(d["obs__actor"], np.float32)
    next_actor = np.asarray(d["next_obs__actor"], np.float32)
    if actor.ndim != 2 or actor.shape[1] < 9 or next_actor.shape != actor.shape:
        raise ValueError("Expected aligned actor observations with at least 9 columns")

    # Actor command fields [6:9] are the planner action, not state.
    obs = np.concatenate((actor[:, :6], actor[:, 9:]), axis=1)
    next_obs = np.concatenate((next_actor[:, :6], next_actor[:, 9:]), axis=1)
    command = np.asarray(d["command_twist"], np.float32)
    n = len(obs)
    if command.shape != (n, 3):
        raise ValueError(f"Expected high-level twist command [N,3], got {command.shape}")

    record = {
        "obs": obs,
        "actions": command,
        "high_level_commands": command,
        "rewards": np.asarray(d["rewards"], np.float32).reshape(n),
        "next_obs": next_obs,
        "terminated": np.asarray(d["terminated"], bool).reshape(n),
        "truncated": np.asarray(d["truncated"], bool).reshape(n),
    }
    if "policy_action_raw" in d:
        record["low_level_actions"] = np.asarray(d["policy_action_raw"], np.float32)
    elif "actions" in d:
        record["low_level_actions"] = np.asarray(d["actions"], np.float32)
    if "obs__critic" in d:
        record["ground_truth_obs"] = np.asarray(d["obs__critic"], np.float32)

    raw_fields = {
        "ground_truth__sim_time": "sim_timestamps",
        "ground_truth__joint_pos": "ground_truth_joint_pos",
        "ground_truth__joint_vel": "ground_truth_joint_vel",
        "ground_truth__joint_acc": "ground_truth_joint_acc",
        "ground_truth__joint_pos_target_entity_order": "ground_truth_joint_pos_target",
        "ground_truth__joint_vel_target_entity_order": "ground_truth_joint_vel_target",
        "ground_truth__joint_effort_target_entity_order": "ground_truth_joint_effort_target",
        "ground_truth__actuator_ctrl": "actuator_ctrl",
        "ground_truth__base_pose_w": "ground_truth_base_pose_w",
        "ground_truth__base_velocity_w": "ground_truth_base_velocity_w",
        "next_ground_truth__sim_time": "next_sim_timestamps",
        "next_ground_truth__joint_pos": "next_ground_truth_joint_pos",
        "next_ground_truth__joint_vel": "next_ground_truth_joint_vel",
        "next_ground_truth__joint_acc": "next_ground_truth_joint_acc",
        "next_ground_truth__joint_pos_target_entity_order": "next_ground_truth_joint_pos_target",
        "next_ground_truth__joint_vel_target_entity_order": "next_ground_truth_joint_vel_target",
        "next_ground_truth__joint_effort_target_entity_order": "next_ground_truth_joint_effort_target",
        "next_ground_truth__actuator_ctrl": "next_actuator_ctrl",
        "next_ground_truth__base_pose_w": "next_ground_truth_base_pose_w",
        "next_ground_truth__base_velocity_w": "next_ground_truth_base_velocity_w",
        "ground_truth__foot_found": "foot_found",
        "ground_truth__foot_force": "foot_force",
        "ground_truth__foot_current_air_time": "foot_current_air_time",
        "ground_truth__foot_last_air_time": "foot_last_air_time",
        "ground_truth__foot_current_contact_time": "foot_current_contact_time",
        "ground_truth__foot_last_contact_time": "foot_last_contact_time",
        "ground_truth__foot_site_pose_w": "foot_site_pose_w",
        "ground_truth__foot_site_velocity_w": "foot_site_velocity_w",
        "next_ground_truth__foot_found": "next_foot_found",
        "next_ground_truth__foot_force": "next_foot_force",
        "next_ground_truth__foot_current_air_time": "next_foot_current_air_time",
        "next_ground_truth__foot_last_air_time": "next_foot_last_air_time",
        "next_ground_truth__foot_current_contact_time": "next_foot_current_contact_time",
        "next_ground_truth__foot_last_contact_time": "next_foot_last_contact_time",
        "next_ground_truth__foot_site_pose_w": "next_foot_site_pose_w",
        "next_ground_truth__foot_site_velocity_w": "next_foot_site_velocity_w",
    }
    for source, destination in raw_fields.items():
        if source in d:
            record[destination] = np.asarray(d[source])

    episode_profile, profile_source = _profile_from_manifest(manifest)
    overrides = manifest.get("domain_randomization_overrides") or {}
    realized = {}
    for key in ("domain__body_ipos", "domain__encoder_bias", "domain__geom_friction"):
        if key in d:
            realized[key.removeprefix("domain__")] = np.asarray(d[key])

    eid = str(episode_id if episode_id is not None else f"{src.parent.name}-{src.stem}")
    metadata = {
        "source_npz": str(src),
        "source_manifest": str(manifest_path),
        "seed": manifest.get("seed"),
        "task": manifest.get("task"),
        "simulator_git_commit": manifest.get("simulator_git_commit"),
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "controller_checkpoint": manifest.get("checkpoint"),
        "control_dt_seconds": manifest.get("control_dt_seconds"),
        "control_frequency_hz": manifest.get("control_frequency_hz"),
        "joint_names_entity_order": manifest.get("joint_names_entity_order"),
        "domain_randomization_overrides": overrides,
        "randomization_events": manifest.get("randomization_events", {}),
        "domain_randomization_realized": realized,
        "randomization_profile": episode_profile,
        "collection_spec": {"profile": episode_profile},
        "profile_inference_source": profile_source,
        "model_observation": "actor proprioception with embedded command [6:9] removed",
        "planner_action": "high-level body-frame twist [vx, vy, yaw_rate]; 12-D PPO action is audit only",
    }
    write_episode(shard_path, eid, record, metadata)
    return {
        "episode_id": eid,
        "profile": episode_profile,
        "transitions": n,
        "obs_dim": obs.shape[1],
        "action_dim": 3,
        "stored_fields": sorted(record),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episode-ids", nargs="*", default=None)
    args = parser.parse_args()
    if args.episode_ids and len(args.episode_ids) != len(args.inputs):
        parser.error("--episode-ids needs one ID per input")
    output = []
    for index, path in enumerate(args.inputs):
        episode_id = args.episode_ids[index] if args.episode_ids else None
        output.append(convert_one(path, args.output, episode_id))
    print(json.dumps({"output": args.output, "episodes": output}, indent=2))


if __name__ == "__main__":
    main()
