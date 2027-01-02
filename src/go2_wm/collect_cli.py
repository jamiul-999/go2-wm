"""CLI for collecting episode shards using the exact pinned Unitree Go2 adapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .collector import collect_batch
from .mjlab_adapter import (
    PINNED_UNITREE_COMMIT,
    TWIST_HIGH,
    TWIST_LOW,
    PinnedGo2MjlabAdapter,
)


def profile_overrides(profile: str) -> dict:
    fixed_com = {"0": [0.0, 0.0], "1": [0.0, 0.0], "2": [0.0, 0.0]}
    fixed_mass = [0.0, 0.0]
    fixed_kp = [1.0, 1.0]
    fixed_kd = [1.0, 1.0]
    fixed_effort = [1.0, 1.0]
    if profile in (
        "ood_sensor_noise", "ood_observation_delay", "ood_joint_position_dropout",
        "ood_rough_terrain", "ood_push_disturbance",
    ):
        profile = "nominal"
    if profile == "nominal":
        return {"foot_friction_ranges": [1.0, 1.0], "encoder_bias_range": [0.0, 0.0],
                "base_com_ranges": fixed_com, "body_mass_log_scale_range": fixed_mass,
                "actuator_kp_scale_range": fixed_kp, "actuator_kd_scale_range": fixed_kd,
                "actuator_effort_scale_range": fixed_effort}
    if profile == "train_randomized":
        return {"foot_friction_ranges": [0.5, 1.5], "encoder_bias_range": [-0.015, 0.015],
                "base_com_ranges": {"0": [-0.03, 0.03], "1": [-0.03, 0.03], "2": [-0.03, 0.03]},
                "body_mass_log_scale_range": [-0.05, 0.05],
                "actuator_kp_scale_range": [0.9, 1.1], "actuator_kd_scale_range": [0.9, 1.1],
                "actuator_effort_scale_range": [0.9, 1.1]}
    if profile == "ood_low_friction":
        return {"foot_friction_ranges": [0.15, 0.25], "encoder_bias_range": [0.0, 0.0],
                "base_com_ranges": fixed_com, "body_mass_log_scale_range": fixed_mass,
                "actuator_kp_scale_range": fixed_kp, "actuator_kd_scale_range": fixed_kd,
                "actuator_effort_scale_range": fixed_effort}
    if profile == "ood_com_shift":
        return {"foot_friction_ranges": [1.0, 1.0], "encoder_bias_range": [0.0, 0.0],
                "base_com_ranges": {"0": [0.05, 0.05], "1": [0.0, 0.0], "2": [0.0, 0.0]},
                "body_mass_log_scale_range": fixed_mass,
                "actuator_kp_scale_range": fixed_kp, "actuator_kd_scale_range": fixed_kd,
                "actuator_effort_scale_range": fixed_effort}
    if profile == "ood_mass_scale":
        return {"foot_friction_ranges": [1.0, 1.0], "encoder_bias_range": [0.0, 0.0],
                "base_com_ranges": fixed_com, "body_mass_log_scale_range": [0.12, 0.12],
                "actuator_kp_scale_range": fixed_kp, "actuator_kd_scale_range": fixed_kd,
                "actuator_effort_scale_range": fixed_effort}
    if profile == "ood_actuator_shift":
        return {"foot_friction_ranges": [1.0, 1.0], "encoder_bias_range": [0.0, 0.0],
                "base_com_ranges": fixed_com, "body_mass_log_scale_range": fixed_mass,
                "actuator_kp_scale_range": [0.65, 0.65], "actuator_kd_scale_range": [0.75, 0.75],
                "actuator_effort_scale_range": [0.75, 0.75]}
    raise ValueError(f"Unknown collection profile: {profile}")

def sensor_profile_overrides(profile: str) -> dict:
    """Independent planner sensor OOD profiles; PPO observations remain clean."""
    if profile == "ood_sensor_noise":
        return {"planner_gyro_noise_std": 0.015,
                "planner_joint_position_noise_std": 0.003,
                "planner_joint_velocity_noise_std": 0.03}
    if profile == "ood_observation_delay":
        return {"planner_observation_delay_steps": 3}
    if profile == "ood_joint_position_dropout":
        return {"planner_dropout_modalities": ("joint_position",)}
    return {}


def terrain_profile_enabled(profile: str) -> bool:
    return profile == "ood_rough_terrain"


def push_profile_enabled(profile: str) -> bool:
    return profile == "ood_push_disturbance"


def command_schedule_factory(spec: dict, command_interval: int):
    """Build deterministic piecewise-constant body-frame twist commands."""
    rng = np.random.default_rng(int(spec["seed"]))
    count = int(spec["max_steps"]) // command_interval + 2
    commands = rng.uniform(TWIST_LOW, TWIST_HIGH, size=(count, 3))
    for index in range(len(commands)):
        if index % 5 == 0:
            commands[index] = 0.0
    commands = commands.astype(np.float32)
    def schedule(step: int) -> np.ndarray:
        return commands[min(step // command_interval, len(commands) - 1)].copy()
    return schedule

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--simulator-root", type=Path, default=Path.cwd())
    parser.add_argument("--task", default="Unitree-GO2-Flat")
    parser.add_argument("--profile", choices=[
        "nominal", "train_randomized", "ood_low_friction", "ood_com_shift",
        "ood_mass_scale", "ood_actuator_shift", "ood_sensor_noise",
        "ood_observation_delay", "ood_joint_position_dropout",
        "ood_rough_terrain", "ood_push_disturbance",
    ], default="train_randomized")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--command-interval", type=int, default=50)
    parser.add_argument("--checkpoint-sha256", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--camera-depth", action="store_true",
                        help="Capture 64x64 depth frames with asynchronous timestamps.")
    parser.add_argument("--camera-rgb", action="store_true",
                        help="Capture 64x64 RGB frames; can be combined with --camera-depth.")
    parser.add_argument("--camera-size", type=int, default=64,
                        help="Square camera resolution (default: 64).")
    parser.add_argument("--camera-interval", type=int, default=5,
                        help="Capture one camera frame every N control steps (default: 5).")
    parser.add_argument("--camera-fovy", type=float, default=80.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1 or args.command_interval < 1:
        parser.error("--episodes, --steps and --command-interval must be positive")
    if args.camera_size < 16 or args.camera_interval < 1:
        parser.error("--camera-size must be >=16 and --camera-interval must be >=1")
    if args.camera_fovy < 30 or args.camera_fovy > 120:
        parser.error("--camera-fovy must be between 30 and 120 degrees")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {checkpoint}")
    simulator_root = args.simulator_root.expanduser().resolve()
    overrides = profile_overrides(args.profile)
    specs = []
    for index in range(args.episodes):
        seed = args.seed + index
        episode_id = f"{args.profile}_{seed:010d}_{index:05d}"
        specs.append({"episode_id": episode_id, "seed": seed, "profile": args.profile, "max_steps": args.steps,
            "metadata": {"split_role": "ood" if args.profile.startswith("ood_") else "id",
                         "randomization_profile": args.profile, "domain_randomization_overrides": overrides,
                         "simulator_git_commit": PINNED_UNITREE_COMMIT, "controller_checkpoint": str(checkpoint),
                         "checkpoint_sha256": args.checkpoint_sha256, "task": args.task,
                         "command_interval": args.command_interval,
                         "camera": {"rgb": args.camera_rgb, "depth": args.camera_depth,
                                    "width": args.camera_size, "height": args.camera_size,
                                    "interval": args.camera_interval, "fovy": args.camera_fovy},
                         "sensor_corruption": sensor_profile_overrides(args.profile),
                         "rough_terrain": terrain_profile_enabled(args.profile),
                         "push_disturbance": push_profile_enabled(args.profile)}})
    def adapter_factory(spec):
        return PinnedGo2MjlabAdapter(checkpoint=checkpoint, seed=int(spec["seed"]), task=args.task,
            simulator_root=simulator_root, expected_simulator_commit=PINNED_UNITREE_COMMIT,
            expected_checkpoint_sha256=args.checkpoint_sha256,
            domain_randomization_overrides=overrides, device=args.device,
            camera_depth=args.camera_depth, camera_rgb=args.camera_rgb,
            camera_width=args.camera_size, camera_height=args.camera_size,
            camera_interval=args.camera_interval, camera_fovy=args.camera_fovy,
            **sensor_profile_overrides(args.profile),
            rough_terrain=terrain_profile_enabled(args.profile),
            push_disturbance=push_profile_enabled(args.profile))
    def schedule_factory(spec):
        return command_schedule_factory(spec, args.command_interval)
    result = collect_batch(adapter_factory, specs, args.output, schedule_factory,
        max_steps=args.steps, manifest_path=args.manifest, resume=not args.no_resume)
    result.update({"profile": args.profile, "episodes_requested": args.episodes, "steps_requested": args.steps,
        "simulator_git_commit_required": PINNED_UNITREE_COMMIT, "output": str(args.output),
        "camera": {"depth": args.camera_depth, "rgb": args.camera_rgb,
                   "size": args.camera_size, "interval": args.camera_interval,
                   "fovy_degrees": args.camera_fovy},
        "planner_sensor_corruption": sensor_profile_overrides(args.profile),
        "rough_terrain": terrain_profile_enabled(args.profile),
        "push_disturbance": push_profile_enabled(args.profile)})
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
