"""Record a checkpoint-backed Go2 rollout with observations and simulator state.

Run from the pinned unitree_rl_mjlab checkout root:
  python /path/to/go2-wm/scripts/phase1_rollout.py --checkpoint logs/model_10000.pt --out /kaggle/working/go2_phase1_artifacts/rollout --task Unitree-GO2-Flat --steps 500 --seed 123

The NPZ keeps the original observation/action/reward keys and adds explicit
simulator ground truth, contact data, command, and applied-control arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("phase1_rollout"))
    p.add_argument("--task", default="Unitree-GO2-Flat")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--domain-config", type=Path, default=None,
                    help="Optional JSON overrides for startup domain randomization.")
    p.add_argument(
        "--render",
        action="store_true",
        help="Save an RGB MP4 using mjlab's offscreen renderer.",
    )
    return p.parse_args()


def to_numpy_tree(tree):
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                out[f"{key}__{subkey}"] = subvalue.detach().cpu().numpy()
        else:
            out[str(key)] = value.detach().cpu().numpy()
    return out


def _array(value: Any) -> np.ndarray:
    """Convert Torch/Warp/NumPy values, including wrapped CUDA tensors, to CPU."""
    # Some mjlab/MuJoCo data accessors expose tensor-like wrappers rather than
    # objects that pass isinstance(value, torch.Tensor). Prefer the tensor
    # protocol before NumPy invokes __array__ on the CUDA-backed object.
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        try:
            return np.asarray(numpy_method()).copy()
        except Exception:
            pass
    return np.asarray(value).copy()


def _env0(value: Any) -> np.ndarray:
    """Return one vectorized environment's value as a NumPy copy."""
    arr = _array(value)
    if arr.ndim == 0 or arr.shape[0] < 1:
        raise ValueError(f"Expected a batched simulator value, got shape {arr.shape}")
    return arr[0].copy()


def _jsonable(value: Any) -> Any:
    """Convert config/runtime metadata to JSON-safe values without losing names."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__name__', repr(value))}"
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(item) for item in value]
    return repr(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _package_versions() -> dict[str, str | None]:
    packages = ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch", "numpy")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _ground_truth_snapshot(env, foot_site_ids: list[int]) -> dict[str, np.ndarray]:
    """Read raw state from the pinned mjlab EntityData and ContactSensor APIs."""
    robot = env.scene["robot"]
    data = robot.data
    contact = env.scene["feet_ground_contact"].data

    snapshot = {
        # EntityData documents both pose and velocity in world coordinates.
        "sim_time": _env0(env.sim.data.time),
        "base_pose_w": _env0(data.root_link_pose_w),
        "base_velocity_w": _env0(data.root_link_vel_w),
        # Raw simulator joint states, not noisy/relative policy inputs.
        "joint_pos": _env0(data.joint_pos),
        "joint_vel": _env0(data.joint_vel),
        "joint_acc": _env0(data.joint_acc),
        "joint_pos_target_entity_order": _env0(data.joint_pos_target),
        "joint_vel_target_entity_order": _env0(data.joint_vel_target),
        "joint_effort_target_entity_order": _env0(data.joint_effort_target),
        "foot_site_pose_w": _env0(data.site_pose_w[:, foot_site_ids]),
        "foot_site_velocity_w": _env0(data.site_vel_w[:, foot_site_ids]),
    }

    for field_name in (
        "found",
        "force",
        "current_air_time",
        "last_air_time",
        "current_contact_time",
        "last_contact_time",
    ):
        value = getattr(contact, field_name, None)
        if value is not None:
            snapshot[f"foot_{field_name}"] = _env0(value)

    # Keep MuJoCo actuator inputs in addition to joint position targets.
    ctrl_ids = robot.indexing.ctrl_ids
    if ctrl_ids is not None and len(ctrl_ids) > 0:
        snapshot["actuator_ctrl"] = _env0(robot.data.data.ctrl[:, ctrl_ids])

    return snapshot


def _domain_randomization_snapshot(robot) -> dict[str, np.ndarray]:
    """Capture realized startup randomization values where mjlab exposes them."""
    values: dict[str, np.ndarray] = {}
    for name, value in (
        ("encoder_bias", robot.data.encoder_bias),
        ("geom_friction", getattr(robot.data.model, "geom_friction", None)),
        ("body_ipos", getattr(robot.data.model, "body_ipos", None)),
    ):
        if value is not None:
            try:
                values[f"domain__{name}"] = _array(value)
            except Exception as exc:
                print(f"[WARN] Could not snapshot domain field {name}: {exc}")
    return values


def _event_metadata(env) -> dict[str, Any]:
    result = {}
    for name, cfg in env.cfg.events.items():
        result[name] = {
            "mode": _jsonable(getattr(cfg, "mode", None)),
            "function": _jsonable(getattr(cfg, "func", None)),
            "interval_range_s": _jsonable(getattr(cfg, "interval_range_s", None)),
            "params": _jsonable(getattr(cfg, "params", {})),
        }
    return result


def main():
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be a positive integer")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint.resolve()}")
    if (args.out / "go2_rollout.npz").exists() or (args.out / "rollout_manifest.json").exists():
        raise FileExistsError(
            f"Refusing to overwrite existing rollout artifacts in {args.out}. "
            "Choose a new output directory or explicitly archive the old run first."
        )

    upstream_root = Path.cwd()
    if not (upstream_root / "scripts" / "play.py").is_file():
        raise RuntimeError(
            "Run this command with cwd set to the unitree_rl_mjlab checkout root."
        )
    sys.path.insert(0, str(upstream_root))
    os.environ.setdefault("MUJOCO_GL", "egl")

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends
    from tensordict import TensorDict

    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

    configure_torch_backends()
    # Seed before ManagerBasedRlEnv construction: startup friction, encoder-bias,
    # and base-COM randomization are applied during environment initialization.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = load_env_cfg(args.task, play=True)
    domain_overrides = {}
    if args.domain_config is not None:
        domain_overrides = json.loads(args.domain_config.read_text())
        if "foot_friction_ranges" in domain_overrides:
            values = tuple(float(x) for x in domain_overrides["foot_friction_ranges"])
            if len(values) != 2 or values[0] <= 0 or values[1] < values[0]:
                raise ValueError("foot_friction_ranges must be positive [low, high].")
            env_cfg.events["foot_friction"].params["ranges"] = values
        if "encoder_bias_range" in domain_overrides:
            values = tuple(float(x) for x in domain_overrides["encoder_bias_range"])
            if len(values) != 2 or values[1] < values[0]:
                raise ValueError("encoder_bias_range must be [low, high].")
            env_cfg.events["encoder_bias"].params["bias_range"] = values
        if "base_com_ranges" in domain_overrides:
            values = {int(k): tuple(float(x) for x in v)
                      for k, v in domain_overrides["base_com_ranges"].items()}
            if set(values) - {0, 1, 2} or any(len(v) != 2 or v[1] < v[0] for v in values.values()):
                raise ValueError("base_com_ranges keys must be 0,1,2 and values [low, high].")
            env_cfg.events["base_com"].params["ranges"] = values
    env_cfg.scene.num_envs = 1
    env_cfg.auto_reset = False
    agent_cfg = load_rl_cfg(args.task)

    env = ManagerBasedRlEnv(
        cfg=env_cfg,
        device=device,
        render_mode="rgb_array" if args.render else None,
    )
    # RSL-RL's wrapper clips actions. We step the underlying environment directly
    # to retain separate terminated/truncated flags, so mirror its exact clipping.
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    initial_obs, _ = env.reset(seed=args.seed)
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    runner.load(
        str(args.checkpoint.resolve()),
        load_cfg={"actor": True},
        strict=True,
        map_location=device,
    )
    policy = runner.get_inference_policy(device=device)

    robot = env.scene["robot"]
    # mjlab entity indexing may expose site names with an entity prefix
    # (for example, "robot/FR") rather than the bare asset name ("FR").
    # Resolve by the final path component, while failing closed on ambiguity.
    foot_site_names = ["FR", "FL", "RR", "RL"]
    site_names = [site.name for site in robot.indexing.sites]
    site_ids_by_leaf: dict[str, list[int]] = {}
    for site_id, full_name in enumerate(site_names):
        leaf_name = full_name.rsplit("/", 1)[-1]
        site_ids_by_leaf.setdefault(leaf_name, []).append(site_id)

    missing_sites = [
        name for name in foot_site_names
        if name not in site_ids_by_leaf
    ]
    ambiguous_sites = {
        name: site_ids_by_leaf[name]
        for name in foot_site_names
        if len(site_ids_by_leaf.get(name, [])) > 1
    }
    if missing_sites or ambiguous_sites:
        env.close()
        raise RuntimeError(
            "Could not uniquely resolve required Go2 foot sites. "
            f"Missing: {missing_sites}; ambiguous: {ambiguous_sites}; "
            f"available sites: {site_names}"
        )
    foot_site_ids = [site_ids_by_leaf[name][0] for name in foot_site_names]
    resolved_foot_site_names = [site_names[index] for index in foot_site_ids]

    contact_sensor = env.scene["feet_ground_contact"]
    contact_names = list(contact_sensor.primary_names)
    if len(contact_names) != 4:
        env.close()
        raise RuntimeError(
            "Expected four Go2 foot contact sensors, got "
            f"{len(contact_names)}: {contact_names}"
        )

    action_term_names = list(env.action_manager.active_terms)
    if "joint_pos" not in action_term_names:
        env.close()
        raise RuntimeError(
            f"Expected 'joint_pos' action term; found {action_term_names}"
        )
    action_term = env.action_manager.get_term("joint_pos")
    action_target_joint_names = list(action_term.target_names)

    joint_names = [joint.name for joint in robot.indexing.joints]
    # Action config names may be unprefixed while Entity indexing uses
    # names such as "robot/FL_hip_joint". Resolve by leaf name but preserve
    # the action term's order exactly; fail closed on missing/ambiguous joints.
    joint_ids_by_leaf: dict[str, list[int]] = {}
    for joint_id, full_name in enumerate(joint_names):
        leaf_name = full_name.rsplit("/", 1)[-1]
        joint_ids_by_leaf.setdefault(leaf_name, []).append(joint_id)

    missing_action_joints = [
        name for name in action_target_joint_names
        if name.rsplit("/", 1)[-1] not in joint_ids_by_leaf
    ]
    ambiguous_action_joints = {
        name: joint_ids_by_leaf[name.rsplit("/", 1)[-1]]
        for name in action_target_joint_names
        if len(joint_ids_by_leaf.get(name.rsplit("/", 1)[-1], [])) > 1
    }
    if missing_action_joints or ambiguous_action_joints:
        env.close()
        raise RuntimeError(
            "Could not uniquely resolve action target joints. "
            f"Missing: {missing_action_joints}; ambiguous: {ambiguous_action_joints}; "
            f"entity joint order: {joint_names}"
        )
    action_joint_indices = [
        joint_ids_by_leaf[name.rsplit("/", 1)[-1]][0]
        for name in action_target_joint_names
    ]
    resolved_action_target_joint_names = [
        joint_names[index] for index in action_joint_indices
    ]

    actuator_names = (
        [actuator.name for actuator in robot.indexing.actuators]
        if robot.indexing.actuators is not None
        else []
    )

    obs_td = TensorDict(initial_obs, batch_size=[1])
    obs_rows: list[dict[str, np.ndarray]] = []
    next_obs_rows: list[dict[str, np.ndarray]] = []
    state_rows: list[dict[str, np.ndarray]] = []
    next_state_rows: list[dict[str, np.ndarray]] = []
    policy_actions: list[np.ndarray] = []
    environment_actions: list[np.ndarray] = []
    action_targets: list[np.ndarray] = []
    commands: list[np.ndarray] = []
    next_commands: list[np.ndarray] = []
    rewards: list[float] = []
    terminated_rows: list[bool] = []
    truncated_rows: list[bool] = []
    episode_ids: list[int] = []
    timesteps: list[int] = []
    frames = []

    domain_snapshot = _domain_randomization_snapshot(robot)
    reset_snapshot = {
        "reset__default_root_state": _env0(robot.data.default_root_state),
        "reset__default_joint_pos": _env0(robot.data.default_joint_pos),
        "reset__default_joint_vel": _env0(robot.data.default_joint_vel),
    }

    if args.render:
        try:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        except Exception as exc:
            print(f"[WARN] Initial offscreen render failed; continuing without video: {exc}")
            args.render = False

    try:
        for step in range(args.steps):
            current_obs = to_numpy_tree(obs_td)
            current_state = _ground_truth_snapshot(env, foot_site_ids)
            command = env.command_manager.get_command("twist")
            if command is None:
                raise RuntimeError("The Go2 task did not expose command term 'twist'.")
            command_row = _env0(command)

            with torch.inference_mode():
                policy_action = policy(obs_td)
                environment_action = policy_action
                if agent_cfg.clip_actions is not None:
                    clip = float(agent_cfg.clip_actions)
                    environment_action = torch.clamp(
                        policy_action, min=-clip, max=clip
                    )
            # Clone after leaving inference_mode so env.step receives an ordinary
            # mutable tensor rather than an inference tensor.
            environment_action = environment_action.clone()
            next_obs, reward, terminated, truncated, _extras = env.step(
                environment_action
            )

                next_td = TensorDict(next_obs, batch_size=[1])
                next_obs_np = to_numpy_tree(next_td)
                next_state = _ground_truth_snapshot(env, foot_site_ids)
                next_command = env.command_manager.get_command("twist")

                obs_rows.append(
                    {key: value[0].copy() for key, value in current_obs.items()}
                )
                next_obs_rows.append(
                    {key: value[0].copy() for key, value in next_obs_np.items()}
                )
                state_rows.append(current_state)
                next_state_rows.append(next_state)
                policy_actions.append(_env0(policy_action))
                environment_actions.append(_env0(environment_action))
                action_targets.append(
                    _env0(robot.data.joint_pos_target[:, action_joint_indices])
                )
                commands.append(command_row)
                next_commands.append(_env0(next_command))
                rewards.append(float(reward[0].detach().cpu()))
                term = bool(terminated[0].detach().cpu())
                trunc = bool(truncated[0].detach().cpu())
                terminated_rows.append(term)
                truncated_rows.append(trunc)
                episode_ids.append(0)
                timesteps.append(step)

                obs_td = next_td
                if args.render:
                    try:
                        frame = env.render()
                        if frame is not None:
                            frames.append(frame)
                    except Exception as exc:
                        print(f"[WARN] Offscreen rendering stopped: {exc}")
                        args.render = False
                if term or trunc:
                    print(
                        f"Episode ended at step {step + 1}: "
                        f"terminated={term}, truncated={trunc}"
                    )
                    break
    finally:
        env.close()

    if not state_rows:
        raise RuntimeError("No transitions were recorded.")

    args.out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        # Backward-compatible: actions remains the raw actor output.
        "actions": np.asarray(policy_actions, dtype=np.float32),
        "policy_action_raw": np.asarray(policy_actions, dtype=np.float32),
        "environment_action": np.asarray(environment_actions, dtype=np.float32),
        "applied_joint_pos_target": np.asarray(action_targets, dtype=np.float32),
        "command_twist": np.asarray(commands, dtype=np.float32),
        "next_command_twist": np.asarray(next_commands, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminated": np.asarray(terminated_rows, dtype=np.bool_),
        "truncated": np.asarray(truncated_rows, dtype=np.bool_),
        "episode_id": np.asarray(episode_ids, dtype=np.int32),
        "timestep": np.asarray(timesteps, dtype=np.int32),
    }

    group_names = sorted(obs_rows[0].keys())
    for group in group_names:
        payload[f"obs__{group}"] = np.stack([row[group] for row in obs_rows])
        payload[f"next_obs__{group}"] = np.stack(
            [row[group] for row in next_obs_rows]
        )

    state_fields = sorted(state_rows[0].keys())
    for field_name in state_fields:
        payload[f"ground_truth__{field_name}"] = np.stack(
            [row[field_name] for row in state_rows]
        )
        payload[f"next_ground_truth__{field_name}"] = np.stack(
            [row[field_name] for row in next_state_rows]
        )

    payload.update(domain_snapshot)
    payload.update(reset_snapshot)
    np.savez_compressed(args.out / "go2_rollout.npz", **payload)

    if frames:
        try:
            import imageio.v2 as imageio

            fps = max(
                1,
                round(1.0 / (env_cfg.sim.mujoco.timestep * env_cfg.decimation)),
            )
            imageio.mimsave(args.out / "go2_rollout.mp4", frames, fps=fps)
        except Exception as exc:
            print(f"[WARN] Could not encode MP4 ({exc}); numeric rollout was saved.")

    randomization_events = _event_metadata(env)
    manifest = {
        "task": args.task,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "seed": args.seed,
        "device": device,
        "simulator_git_commit": _git_commit(upstream_root),
        "package_versions": _package_versions(),
        "steps_recorded": len(policy_actions),
        "episode_count": 1,
        "episode_ids": [0],
        "action_shape": list(np.asarray(policy_actions).shape[1:]),
        "observation_groups": group_names,
        "joint_names_entity_order": joint_names,
        "action_target_joint_names": action_target_joint_names,
        "action_target_joint_names_resolved": resolved_action_target_joint_names,
        "actuator_names": actuator_names,
        "foot_site_names_order": foot_site_names,
        "foot_site_names_resolved": resolved_foot_site_names,
        "contact_sensor_primary_names_order": contact_names,
        "physics_dt_seconds": float(env_cfg.sim.mujoco.timestep),
        "control_dt_seconds": float(env_cfg.sim.mujoco.timestep * env_cfg.decimation),
        "control_frequency_hz": float(
            1.0 / (env_cfg.sim.mujoco.timestep * env_cfg.decimation)
        ),
        "decimation": int(env_cfg.decimation),
        "action_clip": _jsonable(agent_cfg.clip_actions),
        "action_term_config": _jsonable(env_cfg.actions["joint_pos"]),
        "action_semantics": {
            "policy_action_raw": "Actor output before RSL-RL wrapper clipping.",
            "environment_action": (
                "Action passed to env.step after matching RslRlVecEnvWrapper clipping."
            ),
            "applied_joint_pos_target": (
                "Post-scale, default-offset and encoder-bias-adjusted joint position "
                "targets, in action-target joint order, radians."
            ),
            "actuator_ctrl": (
                "MuJoCo actuator control inputs, stored in ground-truth snapshots "
                "where exposed by the simulator."
            ),
        },
        "ground_truth_frame_conventions": {
            "base_pose_w": "World-frame root-link position (m) and quaternion (w,x,y,z).",
            "base_velocity_w": (
                "World-frame root-link linear velocity (m/s) and angular velocity (rad/s)."
            ),
            "foot_site_pose_w": (
                "World-frame foot-site poses; site order is foot_site_names_order."
            ),
            "foot_site_velocity_w": "World-frame foot-site linear and angular velocities.",
            "joint_pos": "Raw absolute simulator joint positions (rad), entity joint order.",
            "joint_vel": "Raw simulator joint velocities (rad/s), entity joint order.",
            "foot_force": (
                "Raw ContactSensor force values. This task uses reduce='netforce', "
                "which exposes net force in the global frame; not the log-transformed "
                "critic observation."
            ),
        },
        "randomization_events": randomization_events,
        "domain_randomization_overrides": domain_overrides,
        "domain_randomization_arrays_saved": sorted(domain_snapshot.keys()),
        "ground_truth_fields": state_fields,
        "terminated": bool(terminated_rows[-1]),
        "truncated": bool(truncated_rows[-1]),
        "rendered_frames": len(frames),
        "notes": [
            "One rollout is one episode; episode_id is 0 throughout.",
            "Python/NumPy/PyTorch are seeded before environment construction for reproducible startup randomization.",
            "Raw simulator ground truth is stored separately from policy observations.",
            "The critic observation's foot_contact_forces term is transformed; "
            "ground_truth__foot_force contains raw contact-sensor values.",
            "A successful numeric rollout does not by itself establish physical Go2 validity.",
        ],
    }
    (args.out / "rollout_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"Saved: {(args.out / 'go2_rollout.npz').resolve()}")


if __name__ == "__main__":
    main()
