"""Pinned Unitree Mjlab adapter for Go2 high-level-command collection.

This module imports Mjlab lazily so schema/model utilities remain usable in CPU CI.
It intentionally supports the exact upstream checkout used by the verified Phase 1
and Phase 8 paths; it is not a generic wrapper for arbitrary mjlab versions.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import os
import random
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

PINNED_UNITREE_COMMIT = "9a8e1313c762e7f21ca9543950c8323a7d24e230"
GO2_FOOT_NAMES = ("FR", "FL", "RR", "RL")
MODEL_OBS_INDICES = (tuple(range(0, 6)), tuple(range(9, 47)))
TWIST_LOW = np.asarray([-0.5, -0.5, -0.5], dtype=np.float32)
TWIST_HIGH = np.asarray([1.0, 0.5, 0.5], dtype=np.float32)


def _to_numpy(value: Any) -> np.ndarray:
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
    array = _to_numpy(value)
    if array.ndim == 0 or array.shape[0] < 1:
        raise ValueError(f"Expected a batched value, got shape {array.shape}")
    return array[0].copy()


def model_observation(obs: dict[str, Any]) -> np.ndarray:
    """44-D planning state: actor obs with its embedded 3-D command removed."""
    actor = _to_numpy(obs["actor"])
    if actor.ndim != 2 or actor.shape[0] != 1 or actor.shape[1] != 47:
        raise ValueError(f"Expected one Go2 actor observation [1,47], got {actor.shape}")
    return np.concatenate((actor[0, :6], actor[0, 9:])).astype(np.float32, copy=True)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("mjlab", "mujoco", "mujoco-warp", "rsl-rl-lib", "torch", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_domain_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "foot_friction_ranges", "encoder_bias_range", "base_com_ranges",
        "body_mass_log_scale_range", "actuator_kp_scale_range",
        "actuator_kd_scale_range", "actuator_effort_scale_range",
    }
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unsupported domain-randomization fields: {sorted(unknown)}")
    result: dict[str, Any] = {}
    if "foot_friction_ranges" in overrides:
        values = tuple(float(x) for x in overrides["foot_friction_ranges"])
        if len(values) != 2 or values[0] <= 0 or values[1] < values[0]:
            raise ValueError("foot_friction_ranges must be positive [low, high]")
        result["foot_friction_ranges"] = values
    if "encoder_bias_range" in overrides:
        values = tuple(float(x) for x in overrides["encoder_bias_range"])
        if len(values) != 2 or values[1] < values[0]:
            raise ValueError("encoder_bias_range must be [low, high]")
        result["encoder_bias_range"] = values
    if "base_com_ranges" in overrides:
        values = {int(k): tuple(float(x) for x in v)
                  for k, v in overrides["base_com_ranges"].items()}
        if (not values or set(values) - {0, 1, 2}
                or any(len(v) != 2 or v[1] < v[0] for v in values.values())):
            raise ValueError("base_com_ranges must map axis 0,1,2 to [low, high]")
        result["base_com_ranges"] = values
    for key in (
        "body_mass_log_scale_range", "actuator_kp_scale_range",
        "actuator_kd_scale_range", "actuator_effort_scale_range",
    ):
        if key not in overrides:
            continue
        values = tuple(float(x) for x in overrides[key])
        if len(values) != 2 or not np.isfinite(values).all() or values[1] < values[0]:
            raise ValueError(f"{key} must be a finite [low, high] pair")
        if key != "body_mass_log_scale_range" and values[0] <= 0:
            raise ValueError(f"{key} must contain strictly positive scale factors")
        result[key] = values
    if "body_mass_log_scale_range" in result:
        low, high = result["body_mass_log_scale_range"]
        if low < -0.5 or high > 0.5:
            raise ValueError("body_mass_log_scale_range is restricted to [-0.5, 0.5]")
    return result


class PinnedGo2MjlabAdapter:
    """One Go2 environment, one fixed PPO controller, one 3-D twist command."""

    def __init__(
        self,
        checkpoint: str | Path,
        seed: int,
        task: str = "Unitree-GO2-Flat",
        simulator_root: str | Path | None = None,
        expected_simulator_commit: str = PINNED_UNITREE_COMMIT,
        expected_checkpoint_sha256: str | None = None,
        domain_randomization_overrides: dict[str, Any] | None = None,
        device: str | None = None,
        camera_depth: bool = False,
        camera_rgb: bool = False,
        camera_width: int = 64,
        camera_height: int = 64,
        camera_interval: int = 5,
        camera_fovy: float = 80.0,
        planner_gyro_noise_std: float = 0.0,
        planner_joint_position_noise_std: float = 0.0,
        planner_joint_velocity_noise_std: float = 0.0,
        planner_observation_delay_steps: int = 0,
        planner_dropout_modalities: tuple[str, ...] | list[str] = (),
        rough_terrain: bool = False,
        push_disturbance: bool = False,
    ) -> None:
        import torch

        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Go2 PPO checkpoint not found: {self.checkpoint}")
        self.simulator_root = Path(simulator_root or Path.cwd()).expanduser().resolve()
        if not (self.simulator_root / "scripts" / "play.py").is_file():
            raise RuntimeError(
                "Run from the pinned unitree_rl_mjlab checkout or pass --simulator-root."
            )
        actual_commit = subprocess.check_output(
            ["git", "-C", str(self.simulator_root), "rev-parse", "HEAD"], text=True
        ).strip()
        if expected_simulator_commit and actual_commit != expected_simulator_commit:
            raise RuntimeError(
                f"Unitree checkout mismatch: {actual_commit} != {expected_simulator_commit}"
            )
        self.simulator_git_commit = actual_commit
        self.checkpoint_sha256 = _sha256(self.checkpoint)
        if (expected_checkpoint_sha256
                and self.checkpoint_sha256.lower() != expected_checkpoint_sha256.lower()):
            raise RuntimeError(
                "PPO checkpoint SHA-256 mismatch: "
                f"{self.checkpoint_sha256} != {expected_checkpoint_sha256}"
            )
        self.seed = int(seed)
        self.task = str(task)
        self.domain_overrides = _validate_domain_overrides(
            dict(domain_randomization_overrides or {})
        )
        self.rough_terrain = bool(rough_terrain)
        self.push_disturbance = bool(push_disturbance)
        if camera_width < 16 or camera_height < 16 or camera_interval < 1:
            raise ValueError("Camera width/height must be >=16 and camera_interval >=1")
        if not 30.0 <= float(camera_fovy) <= 120.0:
            raise ValueError("camera_fovy must be between 30 and 120 degrees")
        self.camera_depth = bool(camera_depth)
        self.camera_rgb = bool(camera_rgb)
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.camera_interval = int(camera_interval)
        self.camera_fovy = float(camera_fovy)
        self.camera_enabled = self.camera_depth or self.camera_rgb
        self._closed = False
        self._steps = 0
        self.camera_sensor = None
        self.imu_sensors = {}
        from .sensor_stream import PlannerObservationStream
        self.planner_observation_stream = PlannerObservationStream(
            gyro_noise_std=planner_gyro_noise_std,
            joint_position_noise_std=planner_joint_position_noise_std,
            joint_velocity_noise_std=planner_joint_velocity_noise_std,
            delay_steps=planner_observation_delay_steps,
            dropout_modalities=planner_dropout_modalities,
        )
        self._planner_observation_timestamp = 0.0

        # Startup randomization is sampled during environment construction.
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        root_string = str(self.simulator_root)
        if root_string not in sys.path:
            sys.path.insert(0, root_string)
        os.environ.setdefault("MUJOCO_GL", "egl")

        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from tensordict import TensorDict
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
        from mjlab.utils.torch import configure_torch_backends

        configure_torch_backends()
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._TensorDict = TensorDict
        cfg = load_env_cfg(self.task, play=True)
        if self.rough_terrain:
            # Keep the flat task's 47-D actor observation and PPO checkpoint,
            # but replace the plane with the pinned Go2 rough-terrain generator.
            import copy
            from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_rough_env_cfg

            rough_cfg = unitree_go2_rough_env_cfg(play=True)
            if rough_cfg.scene.terrain is None or rough_cfg.scene.terrain.terrain_generator is None:
                raise RuntimeError("Pinned Go2 rough-terrain config has no terrain generator")
            cfg.scene.terrain = copy.deepcopy(rough_cfg.scene.terrain)
            cfg.events["randomize_terrain"] = copy.deepcopy(rough_cfg.events["randomize_terrain"])
        if self.push_disturbance:
            from mjlab.managers.event_manager import EventTermCfg
            from src.tasks.velocity import mdp as velocity_mdp

            cfg.events["project_push_robot"] = EventTermCfg(
                func=velocity_mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(5.0, 6.0),
                params={
                    "velocity_range": {
                        "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.3, 0.3),
                        "roll": (-0.35, 0.35), "pitch": (-0.35, 0.35), "yaw": (-0.5, 0.5),
                    }
                },
            )
        if self.camera_enabled:
            from mjlab.sensor import CameraSensorCfg

            data_types = tuple(
                name for name, enabled in (("depth", self.camera_depth), ("rgb", self.camera_rgb))
                if enabled
            )
            camera_cfg = CameraSensorCfg(
                name="go2_front_camera",
                parent_body="robot/base_link",
                pos=(0.18, 0.0, 0.08),
                # MuJoCo camera local -Z points forward along Go2 body +X;
                # local +Y is world-up.
                quat=(0.5, 0.5, -0.5, -0.5),
                fovy=self.camera_fovy,
                width=self.camera_width,
                height=self.camera_height,
                data_types=data_types,
            )
            cfg.scene.sensors = (cfg.scene.sensors or ()) + (camera_cfg,)
        if "foot_friction_ranges" in self.domain_overrides:
            cfg.events["foot_friction"].params["ranges"] = self.domain_overrides["foot_friction_ranges"]
        if "encoder_bias_range" in self.domain_overrides:
            cfg.events["encoder_bias"].params["bias_range"] = self.domain_overrides["encoder_bias_range"]
        if "base_com_ranges" in self.domain_overrides:
            cfg.events["base_com"].params["ranges"] = self.domain_overrides["base_com_ranges"]
        if any(key in self.domain_overrides for key in (
            "body_mass_log_scale_range", "actuator_kp_scale_range",
            "actuator_kd_scale_range", "actuator_effort_scale_range",
        )):
            from mjlab.envs.mdp import dr
            from mjlab.managers.event_manager import EventTermCfg
            from mjlab.managers.scene_entity_config import SceneEntityCfg

            if "body_mass_log_scale_range" in self.domain_overrides:
                cfg.events["project_body_inertia_randomization"] = EventTermCfg(
                    mode="startup",
                    func=dr.pseudo_inertia,
                    params={
                        "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
                        "alpha_range": self.domain_overrides["body_mass_log_scale_range"],
                    },
                )
            actuator_cfg = SceneEntityCfg("robot", actuator_names=(".*",))
            if "actuator_kp_scale_range" in self.domain_overrides or "actuator_kd_scale_range" in self.domain_overrides:
                cfg.events["project_actuator_gain_randomization"] = EventTermCfg(
                    mode="startup",
                    func=dr.pd_gains,
                    params={
                        "asset_cfg": actuator_cfg,
                        "kp_range": self.domain_overrides.get("actuator_kp_scale_range", (1.0, 1.0)),
                        "kd_range": self.domain_overrides.get("actuator_kd_scale_range", (1.0, 1.0)),
                        "operation": "scale",
                    },
                )
            if "actuator_effort_scale_range" in self.domain_overrides:
                cfg.events["project_actuator_effort_randomization"] = EventTermCfg(
                    mode="startup",
                    func=dr.effort_limits,
                    params={
                        "asset_cfg": actuator_cfg,
                        "effort_limit_range": self.domain_overrides["actuator_effort_scale_range"],
                        "operation": "scale",
                    },
                )
        cfg.scene.num_envs = 1
        cfg.auto_reset = False
        self.cfg = cfg
        self.rl_cfg = load_rl_cfg(self.task)
        self.env = ManagerBasedRlEnv(cfg=cfg, device=self.device)
        try:
            self.wrapped = RslRlVecEnvWrapper(self.env, clip_actions=self.rl_cfg.clip_actions)
            self.obs, _ = self.env.reset(seed=self.seed)
            runner_cls = load_runner_cls(self.task) or MjlabOnPolicyRunner
            runner_cfg = (
                asdict(self.rl_cfg) if is_dataclass(self.rl_cfg)
                else vars(self.rl_cfg) if hasattr(self.rl_cfg, "__dict__")
                else self.rl_cfg
            )
            self.runner = runner_cls(self.wrapped, runner_cfg, device=self.device)
            self.runner.load(
                str(self.checkpoint), load_cfg={"actor": True},
                strict=True, map_location=self.device,
            )
            self.policy = self.runner.get_inference_policy(device=self.device)
            self.command_term = self.env.command_manager.get_term("twist")
            self.robot = self.env.scene["robot"]
            self.contact_sensor = self.env.scene["feet_ground_contact"]
            if self.camera_enabled:
                self.camera_sensor = self.env.scene["go2_front_camera"]
            for sensor_name, field_name in (
                ("robot/imu_lin_acc", "imu_accel"),
                ("robot/imu_ang_vel", "imu_gyro"),
            ):
                try:
                    self.imu_sensors[field_name] = self.env.scene[sensor_name]
                except (KeyError, AttributeError):
                    self.imu_sensors[field_name] = None
            self.foot_site_ids = self._resolve_foot_sites()
            names = list(self.contact_sensor.primary_names)
            if len(names) != 4:
                raise RuntimeError(f"Expected four Go2 foot contacts, got {names}")
            self.contact_names = names
            self.obs = self._as_tensor_dict(self.obs)
            state = model_observation(self.obs)
            if state.shape != (44,):
                raise RuntimeError(f"Expected 44-D planning state, got {state.shape}")
        except Exception:
            self.env.close()
            self._closed = True
            raise

    def _as_tensor_dict(self, obs):
        return self._TensorDict(obs, batch_size=[1])

    def _resolve_foot_sites(self) -> list[int]:
        site_names = [site.name for site in self.robot.indexing.sites]
        by_leaf: dict[str, list[int]] = {}
        for index, full_name in enumerate(site_names):
            by_leaf.setdefault(full_name.rsplit("/", 1)[-1], []).append(index)
        missing = [name for name in GO2_FOOT_NAMES if name not in by_leaf]
        ambiguous = {name: by_leaf[name] for name in GO2_FOOT_NAMES
                     if len(by_leaf.get(name, [])) > 1}
        if missing or ambiguous:
            raise RuntimeError(
                f"Could not uniquely resolve Go2 foot sites. missing={missing}, "
                f"ambiguous={ambiguous}, available={site_names}"
            )
        return [by_leaf[name][0] for name in GO2_FOOT_NAMES]

    def _set_command(self, command: np.ndarray) -> None:
        import torch

        command_tensor = torch.as_tensor(
            command, dtype=self.command_term.vel_command_b.dtype,
            device=self.command_term.vel_command_b.device,
        )
        self.command_term.vel_command_b[0] = command_tensor
        self.command_term.is_heading_env[0] = False
        self.command_term.is_world_env[0] = False
        self.command_term.is_standing_env[0] = False
        self.command_term.vel_command_w[0] = command_tensor
        self.command_term.time_left[0] = 1.0e9
        self.command_term.is_forward_env[0] = False
        actor = self.obs["actor"]
        actor[0, 6:9] = command_tensor
        total_command = torch.linalg.vector_norm(command_tensor[:2]) + torch.abs(command_tensor[2])
        if bool((total_command <= 0.1).item()):
            actor[0, 9:11] = 0.0
        else:
            phase = (self.env.episode_length_buf[0].float() * self.env.step_dt) % 0.6 / 0.6
            actor[0, 9] = torch.sin(2 * torch.pi * phase)
            actor[0, 10] = torch.cos(2 * torch.pi * phase)

    def _snapshot(self) -> dict[str, np.ndarray]:
        data = self.robot.data
        sensor = self.contact_sensor.data
        result = {
            "sim_timestamp": _env0(self.env.sim.data.time),
            "ground_truth_joint_pos": _env0(data.joint_pos),
            "ground_truth_joint_vel": _env0(data.joint_vel),
            "ground_truth_joint_acc": _env0(data.joint_acc),
            "ground_truth_joint_pos_target": _env0(data.joint_pos_target),
            "ground_truth_joint_vel_target": _env0(data.joint_vel_target),
            "ground_truth_joint_effort_target": _env0(data.joint_effort_target),
            "ground_truth_base_pose_w": _env0(data.root_link_pose_w),
            "ground_truth_base_velocity_w": _env0(data.root_link_vel_w),
            "foot_site_pose_w": _env0(data.site_pose_w[:, self.foot_site_ids]),
            "foot_site_velocity_w": _env0(data.site_vel_w[:, self.foot_site_ids]),
        }
        for name, attr in (
            ("foot_found", "found"), ("foot_force", "force"),
            ("foot_current_air_time", "current_air_time"),
            ("foot_last_air_time", "last_air_time"),
            ("foot_current_contact_time", "current_contact_time"),
            ("foot_last_contact_time", "last_contact_time"),
        ):
            value = getattr(sensor, attr, None)
            if value is not None:
                result[name] = _env0(value)
        ctrl_ids = self.robot.indexing.ctrl_ids
        if ctrl_ids is not None and len(ctrl_ids) > 0:
            result["actuator_ctrl"] = _env0(data.data.ctrl[:, ctrl_ids])
        for field_name, sensor in self.imu_sensors.items():
            if sensor is not None:
                result[field_name] = _env0(sensor.data)
        return result

    def _capture_camera(self) -> dict[str, np.ndarray | float]:
        """Copy an asynchronous camera sample from the configured Mjlab sensor."""
        if self.camera_sensor is None:
            return {}
        camera_data = self.camera_sensor.data
        timestamp = float(_env0(self.env.sim.data.time))
        sample: dict[str, np.ndarray | float] = {"camera_timestamp": timestamp}
        if self.camera_depth:
            depth = np.asarray(_env0(camera_data.depth), dtype=np.float32)
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if depth.shape != (self.camera_height, self.camera_width):
                raise RuntimeError(f"Unexpected depth frame shape: {depth.shape}")
            valid = np.isfinite(depth) & (depth > 0.0)
            sample["depth_frame"] = np.where(valid, depth, 0.0).astype(np.float32)
            sample["depth_valid_frame"] = valid.astype(np.uint8)
        if self.camera_rgb:
            rgb = np.asarray(_env0(camera_data.rgb), dtype=np.uint8)
            if rgb.shape != (self.camera_height, self.camera_width, 3):
                raise RuntimeError(f"Unexpected RGB frame shape: {rgb.shape}")
            sample["rgb_frame"] = rgb.copy()
        return sample

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        if self._closed:
            raise RuntimeError("Adapter is closed")
        use_seed = self.seed if seed is None else int(seed)
        self.obs, _ = self.env.reset(seed=use_seed)
        self.obs = self._as_tensor_dict(self.obs)
        self._steps = 0
        # Start with a neutral command so the initial gait-phase observation
        # cannot inherit a randomly sampled task command from reset.
        self._set_command(np.zeros(3, dtype=np.float32))
        # Camera frames are captured after control updates, once the renderer has
        # produced a fresh SensorContext for this episode.
        sim_timestamp = float(_env0(self.env.sim.data.time))
        planner_obs, planner_timestamp = self.planner_observation_stream.reset(
            model_observation(self.obs), sim_timestamp, use_seed
        )
        self._planner_observation_timestamp = planner_timestamp
        result = {"obs": planner_obs, "planner_observation_timestamp": planner_timestamp}
        # ManagerBasedRlEnv.reset() calls sim.sense() before returning, so the
        # CameraSensor context contains the reset-state frame at this timestamp.
        if self.camera_enabled:
            result.update(self._capture_camera())
        return result

    def step(self, command: np.ndarray) -> dict[str, Any]:
        import torch

        if self._closed:
            raise RuntimeError("Adapter is closed")
        command = np.asarray(command, dtype=np.float32).reshape(-1)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Go2 twist command must be a finite [vx, vy, yaw_rate] vector")
        if np.any(command < TWIST_LOW) or np.any(command > TWIST_HIGH):
            raise ValueError(
                f"Command {command.tolist()} is outside Go2 play bounds "
                f"{TWIST_LOW.tolist()}..{TWIST_HIGH.tolist()}"
            )
        current_snapshot = self._snapshot()
        self._set_command(command)
        with torch.inference_mode():
            raw_policy_action = self.policy(self.obs)
            environment_action = raw_policy_action
            if self.rl_cfg.clip_actions is not None:
                clip = float(self.rl_cfg.clip_actions)
                environment_action = torch.clamp(raw_policy_action, min=-clip, max=clip)
        # Mjlab stepping must receive an ordinary mutable tensor.
        environment_action = environment_action.clone()
        next_obs, reward, terminated, truncated, _extras = self.env.step(environment_action)
        next_obs = self._as_tensor_dict(next_obs)
        next_snapshot = self._snapshot()
        next_sim_timestamp = float(_env0(self.env.sim.data.time))
        planner_next_obs, planner_next_timestamp = self.planner_observation_stream.push(
            model_observation(next_obs), next_sim_timestamp
        )
        transition = {
            "next_obs": planner_next_obs,
            "planner_observation_timestamp": float(self._planner_observation_timestamp),
            "next_planner_observation_timestamp": float(planner_next_timestamp),
            # The model action is the planner command, not the PPO motor action.
            "action": command.copy(),
            "high_level_command": command.copy(),
            "low_level_action": _env0(environment_action),
            "policy_action_raw": _env0(raw_policy_action),
            "reward": float(reward[0].detach().cpu()),
            "terminated": bool(terminated[0].detach().cpu()),
            "truncated": bool(truncated[0].detach().cpu()),
            "next_sim_timestamp": np.asarray(next_sim_timestamp, dtype=np.float64),
        }
        transition.update(current_snapshot)
        if "sim_timestamp" in current_snapshot:
            transition["imu_timestamp"] = float(current_snapshot["sim_timestamp"])
        if self.camera_enabled and ((self._steps + 1) % self.camera_interval == 0):
            transition.update(self._capture_camera())
        for key, value in next_snapshot.items():
            if key != "sim_timestamp":
                transition[f"next_{key}"] = value
        self.obs = next_obs
        self._planner_observation_timestamp = planner_next_timestamp
        self._steps += 1
        return transition

    def _domain_randomization_snapshot(self) -> dict[str, Any]:
        values = {}
        for name, value in (
            ("encoder_bias", getattr(self.robot.data, "encoder_bias", None)),
            ("geom_friction", getattr(self.robot.data.model, "geom_friction", None)),
            ("body_ipos", getattr(self.robot.data.model, "body_ipos", None)),
            ("body_mass", getattr(self.robot.data.model, "body_mass", None)),
            ("body_inertia", getattr(self.robot.data.model, "body_inertia", None)),
            ("actuator_gainprm", getattr(self.robot.data.model, "actuator_gainprm", None)),
            ("actuator_biasprm", getattr(self.robot.data.model, "actuator_biasprm", None)),
            ("actuator_forcerange", getattr(self.robot.data.model, "actuator_forcerange", None)),
        ):
            if value is None:
                continue
            try:
                array = _to_numpy(value)
                if np.issubdtype(array.dtype, np.number) and np.isfinite(array).all():
                    values[name] = array.tolist()
            except Exception as exc:
                values[name] = {"capture_error": str(exc)}
        return values

    def metadata(self) -> dict[str, Any]:
        physics_dt = float(self.cfg.sim.mujoco.timestep)
        control_dt = physics_dt * int(self.cfg.decimation)
        return {
            "adapter": "PinnedGo2MjlabAdapter",
            "task": self.task,
            "seed": self.seed,
            "simulator_git_commit": self.simulator_git_commit,
            "controller_checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha256,
            "package_versions": _package_versions(),
            "device": self.device,
            "physics_dt_seconds": physics_dt,
            "control_dt_seconds": control_dt,
            "control_frequency_hz": 1.0 / control_dt,
            "decimation": int(self.cfg.decimation),
            "observation_schema": "go2_actor_47d_without_embedded_twist_44d",
            "observation_semantics": (
                "Actor observation indices [0:6] + [9:47]; excludes [6:9] command."
            ),
            "action_semantics": {
                "actions": "High-level body-frame twist [vx, vy, yaw_rate], 3-D.",
                "low_level_actions": "Clipped 12-D PPO joint-position policy action.",
                "policy_actions_raw": "Unclipped 12-D PPO actor output.",
            },
            "foot_names_order": list(GO2_FOOT_NAMES),
            "contact_sensor_primary_names": self.contact_names,
            "domain_randomization_overrides": self.domain_overrides,
            "domain_randomization_realized": self._domain_randomization_snapshot(),
            "camera_capture": self.camera_enabled,
            "camera": {
                "enabled": self.camera_enabled,
                "depth": self.camera_depth,
                "rgb": self.camera_rgb,
                "width": self.camera_width if self.camera_enabled else None,
                "height": self.camera_height if self.camera_enabled else None,
                "fovy_degrees": self.camera_fovy if self.camera_enabled else None,
                "sample_every_control_steps": self.camera_interval if self.camera_enabled else None,
                "parent_body": "robot/base_link" if self.camera_enabled else None,
                "invalid_depth_encoding": "depth=0 and depth_valid=0",
            },
            "imu_streams": sorted(self.imu_sensors),
            "rough_terrain": self.rough_terrain,
            "push_disturbance": self.push_disturbance,
            "planner_sensor_corruption": {
                "planner_gyro_noise_std": self.planner_observation_stream.settings["gyro_noise_std"],
                "planner_joint_position_noise_std": self.planner_observation_stream.settings["joint_position_noise_std"],
                "planner_joint_velocity_noise_std": self.planner_observation_stream.settings["joint_velocity_noise_std"],
                "planner_observation_delay_steps": self.planner_observation_stream.settings["delay_steps"],
                "planner_dropout_modalities": self.planner_observation_stream.settings["dropout_modalities"],
            },
            "planner_observation_policy": (
                "Corruption affects only the 44-D planner observation; the low-level PPO "
                "controller continues to receive clean Mjlab observations."
            ),
            "notes": [
                "The default Unitree Go2 flat task has no configured RGB/depth camera; optional project camera is added to the scene.",
                "Depth/RGB frames are sampled asynchronously and retain simulation timestamps.",
                "Invalid depth pixels are encoded as zero with a separate validity mask.",
                "Startup randomization is sampled when each episode adapter is constructed.",
                "Simulator ground truth is stored separately from the 44-D planner observation.",
            ],
        }

    def close(self) -> None:
        if not self._closed:
            self.env.close()
            self._closed = True
