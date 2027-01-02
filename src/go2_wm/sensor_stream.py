"""Deterministic high-level planner observation corruption for sensor OOD studies."""
from __future__ import annotations
from collections import deque
import numpy as np


class PlannerObservationStream:
    """Apply reproducible noise, delay and dropout to the 44-D planner observation.

    The low-level PPO policy remains connected to the clean Mjlab observation.
    Layout: angular velocity [0:3], projected gravity [3:6], gait phase [6:8],
    joint position [8:20], joint velocity [20:32], previous motor action [32:44].
    """
    GROUPS = {
        "base_angular_velocity": slice(0, 3),
        "joint_position": slice(8, 20),
        "joint_velocity": slice(20, 32),
    }

    def __init__(self, gyro_noise_std=0.0, joint_position_noise_std=0.0,
                 joint_velocity_noise_std=0.0, delay_steps=0, dropout_modalities=()):
        values = {
            "gyro_noise_std": float(gyro_noise_std),
            "joint_position_noise_std": float(joint_position_noise_std),
            "joint_velocity_noise_std": float(joint_velocity_noise_std),
        }
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Noise standard deviations must be finite and non-negative")
        if int(delay_steps) != delay_steps or delay_steps < 0 or delay_steps > 100:
            raise ValueError("delay_steps must be an integer in [0, 100]")
        dropout = tuple(sorted(set(dropout_modalities)))
        allowed = {"base_angular_velocity", "joint_position", "joint_velocity"}
        if set(dropout) - allowed:
            raise ValueError("Unsupported dropout modality")
        self.settings = {**values, "delay_steps": int(delay_steps),
                         "dropout_modalities": list(dropout)}
        self._rng = np.random.default_rng(0)
        self._history = deque(maxlen=int(delay_steps) + 1)

    def _corrupt(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (44,) or not np.isfinite(obs).all():
            raise ValueError("Expected a finite 44-D planner observation")
        result = obs.copy()
        for group, key in (
            ("base_angular_velocity", "gyro_noise_std"),
            ("joint_position", "joint_position_noise_std"),
            ("joint_velocity", "joint_velocity_noise_std"),
        ):
            section = self.GROUPS[group]
            if self.settings[key]:
                result[section] += self._rng.normal(
                    0.0, self.settings[key], size=result[section].shape
                ).astype(np.float32)
        for group in self.settings["dropout_modalities"]:
            result[self.GROUPS[group]] = 0.0
        return result

    def reset(self, observation, timestamp, seed):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        self._rng = np.random.default_rng(int(seed))
        self._history.clear()
        sample = self._corrupt(observation)
        for _ in range(self.settings["delay_steps"] + 1):
            self._history.append((sample.copy(), timestamp))
        value, source_time = self._history[0]
        return value.copy(), float(source_time)

    def push(self, observation, timestamp):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        if self._history and timestamp < self._history[-1][1]:
            raise ValueError("Input timestamps must be non-decreasing")
        self._history.append((self._corrupt(observation), timestamp))
        value, source_time = self._history[0]
        return value.copy(), float(source_time)
