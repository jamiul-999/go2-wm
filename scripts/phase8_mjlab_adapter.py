#!/usr/bin/env python3
"""Fail-closed simulator oracle using the same pinned adapter as data collection."""
from __future__ import annotations

from pathlib import Path
import os
import numpy as np

from go2_wm.mjlab_adapter import PINNED_UNITREE_COMMIT, PinnedGo2MjlabAdapter


def _replay_prefix(adapter, seed: int, prefix: np.ndarray):
    """Reset to the same episode seed and replay the recorded high-level commands."""
    reset = adapter.reset(seed=seed)
    obs = np.asarray(reset["obs"], dtype=np.float32)
    for index, command in enumerate(np.asarray(prefix, dtype=np.float32).reshape(-1, 3)):
        transition = adapter.step(command)
        obs = np.asarray(transition["next_obs"], dtype=np.float32)
        if transition["terminated"] or transition["truncated"]:
            raise RuntimeError(f"Source replay terminated at prefix step {index}")
    return obs


def _one_replay(context, prefix, target, scale, candidates):
    seed = int(context["seed"])
    checkpoint = Path(
        os.environ.get("GO2_POLICY_CHECKPOINT", context["controller_checkpoint"])
    ).expanduser().resolve()
    simulator_root = Path.cwd().resolve()
    if not (simulator_root / "scripts" / "play.py").is_file():
        raise RuntimeError("Run the simulator oracle from the pinned unitree_rl_mjlab checkout")
    expected_commit = context.get("simulator_git_commit") or PINNED_UNITREE_COMMIT
    if expected_commit != PINNED_UNITREE_COMMIT:
        raise RuntimeError(
            f"Oracle requires pinned simulator {PINNED_UNITREE_COMMIT}, got {expected_commit}"
        )

    adapter = PinnedGo2MjlabAdapter(
        checkpoint=checkpoint,
        seed=seed,
        task=context.get("task") or "Unitree-GO2-Flat",
        simulator_root=simulator_root,
        expected_simulator_commit=expected_commit,
        expected_checkpoint_sha256=context.get("checkpoint_sha256"),
        domain_randomization_overrides=context.get("domain_randomization_overrides") or {},
        **(context.get("planner_sensor_corruption") or {}),
        rough_terrain=bool(context.get("rough_terrain", False)),
        push_disturbance=bool(context.get("push_disturbance", False)),
    )
    try:
        prefix = np.asarray(prefix, dtype=np.float32).reshape(-1, 3)
        target_arr = np.asarray(target, dtype=np.float32).reshape(-1)
        denom = np.maximum(np.asarray(scale, dtype=np.float32).reshape(-1), 1e-6)
        if target_arr.shape != (44,) or denom.shape != (44,):
            raise ValueError("Oracle target observation and scale must both be 44-D")
        current = _replay_prefix(adapter, seed, prefix)
        source_error = float(np.sqrt(np.mean(((current - target_arr) / denom) ** 2)))

        replay_errors = []
        costs = []
        for candidate_index, sequence in enumerate(np.asarray(candidates, dtype=np.float32)):
            obs = _replay_prefix(adapter, seed, prefix)
            replay_error = float(np.sqrt(np.mean(((obs - target_arr) / denom) ** 2)))
            replay_errors.append(replay_error)
            total_cost = 0.0
            for command in sequence:
                transition = adapter.step(command)
                total_cost -= float(transition["reward"])
                if transition["terminated"] or transition["truncated"]:
                    break
            costs.append(total_cost)

        all_errors = [source_error, *replay_errors]
        return {
            "simulator_costs": costs,
            "initial_state_error": float(max(all_errors)),
            "source_replay_state_error": source_error,
            "candidate_replay_state_errors": replay_errors,
            "cost_definition": (
                "negative cumulative simulator reward over the fixed candidate horizon; "
                "includes terminal reward"
            ),
        }
    finally:
        adapter.close()


def evaluate_decision(context, candidate_action_sequences):
    required = (
        "seed", "task", "simulator_git_commit", "controller_checkpoint",
        "replay_prefix_commands", "initial_model_observation", "initial_obs_scale",
    )
    missing = [key for key in required if key not in context or context[key] is None]
    if missing:
        raise ValueError(f"Missing replay context: {missing}")
    return _one_replay(
        context,
        context["replay_prefix_commands"],
        context["initial_model_observation"],
        context["initial_obs_scale"],
        candidate_action_sequences,
    )
