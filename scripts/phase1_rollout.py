"""Run a short, checkpoint-backed Go2 rollout against the pinned unitree_rl_mjlab checkout.

Run from the unitree_rl_mjlab repository root:
  python /path/to/go2-wm/scripts/phase1_rollout.py --checkpoint logs/.../model_*.pt --out /kaggle/working/go2_phase1 --steps 500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("phase1_rollout"))
    p.add_argument("--task", default="Unitree-GO2-Flat")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--render", action="store_true", help="Save an RGB MP4 using mjlab's offscreen renderer.")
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


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint.resolve()}")

    # This script is invoked from the upstream checkout root.
    upstream_root = Path.cwd()
    if not (upstream_root / "scripts" / "play.py").is_file():
        raise RuntimeError("Run this command with cwd set to the unitree_rl_mjlab checkout root.")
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
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = load_env_cfg(args.task, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.auto_reset = False  # preserve terminal observation; caller controls reset
    agent_cfg = load_rl_cfg(args.task)

    env = ManagerBasedRlEnv(
        cfg=env_cfg,
        device=device,
        render_mode="rgb_array" if args.render else None,
    )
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

    obs_td = TensorDict(initial_obs, batch_size=[1])
    obs_rows = []
    next_obs_rows = []
    actions = []
    rewards = []
    terminated_rows = []
    truncated_rows = []
    frames = []

    if args.render:
        frame = env.render()
        if frame is not None:
            frames.append(frame)

    try:
        with torch.inference_mode():
            for step in range(args.steps):
                current = to_numpy_tree(obs_td)
                action = policy(obs_td)
                next_obs, reward, terminated, truncated, extras = env.step(action)

                obs_rows.append({k: v[0].copy() for k, v in current.items()})
                next_td = TensorDict(next_obs, batch_size=[1])
                next_rows = to_numpy_tree(next_td)
                next_obs_rows.append({k: v[0].copy() for k, v in next_rows.items()})
                actions.append(action[0].detach().cpu().numpy().copy())
                rewards.append(float(reward[0].detach().cpu()))
                term = bool(terminated[0].detach().cpu())
                trunc = bool(truncated[0].detach().cpu())
                terminated_rows.append(term)
                truncated_rows.append(trunc)

                obs_td = next_td
                if args.render:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                if term or trunc:
                    print(f"Episode ended at step {step + 1}: terminated={term}, truncated={trunc}")
                    break
    finally:
        env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    # All observation groups are stored separately by group name.
    group_names = sorted(obs_rows[0].keys()) if obs_rows else []
    payload = {
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminated": np.asarray(terminated_rows, dtype=np.bool_),
        "truncated": np.asarray(truncated_rows, dtype=np.bool_),
    }
    for group in group_names:
        payload[f"obs__{group}"] = np.stack([row[group] for row in obs_rows])
        payload[f"next_obs__{group}"] = np.stack([row[group] for row in next_obs_rows])
    np.savez_compressed(args.out / "go2_rollout.npz", **payload)

    if frames:
        try:
            import imageio.v2 as imageio
            imageio.mimsave(args.out / "go2_rollout.mp4", frames, fps=max(1, round(1.0 / env_cfg.sim.mujoco.timestep / env_cfg.decimation)))
        except Exception as exc:
            print(f"[WARN] Could not encode MP4 ({exc}); raw rollout NPZ was saved.")

    manifest = {
        "task": args.task,
        "checkpoint": str(args.checkpoint.resolve()),
        "seed": args.seed,
        "device": device,
        "steps_recorded": len(actions),
        "action_shape": list(np.asarray(actions).shape[1:]) if actions else [],
        "observation_groups": group_names,
        "terminated": bool(terminated_rows[-1]) if terminated_rows else False,
        "truncated": bool(truncated_rows[-1]) if truncated_rows else False,
        "rendered_frames": len(frames),
    }
    (args.out / "rollout_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Saved: {(args.out / 'go2_rollout.npz').resolve()}")


if __name__ == "__main__":
    main()
