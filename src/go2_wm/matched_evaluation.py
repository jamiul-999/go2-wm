"""Matched held-out evaluation for proprioceptive and depth-conditioned world models.

Every architecture sees identical episode IDs and logged high-level action
sequences. Visual JEPA receives only the latest depth frame whose timestamp is
not later than the planner observation. Open-loop rollouts reuse the predicted
latent, not future image frames.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .planning import WorldModelPredictor
from .visual_jepa import _aligned_rgbd_indices, _rgb_image
from .splits import validate_manifest

FEATURE_GROUPS = {
    "base_ang_vel_and_projected_gravity": (0, 6),
    "gait_phase": (6, 8),
    "joint_position_relative": (8, 20),
    "joint_velocity_relative": (20, 32),
    "previous_policy_action": (32, 44),
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_split(shard, split_file, split_name, require_visual=False):
    manifest = json.loads(Path(split_file).read_text())
    validate_manifest(manifest)
    ids = manifest["splits"].get(split_name)
    if not ids:
        raise ValueError(f"Split {split_name!r} is missing or empty")
    rows = []
    with h5py.File(shard, "r") as h5:
        for eid in ids:
            if eid not in h5["episodes"]:
                raise KeyError(f"Episode {eid} from split is absent from HDF5 shard")
            g = h5["episodes"][eid]
            obs = np.asarray(g["obs"], np.float32)
            nxt = np.asarray(g["next_obs"], np.float32)
            actions = np.asarray(g["actions"], np.float32)
            rewards = np.asarray(g["rewards"], np.float32).reshape(-1)
            if obs.ndim != 2 or obs.shape[1] != 44 or nxt.shape != obs.shape:
                raise ValueError(f"{eid}: expected obs/next_obs with shape [N,44]")
            if actions.shape != (len(obs), 3) or rewards.shape != (len(obs),):
                raise ValueError(f"{eid}: expected aligned 3-D twist actions and scalar rewards")
            row = {"episode_id": eid, "obs": obs, "next_obs": nxt,
                   "actions": actions, "rewards": rewards}
            if require_visual:
                required = ("depth", "depth_timestamps")
                rgbd = require_visual == "rgbd_jepa"
                if rgbd: required += ("rgb", "rgb_timestamps")
                missing = [key for key in required if key not in g]
                if missing:
                    raise ValueError(f"{eid}: visual matched evaluation requires {missing}")
                depth = np.asarray(g["depth"], dtype=np.float32)
                if depth.ndim == 4 and depth.shape[-1] == 1:
                    depth = depth[..., 0]
                if depth.ndim != 3:
                    raise ValueError(f"{eid}: depth must have shape [frames,H,W]")
                frame_times = np.asarray(g["depth_timestamps"], dtype=np.float64)
                if (len(frame_times) != len(depth) or not np.isfinite(frame_times).all()
                        or np.any(np.diff(frame_times) <= 0)):
                    raise ValueError(f"{eid}: invalid depth stream timestamps")
                if "depth_valid" in g:
                    valid = np.asarray(g["depth_valid"], dtype=np.float32)
                    if valid.ndim == 4 and valid.shape[-1] == 1:
                        valid = valid[..., 0]
                    if valid.shape != depth.shape:
                        raise ValueError(f"{eid}: depth validity mask shape mismatch")
                else:
                    valid = ((depth > 0) & np.isfinite(depth)).astype(np.float32)
                if "observation_timestamps" not in g:
                    raise ValueError(f"{eid}: missing planner observation source timestamps")
                obs_times = np.asarray(g["observation_timestamps"], dtype=np.float64)
                if obs_times.shape != (len(obs),) or not np.isfinite(obs_times).all():
                    raise ValueError(f"{eid}: planner observation timestamps are invalid")
                indices = np.searchsorted(frame_times, obs_times, side="right") - 1
                if np.any(indices < 0):
                    raise ValueError(f"{eid}: some observations have no causal depth frame")
                row.update({"depth": depth, "depth_valid": valid,
                            "depth_timestamps": frame_times,
                            "observation_timestamps": obs_times,
                            "depth_indices": indices.astype(np.int64)})
                if rgbd:
                    rgb = _rgb_image(g["rgb"])
                    rgb_times = np.asarray(g["rgb_timestamps"], dtype=np.float64)
                    if len(rgb) != len(rgb_times) or not np.isfinite(rgb_times).all() or np.any(np.diff(rgb_times) <= 0):
                        raise ValueError(f"{eid}: invalid RGB stream timestamps")
                    ri, di = _aligned_rgbd_indices(rgb_times, frame_times, obs_times, eid)
                    row.update({"rgb": rgb, "rgb_timestamps": rgb_times,
                                "rgb_indices": ri, "depth_indices": di})
            rows.append(row)
    return manifest, rows


def _rollout_proprio(predictor, state, actions, horizon):
    predicted_return = 0.0
    for offset in range(horizon):
        delta, reward, _ = predictor.predict(state, actions[offset])
        state = state + np.asarray(delta, np.float32).reshape(1, 44)[0]
        predicted_return += float(np.asarray(reward).reshape(-1)[0])
    return state, predicted_return


def _rollout_visual(predictor, state, actions, hidden, horizon):
    predicted_return = 0.0
    for offset in range(horizon):
        delta, reward, _, hidden = predictor.predict_with_hidden(
            state, actions[offset], hidden
        )
        state = state + np.asarray(delta, np.float32).reshape(1, 44)[0]
        predicted_return += float(np.asarray(reward).reshape(-1)[0])
    return state, predicted_return


def evaluate_matched(shard, split_file, checkpoints, split_name="test_id",
                     horizons=(1, 5, 10, 25), device=None, rollout_stride=25):
    if rollout_stride < 1:
        raise ValueError("rollout_stride must be positive")
    if not checkpoints:
        raise ValueError("At least one model checkpoint is required")
    manifest, episodes = _load_split(
        shard, split_file, split_name,
        require_visual=("rgbd_jepa" if "rgbd_jepa" in checkpoints else
                        "visual_jepa" if "visual_jepa" in checkpoints else False),
    )
    models = {
        kind: WorldModelPredictor(kind, path, device=device)
        for kind, path in checkpoints.items()
    }
    reports = {}
    total_transitions = sum(len(row["obs"]) for row in episodes)
    for kind, predictor in models.items():
        visual = kind in ("visual_jepa", "rgbd_jepa")
        one_state, one_reward, uncertainty = [], [], []
        multi_state = {int(h): [] for h in horizons}
        multi_reward = {int(h): [] for h in horizons}
        for row in episodes:
            eid = row["episode_id"]
            obs, actions = row["obs"], row["actions"]
            nxt, rewards = row["next_obs"], row["rewards"]
            if kind == "visual_jepa":
                depth, valid = row["depth"], row["depth_valid"]
                indices = row["depth_indices"]
                current_depth = depth[indices]
                current_valid = valid[indices]
                hidden = predictor.encode_depth_batch(current_depth, current_valid)
                delta, pred_reward, pred_unc, _ = predictor.predict_with_hidden(
                    obs, actions, hidden
                )
            elif kind == "rgbd_jepa":
                depth, valid = row["depth"], row["depth_valid"]
                rgb=row["rgb"]
                ri,di=row["rgb_indices"],row["depth_indices"]
                hidden=predictor.encode_rgbd_batch(rgb[ri],depth[di],valid[di])
                delta,pred_reward,pred_unc,_=predictor.predict_with_hidden(obs,actions,hidden)
            else:
                delta, pred_reward, pred_unc = predictor.predict(obs, actions)
            delta = np.asarray(delta, np.float32).reshape(len(obs), 44)
            pred_reward = np.asarray(pred_reward, np.float64).reshape(len(obs))
            pred_unc = np.asarray(pred_unc, np.float64).reshape(len(obs))
            one_state.append(delta - (nxt - obs))
            one_reward.append(pred_reward - rewards)
            uncertainty.extend(pred_unc.tolist())
            for horizon in multi_state:
                last_start = len(obs) - horizon
                for start in range(0, last_start + 1, rollout_stride):
                    state = obs[start].copy()
                    if kind == "visual_jepa":
                        hidden0 = predictor.encode_depth(
                            depth[indices[start]], valid[indices[start]]
                        )
                        state_pred, return_pred = _rollout_visual(
                            predictor, state, actions[start:start+horizon],
                            hidden0, horizon,
                        )
                    elif kind == "rgbd_jepa":
                        hidden0=predictor.encode_rgbd(rgb[ri[start]],depth[di[start]],valid[di[start]])
                        state_pred,return_pred=_rollout_visual(
                            predictor,state,actions[start:start+horizon],hidden0,horizon)
                    else:
                        state_pred, return_pred = _rollout_proprio(
                            predictor, state, actions[start:start+horizon], horizon,
                        )
                    multi_state[horizon].append(state_pred - nxt[start + horizon - 1])
                    multi_reward[horizon].append(
                        return_pred - float(np.sum(rewards[start:start+horizon]))
                    )
        state_error = np.concatenate(one_state).astype(np.float64)
        reward_error = np.concatenate(one_reward).astype(np.float64)
        reports[kind] = {
            "one_step": {
                "transitions": len(state_error),
                "state_delta_rmse": float(np.sqrt(np.mean(state_error ** 2))),
                "reward_rmse": float(np.sqrt(np.mean(reward_error ** 2))),
                "uncertainty_proxy_mean": float(np.mean(uncertainty)),
                "state_group_rmse": {
                    name: float(np.sqrt(np.mean(state_error[:, lo:hi] ** 2)))
                    for name, (lo, hi) in FEATURE_GROUPS.items()
                },
            },
            "open_loop_by_horizon": {
                str(h): {
                    "rollout_state_rmse": float(np.sqrt(np.mean(np.asarray(multi_state[h]) ** 2))) if multi_state[h] else None,
                    "cumulative_reward_rmse": float(np.sqrt(np.mean(np.asarray(multi_reward[h]) ** 2))) if multi_reward[h] else None,
                    "starting_windows": len(multi_state[h]),
                } for h in multi_state
            },
        }
    return {
        "split": split_name, "episodes": len(episodes),
        "transitions": total_transitions,
        "episode_ids": [row["episode_id"] for row in episodes],
        "input_sha256": {"simulation_shard": _sha256(shard),
                         "split_manifest": _sha256(split_file)},
        "model_checkpoint_sha256": {
            kind: _sha256(path) for kind, path in checkpoints.items()
        },
        "visual_preprocessing": {
            kind: getattr(predictor,"p",{}).get("preprocessing")
            for kind, predictor in models.items()
            if kind in ("visual_jepa", "rgbd_jepa")
        },
        "models": reports,
        "protocol": {
            "shared_episode_ids": True,
            "shared_logged_action_sequences": True,
            "planning_observation_dim": 44,
            "high_level_action_dim": 3,
            "state_feature_groups": FEATURE_GROUPS,
            "rollout_window_stride": rollout_stride,
            "visual_alignment": "Latest causal frame for each camera; RGB/depth pairing must satisfy checkpoint synchronization tolerance",
            "visual_rollout": "Only the initial image-derived latent is provided; subsequent latent states are model-predicted.",
            "multi_step_scope": "Open-loop autoregressive rollout under the logged command sequence.",
            "not_claimed": "No closed-loop MPC comparison or simulator counterfactual evaluation.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--split-name", default="test_id")
    parser.add_argument("--mlp", required=True)
    parser.add_argument("--ensemble", required=True)
    parser.add_argument("--jepa", required=True)
    parser.add_argument("--visual-jepa", default=None,
                        help="Optional depth-conditioned visual JEPA checkpoint; requires depth data.")
    parser.add_argument("--rgbd-jepa", default=None,
                        help="Optional RGB + metric-depth JEPA checkpoint; requires synchronized RGB-D data.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rollout-stride", type=int, default=25)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite matched evaluation report: {output}")
    checkpoints = {"mlp": args.mlp, "ensemble": args.ensemble, "jepa": args.jepa}
    if args.visual_jepa:
        checkpoints["visual_jepa"] = args.visual_jepa
    if args.rgbd_jepa:
        checkpoints["rgbd_jepa"] = args.rgbd_jepa
    result = evaluate_matched(
        args.shard, args.split, checkpoints, args.split_name,
        device=args.device, rollout_stride=args.rollout_stride,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

