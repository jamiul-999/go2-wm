"""Matched held-out evaluation for deterministic, ensemble and numeric JEPA models.

All models are evaluated on identical episode splits, initial states and logged
high-level command sequences. Multi-step results are open-loop model rollouts,
not closed-loop controller performance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from .planning import WorldModelPredictor
from .splits import validate_manifest

FEATURE_GROUPS = {
    "base_ang_vel_and_projected_gravity": (0, 6),
    "gait_phase": (6, 8),
    "joint_position_relative": (8, 20),
    "joint_velocity_relative": (20, 32),
    "previous_policy_action": (32, 44),
}

def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def _load_split(shard, split_file, split_name):
    manifest=json.loads(Path(split_file).read_text())
    validate_manifest(manifest)
    ids=manifest["splits"].get(split_name)
    if not ids:
        raise ValueError(f"Split {split_name!r} is missing or empty")
    rows=[]
    with h5py.File(shard,"r") as h5:
        for eid in ids:
            if eid not in h5["episodes"]:
                raise KeyError(f"Episode {eid} from split is absent from HDF5 shard")
            g=h5["episodes"][eid]
            obs=np.asarray(g["obs"],np.float32)
            nxt=np.asarray(g["next_obs"],np.float32)
            actions=np.asarray(g["actions"],np.float32)
            rewards=np.asarray(g["rewards"],np.float32).reshape(-1)
            if obs.ndim!=2 or obs.shape[1]!=44 or nxt.shape!=obs.shape:
                raise ValueError(f"{eid}: expected obs/next_obs with shape [N,44]")
            if actions.shape!=(len(obs),3) or rewards.shape!=(len(obs),):
                raise ValueError(f"{eid}: expected aligned 3-D twist actions and scalar rewards")
            rows.append((eid,obs,actions,rewards,nxt))
    return manifest,rows

def evaluate_matched(shard, split_file, checkpoints, split_name="test_id",
                     horizons=(1,5,10,25), device=None):
    manifest,episodes=_load_split(shard,split_file,split_name)
    models={kind:WorldModelPredictor(kind,path,device=device) for kind,path in checkpoints.items()}
    if not models:
        raise ValueError("At least one model checkpoint is required")
    reports={}
    total_transitions=sum(len(row[1]) for row in episodes)
    for kind,predictor in models.items():
        one_state=[]; one_reward=[]; uncertainty=[]
        multi_state={int(h):[] for h in horizons}
        multi_reward={int(h):[] for h in horizons}
        for eid,obs,actions,rewards,next_obs in episodes:
            for start in range(len(obs)):
                delta,pred_reward,pred_unc=predictor.predict(obs[start],actions[start])
                delta=np.asarray(delta,np.float32).reshape(1,44)[0]
                pred_reward=float(np.asarray(pred_reward).reshape(-1)[0])
                uncertainty.append(float(np.asarray(pred_unc).reshape(-1)[0]))
                one_state.append(delta-(next_obs[start]-obs[start]))
                one_reward.append(pred_reward-rewards[start])
            for horizon in multi_state:
                for start in range(0,max(0,len(obs)-horizon+1)):
                    state=obs[start].copy()
                    predicted_return=0.0
                    for offset in range(horizon):
                        delta,pred_reward,_=predictor.predict(state,actions[start+offset])
                        state=state+np.asarray(delta,np.float32).reshape(1,44)[0]
                        predicted_return+=float(np.asarray(pred_reward).reshape(-1)[0])
                    target_state=next_obs[start+horizon-1]
                    target_return=float(np.sum(rewards[start:start+horizon]))
                    multi_state[horizon].append(state-target_state)
                    multi_reward[horizon].append(predicted_return-target_return)
        state_error=np.asarray(one_state,dtype=np.float64)
        reward_error=np.asarray(one_reward,dtype=np.float64)
        reports[kind]={
            "one_step":{"transitions":len(one_state),
                "state_delta_rmse":float(np.sqrt(np.mean(state_error**2))),
                "reward_rmse":float(np.sqrt(np.mean(reward_error**2))),
                "uncertainty_proxy_mean":float(np.mean(uncertainty)),
                "state_group_rmse":{
                    name:float(np.sqrt(np.mean(state_error[:,lo:hi]**2)))
                    for name,(lo,hi) in FEATURE_GROUPS.items()
                }},
            "open_loop_by_horizon":{
                str(h):{
                    "rollout_state_rmse":float(np.sqrt(np.mean(np.asarray(multi_state[h])**2))) if multi_state[h] else None,
                    "cumulative_reward_rmse":float(np.sqrt(np.mean(np.asarray(multi_reward[h])**2))) if multi_reward[h] else None,
                    "starting_windows":len(multi_state[h]),
                } for h in multi_state
            },
        }
    return {
        "split":split_name,"episodes":len(episodes),"transitions":total_transitions,
        "episode_ids":[x[0] for x in episodes],
        "model_checkpoint_sha256":{kind:_sha256(path) for kind,path in checkpoints.items()},
        "models":reports,
        "protocol":{
            "shared_episode_ids":True,"shared_logged_action_sequences":True,
            "planning_observation_dim":44,"high_level_action_dim":3,
            "state_feature_groups":FEATURE_GROUPS,
            "multi_step_scope":"Open-loop, autoregressive state rollout under the same logged command sequence.",
            "not_claimed":"No closed-loop MPC comparison or simulator counterfactual evaluation is performed here."
        },
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard",required=True);p.add_argument("--split",required=True)
    p.add_argument("--split-name",default="test_id")
    p.add_argument("--mlp",required=True);p.add_argument("--ensemble",required=True);p.add_argument("--jepa",required=True)
    p.add_argument("--output",required=True);p.add_argument("--device",default=None)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(f"Refusing to overwrite matched evaluation report: {out}")
    result=evaluate_matched(a.shard,a.split,{"mlp":a.mlp,"ensemble":a.ensemble,"jepa":a.jepa},a.split_name,device=a.device)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
