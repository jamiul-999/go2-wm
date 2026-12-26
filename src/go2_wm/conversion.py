"""Convert checkpoint-backed Go2 rollout NPZ files to episode-oriented HDF5."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from .data import write_episode

def convert_one(npz_path, shard_path, episode_id=None):
    src=Path(npz_path)
    manifest_path=src.parent/"rollout_manifest.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    with np.load(src,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    required=("obs__actor","next_obs__actor","command_twist","rewards","terminated","truncated")
    missing=[k for k in required if k not in d]
    if missing: raise ValueError(f"{src} missing {missing}")
    a=np.asarray(d["obs__actor"],np.float32); an=np.asarray(d["next_obs__actor"],np.float32)
    if a.ndim!=2 or a.shape[1]<9 or an.shape!=a.shape: raise ValueError("Expected aligned actor observations with at least 9 columns")
    # Current command fields [6:9] are the planner action, not state.
    obs=np.concatenate((a[:,:6],a[:,9:]),axis=1)
    next_obs=np.concatenate((an[:,:6],an[:,9:]),axis=1)
    cmd=np.asarray(d["command_twist"],np.float32)
    n=len(obs)
    if cmd.shape!=(n,3): raise ValueError(f"Expected high-level twist command [N,3], got {cmd.shape}")
    record={"obs":obs,"actions":cmd,"high_level_commands":cmd,
            "rewards":np.asarray(d["rewards"],np.float32).reshape(n),
            "next_obs":next_obs,
            "terminated":np.asarray(d["terminated"],bool).reshape(n),
            "truncated":np.asarray(d["truncated"],bool).reshape(n)}
    if "policy_action_raw" in d: record["low_level_actions"]=np.asarray(d["policy_action_raw"],np.float32)
    elif "actions" in d: record["low_level_actions"]=np.asarray(d["actions"],np.float32)
    if "obs__critic" in d: record["ground_truth_obs"]=np.asarray(d["obs__critic"],np.float32)
    raw_fields={"ground_truth__sim_time":"sim_timestamps",
      "ground_truth__joint_pos":"ground_truth_joint_pos","ground_truth__joint_vel":"ground_truth_joint_vel",
      "ground_truth__base_pose_w":"ground_truth_base_pose_w","ground_truth__base_velocity_w":"ground_truth_base_velocity_w",
      "next_ground_truth__joint_pos":"next_ground_truth_joint_pos","next_ground_truth__joint_vel":"next_ground_truth_joint_vel",
      "next_ground_truth__base_pose_w":"next_ground_truth_base_pose_w","next_ground_truth__base_velocity_w":"next_ground_truth_base_velocity_w"}
    for source,dest in raw_fields.items():
        if source in d: record[dest]=np.asarray(d[source])
    for key in ("ground_truth__foot_found","ground_truth__foot_force","ground_truth__foot_site_pose_w","ground_truth__foot_site_velocity_w"):
        if key in d: record[key.replace("ground_truth__","")]=np.asarray(d[key])
    eid=str(episode_id if episode_id is not None else f"{src.parent.name}-{src.stem}")
    metadata={"source_npz":str(src),"source_manifest":str(manifest_path),
              "seed":manifest.get("seed"),"task":manifest.get("task"),
              "simulator_git_commit":manifest.get("simulator_git_commit"),
              "checkpoint_sha256":manifest.get("checkpoint_sha256"),
              "controller_checkpoint":manifest.get("checkpoint"),
              "control_dt_seconds":manifest.get("control_dt_seconds"),
              "control_frequency_hz":manifest.get("control_frequency_hz"),
              "joint_names_entity_order":manifest.get("joint_names_entity_order"),
              "domain_randomization_overrides":manifest.get("domain_randomization_overrides",{}),
              "randomization_events":manifest.get("randomization_events",{}),
              "model_observation":"actor proprioception with embedded command [6:9] removed",
              "planner_action":"high-level body-frame twist [vx, vy, yaw_rate]; 12-D PPO action is audit only"}
    write_episode(shard_path,eid,record,metadata)
    return {"episode_id":eid,"transitions":n,"obs_dim":obs.shape[1],"action_dim":3}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",nargs="+",required=True); p.add_argument("--output",required=True)
    p.add_argument("--episode-ids",nargs="*",default=None); a=p.parse_args()
    if a.episode_ids and len(a.episode_ids)!=len(a.inputs): p.error("--episode-ids needs one ID per input")
    out=[]
    for i,path in enumerate(a.inputs): out.append(convert_one(path,a.output,a.episode_ids[i] if a.episode_ids else None))
    print(json.dumps({"output":a.output,"episodes":out},indent=2))
if __name__=="__main__": main()
