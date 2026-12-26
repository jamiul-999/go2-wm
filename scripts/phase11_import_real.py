#!/usr/bin/env python3
"""Import one already synchronized physical Go2 episode; never infer frames or units."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from go2_wm.data import write_episode

def import_episode(npz_path,output,episode_id,metadata_path=None):
    p=Path(npz_path)
    with np.load(p,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    for k in ("obs","actions","next_obs"):
        if k not in d: raise ValueError(f"Missing required field {k}")
    obs=np.asarray(d["obs"],np.float32); act=np.asarray(d["actions"],np.float32); nxt=np.asarray(d["next_obs"],np.float32)
    if obs.ndim!=2 or obs.shape[1]!=44 or nxt.shape!=obs.shape: raise ValueError("obs/next_obs must be aligned [N,44]")
    if act.shape!=(len(obs),3): raise ValueError("actions must be synchronized body-frame twist [N,3]")
    n=len(obs)
    if n<1: raise ValueError("Empty physical trajectory")
    if "timestamps" in d:
        ts=np.asarray(d["timestamps"],np.float64).reshape(-1)
        if len(ts)!=n or (n>1 and np.any(np.diff(ts)<=0)): raise ValueError("timestamps must be strictly increasing and aligned")
    reward_observed="rewards" in d
    rewards=np.asarray(d["rewards"],np.float32).reshape(n) if reward_observed else np.zeros(n,np.float32)
    rec={"obs":obs,"actions":act,"high_level_commands":act,"rewards":rewards,"next_obs":nxt,
        "terminated":np.asarray(d.get("terminated",np.zeros(n)),bool).reshape(n),
        "truncated":np.asarray(d.get("truncated",np.zeros(n)),bool).reshape(n)}
    if "timestamps" in d: rec["timestamps"]=ts
    meta={"data_domain":"physical_unitree_go2","reward_observed":bool(reward_observed),
        "reward_note":"Measured label supplied by producer" if reward_observed else "No physical reward label; zero placeholder ignored in Phase 11",
        "observation_convention":"44-D frozen actor-proprioception schema with command [6:9] removed",
        "action_convention":"body-frame twist [vx_m_s,vy_m_s,yaw_rate_rad_s]","source_npz":str(p)}
    if metadata_path: meta.update(json.loads(Path(metadata_path).read_text()))
    write_episode(output,episode_id,rec,meta)
    return {"episode_id":episode_id,"transitions":n,"reward_observed":reward_observed,"output":str(output)}
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--npz",required=True); ap.add_argument("--output",required=True)
    ap.add_argument("--episode-id",required=True); ap.add_argument("--metadata")
    a=ap.parse_args(); print(json.dumps(import_episode(a.npz,a.output,a.episode_id,a.metadata),indent=2))
if __name__=="__main__": main()
