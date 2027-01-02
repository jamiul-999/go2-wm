"""Fail-closed profile/modality audit for the Go2 research HDF5 shard."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

PROFILES=("train_randomized","ood_low_friction","ood_com_shift","ood_mass_scale","ood_actuator_shift",
"ood_sensor_noise","ood_observation_delay","ood_joint_position_dropout","ood_rough_terrain","ood_push_disturbance")
SENSORS=("imu_accel","imu_gyro","foot_found","foot_force","foot_current_air_time","foot_last_air_time",
"foot_current_contact_time","foot_last_contact_time")

def audit_shard(shard,depth_size=64,min_per_profile=1,profiles=PROFILES,
                modality="depth",sync_tolerance=0.051):
    if modality not in ("depth", "rgbd"):
        raise ValueError("modality must be 'depth' or 'rgbd'")
    path=Path(shard)
    if not path.is_file(): raise FileNotFoundError(path)
    r={"shard":str(path.resolve()),"episodes":0,"transitions":0,"depth_frames":0,
       "profile_counts":Counter(),"errors":[],"warnings":[]}
    with h5py.File(path,"r") as h5:
        if "episodes" not in h5: raise ValueError("Missing /episodes")
        for eid,g in h5["episodes"].items():
            if eid.startswith("_pending_") or str(g.attrs.get("commit_state","complete"))!="complete":
                r["errors"].append(f"{eid}: incomplete/uncommitted episode"); continue
            r["episodes"]+=1
            base_required=("obs","actions","rewards","next_obs","terminated","truncated")
            base_missing=[key for key in base_required if key not in g]
            if base_missing:
                r["errors"].append(f"{eid}: missing transition arrays {base_missing}")
                continue
            n=int(g.attrs.get("num_transitions",len(g["rewards"])))
            r["transitions"]+=n
            meta=json.loads(g.attrs.get("metadata_json","{}")); spec=meta.get("collection_spec",{})
            profile=str(spec.get("profile",meta.get("randomization_profile","unknown")))
            r["profile_counts"][profile]+=1
            for k,shape in (("obs",(n,44)),("next_obs",(n,44)),("actions",(n,3))):
                if k not in g or g[k].shape!=shape: r["errors"].append(f"{eid}: {k} must have shape {shape}")
            for key in ("rewards","terminated","truncated"):
                if g[key].shape not in ((n,),(n,1)):
                    r["errors"].append(f"{eid}: {key} must contain one value per transition")
            needed=("depth","depth_valid","depth_timestamps","observation_timestamps","next_observation_timestamps")
            missing=[k for k in needed if k not in g]
            if missing: r["errors"].append(f"{eid}: missing depth/timestamp datasets {missing}")
            else:
                dep,valid=g["depth"],g["depth_valid"]; ft=np.asarray(g["depth_timestamps"],np.float64)
                if dep.ndim!=3 or dep.shape[1:]!=(depth_size,depth_size):
                    r["errors"].append(f"{eid}: unexpected depth shape {dep.shape}")
                if not np.isfinite(dep[...]).all() or np.any(dep[...]<0):
                    r["errors"].append(f"{eid}: depth contains invalid metric values")
                if valid.shape!=dep.shape: r["errors"].append(f"{eid}: depth_valid shape mismatch")
                if not len(ft) or len(ft)!=len(dep) or not np.isfinite(ft).all() or np.any(np.diff(ft)<=0):
                    r["errors"].append(f"{eid}: invalid depth timestamps")
                else:
                    r["depth_frames"]+=len(ft)
                    for k in ("observation_timestamps","next_observation_timestamps"):
                        qt=np.asarray(g[k],np.float64)
                        if qt.shape!=(n,) or not np.isfinite(qt).all():
                            r["errors"].append(f"{eid}: invalid {k}")
                        elif np.any(np.searchsorted(ft,qt,side="right")==0):
                            r["errors"].append(f"{eid}: no causal depth frame for {k}")
                if modality == "rgbd":
                    rgb_needed=("rgb","rgb_timestamps")
                    absent=[k for k in rgb_needed if k not in g]
                    if absent:
                        r["errors"].append(f"{eid}: missing RGB-D arrays {absent}")
                    else:
                        rgb=g["rgb"]; rt=np.asarray(g["rgb_timestamps"],np.float64)
                        if rgb.ndim!=4 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
                            r["errors"].append(f"{eid}: RGB must be uint8 [frames,height,width,3]")
                        if rgb.shape[1:3]!=dep.shape[1:3]:
                            r["errors"].append(f"{eid}: RGB/depth image dimensions differ")
                        if (not len(rt) or len(rt)!=len(rgb) or not np.isfinite(rt).all()
                                or np.any(np.diff(rt)<=0)):
                            r["errors"].append(f"{eid}: invalid RGB timestamps")
                        elif len(ft) and np.any(np.min(np.abs(rt[:,None]-ft[None,:]),axis=1)>sync_tolerance):
                            r["errors"].append(f"{eid}: RGB/depth synchronization exceeds {sync_tolerance}s")
                        elif len(ft):
                            for key in ("observation_timestamps","next_observation_timestamps"):
                                qt=np.asarray(g[key],np.float64)
                                if qt.shape!=(n,) or not np.isfinite(qt).all():
                                    continue
                                ri=np.searchsorted(rt,qt,side="right")-1
                                di=np.searchsorted(ft,qt,side="right")-1
                                causal=(ri>=0)&(di>=0)
                                if np.any(causal & (np.abs(rt[np.maximum(ri,0)]-ft[np.maximum(di,0)])>sync_tolerance)):
                                    r["errors"].append(f"{eid}: causal RGB/depth skew exceeds tolerance for {key}")
                    if "depth_valid" in g and (g["depth_valid"].shape!=dep.shape
                            or not np.isin(g["depth_valid"][...],(0,1)).all()):
                        r["errors"].append(f"{eid}: malformed depth validity mask")
                    elif "depth_valid" in g and np.any((g["depth_valid"][...].astype(bool)) & (dep[...]<=0)):
                        r["errors"].append(f"{eid}: valid depth pixels must be positive")
            for k in SENSORS:
                if k not in g: r["errors"].append(f"{eid}: missing sensor field {k}")
            for k in ("imu_accel","imu_gyro"):
                if k in g and (g[k].ndim!=2 or g[k].shape[0]!=n):
                    r["errors"].append(f"{eid}: {k} must have one row per transition")
            if not isinstance(meta.get("domain_randomization_realized"),dict) or not meta.get("domain_randomization_realized"):
                r["warnings"].append(f"{eid}: empty realized randomization snapshot")
            if not meta.get("simulator_git_commit") or not (meta.get("checkpoint_sha256") or meta.get("controller_checkpoint")):
                r["errors"].append(f"{eid}: missing simulator/controller provenance")
            terminal=np.asarray(g["terminated"]).reshape(-1)
            truncated=np.asarray(g["truncated"]).reshape(-1)
            if (n < 1 or not (bool(terminal[-1]) or bool(truncated[-1]))
                    or np.any(terminal[:-1]) or np.any(truncated[:-1])):
                # Final transition must be terminated or collector-truncated.
                r["errors"].append(f"{eid}: episode is incomplete or has ambiguous terminal flags")
            corr=meta.get("planner_sensor_corruption",{})
            if profile=="ood_rough_terrain" and not meta.get("rough_terrain",False):
                r["errors"].append(f"{eid}: rough terrain flag missing")
            if profile=="ood_push_disturbance" and not meta.get("push_disturbance",False):
                r["errors"].append(f"{eid}: push flag missing")
            if profile=="ood_observation_delay" and int(corr.get("planner_observation_delay_steps",0))<1:
                r["errors"].append(f"{eid}: delay setting missing")
            if profile=="ood_sensor_noise" and not any(float(corr.get(k,0))>0 for k in
              ("planner_gyro_noise_std","planner_joint_position_noise_std","planner_joint_velocity_noise_std")):
                r["errors"].append(f"{eid}: sensor noise settings missing")
            if profile=="ood_joint_position_dropout" and "joint_position" not in corr.get("planner_dropout_modalities",[]):
                r["errors"].append(f"{eid}: joint-position dropout missing")
    r["profile_counts"]=dict(sorted(r["profile_counts"].items()))
    for p in profiles:
        if r["profile_counts"].get(p,0)<min_per_profile: r["errors"].append(f"profile {p}: too few episodes")
    r["complete"]=not r["errors"]
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--shard",required=True)
    p.add_argument("--depth-size",type=int,default=64); p.add_argument("--min-per-profile",type=int,default=1)
    p.add_argument("--modality",choices=("depth","rgbd"),default="depth")
    p.add_argument("--sync-tolerance",type=float,default=.051)
    p.add_argument("--profiles",nargs="*",default=list(PROFILES)); p.add_argument("--output")
    a=p.parse_args(); r=audit_shard(a.shard,a.depth_size,a.min_per_profile,a.profiles,
                                    a.modality,a.sync_tolerance)
    rendered=json.dumps(r,indent=2); print(rendered)
    if a.output:
        q=Path(a.output)
        if q.exists(): raise FileExistsError(f"Refusing to overwrite audit report: {q}")
        q.parent.mkdir(parents=True,exist_ok=True); q.write_text(rendered)
    if not r["complete"]: raise SystemExit(1)
if __name__=="__main__": main()
