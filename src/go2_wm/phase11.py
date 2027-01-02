"""Phase 11 real-Go2 dataset preparation and state-only transfer baseline."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import h5py
import numpy as np

FEATURE_NAMES = (["gyro_x","gyro_y","gyro_z","gravity_x","gravity_y","gravity_z"]
 + [f"joint_pos_{i}" for i in range(12)] + [f"joint_vel_{i}" for i in range(12)])
FEATURE_GROUPS = {"imu_gyro":(0,3),"projected_gravity":(3,6),"joint_position":(6,18),"joint_velocity":(18,30)}
CANONICAL_JOINT_NAMES = [f"{leg}_{joint}_joint" for leg in ("FR","FL","RR","RL") for joint in ("hip","thigh","calf")]

def _rotation_from_quaternion_wxyz(q):
    q=np.asarray(q,dtype=np.float64)
    if q.ndim!=2 or q.shape[1]!=4: raise ValueError("base quaternion must be [N,4] in wxyz order")
    norm=np.linalg.norm(q,axis=1,keepdims=True)
    if np.any(~np.isfinite(norm)) or np.any(norm<1e-8): raise ValueError("Invalid base quaternion")
    w,x,y,z=(q/norm).T
    R=np.empty((len(q),3,3),dtype=np.float64)
    R[:,0,0]=1-2*(y*y+z*z); R[:,0,1]=2*(x*y-z*w); R[:,0,2]=2*(x*z+y*w)
    R[:,1,0]=2*(x*y+z*w); R[:,1,1]=1-2*(x*x+z*z); R[:,1,2]=2*(y*z-x*w)
    R[:,2,0]=2*(x*z-y*w); R[:,2,1]=2*(y*z+x*w); R[:,2,2]=1-2*(x*x+y*y)
    return R

def compose_sim_state(base_pose_w,base_velocity_w,joint_pos,joint_vel,joint_names):
    pose=np.asarray(base_pose_w,dtype=np.float64)
    vel=np.asarray(base_velocity_w,dtype=np.float64)
    q=np.asarray(joint_pos,dtype=np.float32); dq=np.asarray(joint_vel,dtype=np.float32)
    if pose.ndim!=2 or pose.shape[1]!=7: raise ValueError("base_pose_w must be [N,7] (xyz + quaternion wxyz)")
    if vel.shape!=(len(pose),6): raise ValueError("base_velocity_w must be [N,6] (world linear + angular)")
    if q.shape!=(len(pose),12) or dq.shape!=q.shape: raise ValueError("joint_pos/joint_vel must be [N,12]")
    names=list(joint_names)
    if len(names)!=12 or len(set(names))!=12: raise ValueError("joint_names_entity_order must contain 12 unique joint names")
    missing=[n for n in CANONICAL_JOINT_NAMES if n not in names]
    if missing: raise ValueError(f"Simulator joint order missing canonical Go2 joints: {missing}")
    order=[names.index(n) for n in CANONICAL_JOINT_NAMES]
    R=_rotation_from_quaternion_wxyz(pose[:,3:7])
    gyro_body=np.einsum("nji,nj->ni",R,vel[:,3:6])
    gravity_body=np.einsum("nji,j->ni",R,np.asarray([0.,0.,-1.]))
    state=np.concatenate([gyro_body,gravity_body,q[:,order],dq[:,order]],axis=1).astype(np.float32)
    if not np.isfinite(state).all(): raise ValueError("Raw simulator state contains NaN/Inf")
    return state

def compose_real_state(gyro_body,gravity_body,joint_pos,joint_vel):
    arrays=[np.asarray(x,dtype=np.float32) for x in (gyro_body,gravity_body,joint_pos,joint_vel)]
    shapes=[3,3,12,12]
    for name,a,d in zip(("gyro_body","gravity_body","joint_pos","joint_vel"),arrays,shapes):
        if a.ndim!=2 or a.shape[1]!=d: raise ValueError(f"{name} must be [N,{d}], got {a.shape}")
    if len({len(a) for a in arrays})!=1: raise ValueError("Sensor arrays have different sample counts")
    state=np.concatenate(arrays,axis=1)
    if not np.isfinite(state).all(): raise ValueError("Real state contains NaN/Inf")
    return state

def _write_episode(h5,eid,obs,nxt,timestamps,metadata):
    root=h5.require_group("episodes")
    if eid in root: raise ValueError(f"Episode {eid!r} already exists")
    pending=f"_pending_{eid}"
    if pending in root: del root[pending]
    g=root.create_group(pending)
    try:
        g.attrs["commit_state"]="pending"
        g.create_dataset("obs",data=np.asarray(obs,np.float32),compression="gzip")
        g.create_dataset("next_obs",data=np.asarray(nxt,np.float32),compression="gzip")
        g.create_dataset("timestamps",data=np.asarray(timestamps,np.float64),compression="gzip")
        g.attrs["metadata_json"]=json.dumps(metadata,sort_keys=True)
        g.attrs["num_transitions"]=len(obs)
        g.attrs["commit_state"]="complete"
        h5.flush()
        root.move(pending,eid)
        h5.flush()
    except Exception:
        if pending in root: del root[pending]
        h5.flush()
        raise

def prepare_sim_shard(source_shard,output_shard):
    if Path(output_shard).exists():
        raise FileExistsError(f"Refusing to overwrite prepared simulation shard: {output_shard}")
    if Path(source_shard).resolve()==Path(output_shard).resolve():
        raise ValueError("Source and output shards must be different paths")
    count=0
    Path(output_shard).parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(source_shard,"r") as src,h5py.File(output_shard,"w") as dst:
        if "episodes" not in src: raise ValueError("Source shard has no episodes group")
        for eid in sorted(src["episodes"].keys()):
            g=src["episodes"][eid]
            meta=json.loads(g.attrs.get("metadata_json","{}"))
            required=("ground_truth_base_pose_w","ground_truth_base_velocity_w","ground_truth_joint_pos","ground_truth_joint_vel")
            missing=[k for k in required if k not in g]
            if missing: raise ValueError(f"{eid}: raw simulator ground truth missing {missing}; reconvert rollout NPZs with the updated conversion.py")
            joint_names=meta.get("joint_names_entity_order")
            if not joint_names: raise ValueError(f"{eid}: joint_names_entity_order missing from metadata; reconvert with the updated converter")
            obs=compose_sim_state(g["ground_truth_base_pose_w"][...],g["ground_truth_base_velocity_w"][...],
                                  g["ground_truth_joint_pos"][...],g["ground_truth_joint_vel"][...],joint_names)
            nxt=compose_sim_state(g["next_ground_truth_base_pose_w"][...],g["next_ground_truth_base_velocity_w"][...],
                                  g["next_ground_truth_joint_pos"][...],g["next_ground_truth_joint_vel"][...],joint_names)
            if len(obs)!=len(nxt): raise ValueError(f"{eid}: obs/next_obs length mismatch")
            ts=g["sim_timestamps"][...] if "sim_timestamps" in g else np.arange(len(obs),dtype=np.float64)*float(meta.get("control_dt_seconds",.02))
            _write_episode(dst,eid,obs,nxt,ts,{"data_domain":"simulation","source_episode":eid,"source_metadata":meta,"feature_schema":"go2_shared_proprio_30_v1"})
            count+=1
        dst.attrs["schema_version"]="phase11_shared_proprio_30_v1"
        dst.attrs["feature_names_json"]=json.dumps(FEATURE_NAMES)
    return {"output":str(output_shard),"episodes":count,"feature_dim":30}

def import_real_npz(npz_path,output_shard,episode_id,metadata_path=None,expected_hz=50.,max_gap_factor=1.5):
    with np.load(npz_path,allow_pickle=False) as z:
        required=("gyro_body","gravity_body","joint_pos","joint_vel","timestamps")
        missing=[k for k in required if k not in z]
        if missing: raise ValueError(f"NPZ missing canonical fields: {missing}")
        state=compose_real_state(*(z[k] for k in required[:4]))
        ts=np.asarray(z["timestamps"],dtype=np.float64).reshape(-1)
    if len(ts)!=len(state) or len(ts)<3: raise ValueError("Need at least 3 aligned samples")
    dt=np.diff(ts)
    if not np.isfinite(ts).all() or np.any(dt<=0): raise ValueError("Timestamps must be finite and strictly increasing")
    nominal=1./float(expected_hz)
    if np.any(dt>nominal*max_gap_factor): raise ValueError("Timestamp gap exceeds continuity limit; split the bag")
    metadata={"data_domain":"physical_unitree_go2","source_dataset":"Quadruped-SLAM / QuadSLAM",
      "feature_schema":"go2_shared_proprio_30_v1","feature_names":FEATURE_NAMES,
      "observation_convention":"body gyro rad/s, projected gravity, joint positions rad, joint velocities rad/s",
      "action_available":False,"action_note":"No verified high-level command stream is inferred.",
      "target_frequency_hz":float(expected_hz),"source_npz":str(npz_path),
      "transitions":len(state)-1,"median_dt_seconds":float(np.median(dt)),"dt_std_seconds":float(np.std(dt))}
    if metadata_path: metadata.update(json.loads(Path(metadata_path).read_text()))
    Path(output_shard).parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(output_shard,"a") as h5:
        h5.attrs["schema_version"]="phase11_shared_proprio_30_v1"
        h5.attrs["feature_names_json"]=json.dumps(FEATURE_NAMES)
        _write_episode(h5,str(episode_id),state[:-1],state[1:],ts[:-1],metadata)
    return {"episode_id":str(episode_id),"transitions":len(state)-1,"feature_dim":30,
            "median_dt_seconds":float(np.median(dt)),"output":str(output_shard)}

def _read_ids(shard,ids):
    xs=[]; ys=[]
    with h5py.File(shard,"r") as h5:
        for eid in ids:
            g=h5["episodes"][eid]; o=np.asarray(g["obs"],np.float32); n=np.asarray(g["next_obs"],np.float32)
            if o.shape!=n.shape or o.ndim!=2 or o.shape[1]!=30: raise ValueError(f"{eid}: expected [N,30]")
            xs.append(o); ys.append(n-o)
    if not xs: raise ValueError("No episodes in split")
    return np.concatenate(xs),np.concatenate(ys)

def train_state_model(sim_shard,split_json,output,epochs=100,hidden=256,batch_size=1024,seed=2026,patience=12):
    output_path = Path(output)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing Phase 11 state checkpoint: {output_path}")
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader,TensorDataset
    except ImportError as exc: raise RuntimeError("Install go2-wm[model]") from exc
    split=json.loads(Path(split_json).read_text())["splits"]
    torch.manual_seed(seed); np.random.seed(seed)
    x,y=_read_ids(sim_shard,split["train"]); xv,yv=_read_ids(sim_shard,split["validation"])
    xm,xs=x.mean(0),x.std(0).clip(1e-6); ym,ys=y.mean(0),y.std(0).clip(1e-6)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=nn.Sequential(nn.Linear(30,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,30)).to(device)
    ds=TensorDataset(torch.tensor((x-xm)/xs,dtype=torch.float32),torch.tensor((y-ym)/ys,dtype=torch.float32))
    loader=DataLoader(ds,batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    vx=torch.tensor((xv-xm)/xs,dtype=torch.float32,device=device); vy=torch.tensor((yv-ym)/ys,dtype=torch.float32,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3); best=float("inf"); best_state=None; stale=0
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); loss=nn.functional.mse_loss(model(xb),yb)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),10); opt.step()
        model.eval()
        with torch.no_grad(): val=float(nn.functional.mse_loss(model(vx),vy).cpu())
        if val<best:
            best=val; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=patience: break
    model.load_state_dict(best_state)
    payload={"format_version":1,"model_type":"state_only_mlp_30d","state_dict":model.state_dict(),"hidden":hidden,
      "x_mean":xm,"x_std":xs,"y_mean":ym,"y_std":ys,"feature_names":FEATURE_NAMES,
      "train_episode_ids":split["train"],"split":split,"seed":seed,"best_validation_normalized_mse":best,"action_conditioning":False}
    Path(output).parent.mkdir(parents=True,exist_ok=True); torch.save(payload,output)
    return {"checkpoint":str(output),"best_validation_normalized_mse":best,"epochs_run":epoch+1,"device":device,
      "note":"Action-marginalized state-only transfer baseline; not the main action-conditioned model."}

def evaluate_real(real_shard,checkpoint,output,horizons=(1,5,10,25)):
    if Path(output).exists(): raise FileExistsError(f"Refusing to overwrite report: {output}")
    try:
        import torch
        from torch import nn
    except ImportError as exc: raise RuntimeError("Install go2-wm[model]") from exc
    p=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if p.get("model_type")!="state_only_mlp_30d" or p.get("action_conditioning") is not False:
        raise ValueError("Expected Phase 11 30-D state-only checkpoint")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=nn.Sequential(nn.Linear(30,p["hidden"]),nn.SiLU(),nn.Linear(p["hidden"],p["hidden"]),nn.SiLU(),nn.Linear(p["hidden"],30)).to(device)
    model.load_state_dict(p["state_dict"]); model.eval()
    xm,xs,ym,ys=[np.asarray(p[k]) for k in ("x_mean","x_std","y_mean","y_std")]
    reports=[]; all_err=[]
    with h5py.File(real_shard,"r") as h5:
        for eid in sorted(h5["episodes"].keys()):
            g=h5["episodes"][eid]; meta=json.loads(g.attrs.get("metadata_json","{}"))
            if meta.get("data_domain")!="physical_unitree_go2": continue
            obs=np.asarray(g["obs"],np.float32); nxt=np.asarray(g["next_obs"],np.float32)
            if obs.shape!=nxt.shape or obs.ndim!=2 or obs.shape[1]!=30: raise ValueError(f"{eid}: expected [N,30]")
            x=torch.tensor((obs-xm)/xs,dtype=torch.float32,device=device)
            with torch.no_grad(): delta=model(x).cpu().numpy()*ys+ym
            err=delta-(nxt-obs); all_err.append(err); groups={}
            for name,(lo,hi) in FEATURE_GROUPS.items(): groups[name]=float(np.sqrt(np.mean(err[:,lo:hi]**2)))
            multi={}
            for horizon in horizons:
                vals=[]
                for start in range(max(0,len(obs)-horizon+1)):
                    state=obs[start].copy()
                    for _ in range(horizon):
                        inp=torch.tensor(((state-xm)/xs)[None],dtype=torch.float32,device=device)
                        with torch.no_grad(): d=model(inp).cpu().numpy()[0]*ys+ym
                        state=state+d
                    vals.append(state-nxt[start+horizon-1])
                multi[str(horizon)]=float(np.sqrt(np.mean(np.asarray(vals)**2))) if vals else None
            ts=np.asarray(g["timestamps"],np.float64)
            reports.append({"episode_id":eid,"transitions":len(obs),
              "median_dt_seconds":float(np.median(np.diff(ts))) if len(ts)>1 else None,
              "one_step_state_delta_rmse":float(np.sqrt(np.mean(err**2))),
              "feature_group_rmse":groups,"open_loop_state_rmse_by_horizon":multi,"source_metadata":meta})
    if not all_err: raise ValueError("No physical_unitree_go2 episodes found")
    e=np.concatenate(all_err)
    report={"dataset":str(real_shard),"checkpoint":str(checkpoint),"feature_schema":"go2_shared_proprio_30_v1",
      "feature_dim":30,"episodes":reports,"transitions":len(e),
      "one_step_state_delta_rmse":float(np.sqrt(np.mean(e**2))),
      "one_step_state_delta_mae":float(np.mean(np.abs(e))),
      "claim_boundary":"Observed-trajectory state-only transfer diagnostic; not action-conditioned planning, real-world regret, closed-loop safety, or hardware deployment."}
    Path(output).parent.mkdir(parents=True,exist_ok=True); Path(output).write_text(json.dumps(report,indent=2))
    return report

def evaluate_sim(sim_shard,split_json,checkpoint,split_name,output,horizons=(1,5,10,25)):
    """Evaluate the same state-only checkpoint on held-out simulator episodes."""
    if Path(output).exists(): raise FileExistsError(f"Refusing to overwrite report: {output}")
    try:
        import torch
        from torch import nn
    except ImportError as exc: raise RuntimeError("Install go2-wm[model]") from exc
    p=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if p.get("model_type")!="state_only_mlp_30d" or p.get("action_conditioning") is not False:
        raise ValueError("Expected Phase 11 30-D state-only checkpoint")
    split=json.loads(Path(split_json).read_text())["splits"]
    if split_name not in split: raise ValueError(f"Unknown split {split_name!r}")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=nn.Sequential(nn.Linear(30,p["hidden"]),nn.SiLU(),nn.Linear(p["hidden"],p["hidden"]),nn.SiLU(),nn.Linear(p["hidden"],30)).to(device)
    model.load_state_dict(p["state_dict"]); model.eval()
    xm,xs,ym,ys=[np.asarray(p[k]) for k in ("x_mean","x_std","y_mean","y_std")]
    reports=[]; all_err=[]
    with h5py.File(sim_shard,"r") as h5:
        for eid in split[split_name]:
            g=h5["episodes"][eid]
            obs=np.asarray(g["obs"],np.float32); nxt=np.asarray(g["next_obs"],np.float32)
            x=torch.tensor((obs-xm)/xs,dtype=torch.float32,device=device)
            with torch.no_grad(): delta=model(x).cpu().numpy()*ys+ym
            err=delta-(nxt-obs); all_err.append(err); multi={}
            for horizon in horizons:
                vals=[]
                for start in range(max(0,len(obs)-horizon+1)):
                    state=obs[start].copy()
                    for _ in range(horizon):
                        inp=torch.tensor(((state-xm)/xs)[None],dtype=torch.float32,device=device)
                        with torch.no_grad(): d=model(inp).cpu().numpy()[0]*ys+ym
                        state=state+d
                    vals.append(state-nxt[start+horizon-1])
                multi[str(horizon)]=float(np.sqrt(np.mean(np.asarray(vals)**2))) if vals else None
            reports.append({"episode_id":eid,"transitions":len(obs),
                "one_step_state_delta_rmse":float(np.sqrt(np.mean(err**2))),
                "open_loop_state_rmse_by_horizon":multi})
    if not all_err: raise ValueError(f"No episodes found in split {split_name}")
    e=np.concatenate(all_err)
    report={"dataset":str(sim_shard),"split":split_name,"episodes":reports,
        "transitions":len(e),"one_step_state_delta_rmse":float(np.sqrt(np.mean(e**2))),
        "one_step_state_delta_mae":float(np.mean(np.abs(e))),
        "claim_boundary":"Held-out simulator benchmark for the state-only transfer baseline; not the action-conditioned planning result."}
    Path(output).parent.mkdir(parents=True,exist_ok=True); Path(output).write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare-sim"); a.add_argument("--shard",required=True); a.add_argument("--output",required=True)
    b=sub.add_parser("train-state"); b.add_argument("--shard",required=True); b.add_argument("--split",required=True); b.add_argument("--output",required=True); b.add_argument("--epochs",type=int,default=100); b.add_argument("--seed",type=int,default=2026)
    c=sub.add_parser("evaluate-real"); c.add_argument("--real-shard",required=True); c.add_argument("--checkpoint",required=True); c.add_argument("--output",default="outputs/phase11_real_transfer.json")
    d=sub.add_parser("evaluate-sim"); d.add_argument("--sim-shard",required=True); d.add_argument("--split",required=True); d.add_argument("--split-name",choices=["test_id","test_ood"],required=True); d.add_argument("--checkpoint",required=True); d.add_argument("--output",required=True)
    x=p.parse_args()
    if x.command=="prepare-sim": result=prepare_sim_shard(x.shard,x.output)
    elif x.command=="train-state": result=train_state_model(x.shard,x.split,x.output,epochs=x.epochs,seed=x.seed)
    elif x.command=="evaluate-sim": result=evaluate_sim(x.sim_shard,x.split,x.checkpoint,x.split_name,x.output)
    else: result=evaluate_real(x.real_shard,x.checkpoint,x.output)
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
