"""Depth-conditioned action JEPA with causal asynchronous frame alignment."""
from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .splits import validate_manifest


class DepthEncoder(nn.Module):
    def __init__(self, latent=128):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(2,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,32,3,2,1),nn.GroupNorm(8,32),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv2d(64,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),
            nn.Linear(256,256),nn.SiLU(),nn.Linear(256,latent))
    def forward(self,depth,valid):
        depth=torch.nan_to_num(depth,nan=0.,posinf=0.,neginf=0.).clamp(0.,5.)/5.
        valid=valid.to(depth.dtype).clamp(0.,1.)
        return self.net(torch.stack((depth,valid),dim=1))


class FusionEncoder(nn.Module):
    def __init__(self,obs_dim=44,latent=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(obs_dim+latent,256),nn.LayerNorm(256),nn.SiLU(),
                               nn.Linear(256,256),nn.SiLU(),nn.Linear(256,latent))
    def forward(self,obs,image_latent): return self.net(torch.cat((obs,image_latent),-1))


class ActionPredictor(nn.Module):
    """Action-conditioned latent dynamics with controllable MC-dropout inference."""
    def __init__(self,latent=128,action_dim=3,dropout_prob=0.1):
        super().__init__()
        if not 0.0 <= dropout_prob < 0.5:
            raise ValueError("dropout_prob must be in [0, 0.5)")
        self.dropout_prob=float(dropout_prob)
        self.fc1=nn.Linear(latent+action_dim,256)
        self.fc2=nn.Linear(256,256)
        self.fc3=nn.Linear(256,latent+1)

    def forward(self,z,a,mc_dropout=None):
        stochastic=self.training if mc_dropout is None else bool(mc_dropout)
        value=torch.nn.functional.silu(self.fc1(torch.cat((z,a),-1)))
        value=torch.nn.functional.dropout(value,p=self.dropout_prob,training=stochastic)
        value=torch.nn.functional.silu(self.fc2(value))
        value=torch.nn.functional.dropout(value,p=self.dropout_prob,training=stochastic)
        return self.fc3(value)


class StateDecoder(nn.Module):
    def __init__(self,latent=128,obs_dim=44):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*latent,256),nn.SiLU(),
                               nn.Linear(256,256),nn.SiLU(),nn.Linear(256,obs_dim))
    def forward(self,z,zn): return self.net(torch.cat((z,zn),-1))


def _image(a):
    a=np.asarray(a,dtype=np.float32)
    if a.ndim==4 and a.shape[-1]==1: a=a[...,0]
    if a.ndim!=3: raise ValueError(f"Expected depth [frames,H,W], got {a.shape}")
    return a


def _frame_indices(frame_times,query_times,eid):
    ft=np.asarray(frame_times,dtype=np.float64).reshape(-1)
    qt=np.asarray(query_times,dtype=np.float64).reshape(-1)
    if not len(ft) or not np.isfinite(ft).all() or np.any(np.diff(ft)<=0):
        raise ValueError(f"{eid}: depth timestamps must be finite and strictly increasing")
    if not np.isfinite(qt).all(): raise ValueError(f"{eid}: observation timestamps are not finite")
    ix=np.searchsorted(ft,qt,side="right")-1
    if np.any(ix<0):
        raise ValueError(f"{eid}: missing causal depth frame at reset; timestamped reset capture is required")
    return ix.astype(np.int64)


def _rgb_image(value):
    """Return an RGB frame array as [frames,H,W,3] without changing pixels."""
    a=np.asarray(value)
    if a.ndim==5 and a.shape[-1]==1: a=a[...,0]
    if a.ndim!=4:
        raise ValueError(f"Expected RGB [frames,H,W,3], got {a.shape}")
    if a.shape[-1]==3: return a
    if a.shape[1]==3: return np.moveaxis(a,1,-1)
    raise ValueError(f"Expected RGB channels-last or channels-first, got {a.shape}")


def _aligned_rgbd_indices(rgb_times,depth_times,query_times,eid,sync_tolerance=0.051):
    """Pick latest causal frame from each camera and enforce their time skew."""
    ri=_frame_indices(rgb_times,query_times,eid+" RGB")
    di=_frame_indices(depth_times,query_times,eid+" depth")
    rt=np.asarray(rgb_times,dtype=np.float64).reshape(-1)[ri]
    dt=np.asarray(depth_times,dtype=np.float64).reshape(-1)[di]
    skew=np.abs(rt-dt)
    if np.any(skew>float(sync_tolerance)):
        bad=int(np.argmax(skew))
        raise ValueError(f"{eid}: causal RGB/depth frames exceed synchronization tolerance at sample {bad}")
    return ri,di


def _rgb_tensor(frame):
    """Shared RGB preprocessing: preserve geometry, map uint8/0..255 to 0..1."""
    a=np.asarray(frame)
    if a.ndim!=3: raise ValueError(f"RGB frame must be rank 3, got {a.shape}")
    if a.shape[-1]==3: a=np.moveaxis(a,-1,0)
    elif a.shape[0]!=3: raise ValueError(f"RGB frame must have 3 channels, got {a.shape}")
    a=a.astype(np.float32)
    if not np.isfinite(a).all(): raise ValueError("RGB frame contains NaN/Inf")
    if a.size and float(np.max(a))>1.0:
        if float(np.max(a))>255.0 or float(np.min(a))<0.0:
            raise ValueError("RGB values must be in [0,1] or [0,255]")
        a=a/255.0
    if a.size and float(np.min(a))<0.0: raise ValueError("RGB values must be non-negative")
    return a


class RGBEncoder(nn.Module):
    """Compact RGB encoder whose input is shared-preprocessed to [0,1]."""
    def __init__(self,latent=128):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(3,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,32,3,2,1),nn.GroupNorm(8,32),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv2d(64,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),
            nn.Linear(256,256),nn.SiLU(),nn.Linear(256,latent))
    def forward(self,rgb): return self.net(rgb.clamp(0.,1.))


class RGBDEncoder(nn.Module):
    """RGB plus metric-depth/validity encoder, preserving each modality path."""
    def __init__(self,latent=128):
        super().__init__()
        self.rgb=RGBEncoder(latent)
        self.depth=DepthEncoder(latent)
        self.fuse=nn.Sequential(nn.Linear(2*latent,latent),nn.LayerNorm(latent),nn.SiLU(),nn.Linear(latent,latent))
    def forward(self,rgb,depth,valid):
        if rgb.ndim!=4 or rgb.shape[1]!=3: raise ValueError("RGBDEncoder RGB must have shape [B,3,H,W]")
        if depth.ndim==4 and depth.shape[1]==1: depth=depth[:,0]
        if valid.ndim==4 and valid.shape[1]==1: valid=valid[:,0]
        if depth.shape!=valid.shape or depth.shape[0]!=rgb.shape[0] or depth.shape[-2:]!=rgb.shape[-2:]:
            raise ValueError("RGB, metric depth and validity mask must be spatially aligned")
        return self.fuse(torch.cat((self.rgb(rgb),self.depth(depth,valid)),dim=-1))


class VisualEpisodeDataset(Dataset):
    """Causally align HDF5 camera streams; read referenced frames lazily."""
    def __init__(self,shard,episode_ids,modality="depth",sync_tolerance=0.051):
        if modality not in ("depth","rgbd"):
            raise ValueError("modality must be depth or rgbd")
        self.modality=modality
        self.shard=str(shard); self.records=[]; self.offsets=[0]
        obs=[]; actions=[]; nxt=[]; rewards=[]
        with h5py.File(self.shard,"r") as h5:
            for eid in episode_ids:
                if eid not in h5["episodes"]: raise KeyError(f"Missing episode {eid}")
                g=h5["episodes"][eid]
                required=("obs","actions","next_obs","rewards","depth","depth_timestamps")
                if modality=="rgbd": required=required+("rgb","rgb_timestamps")
                missing=[k for k in required if k not in g]
                if missing:
                    if modality=="rgbd": raise ValueError(f"{eid}: RGB-D episode is missing {missing}")
                    continue
                o=np.asarray(g["obs"],np.float32); a=np.asarray(g["actions"],np.float32)
                n=np.asarray(g["next_obs"],np.float32); r=np.asarray(g["rewards"],np.float32).reshape(-1)
                depth=_image(g["depth"])
                valid=_image(g["depth_valid"]) if "depth_valid" in g else ((depth>0)&np.isfinite(depth)).astype(np.float32)
                if depth.shape!=valid.shape or len(depth)!=len(g["depth_timestamps"]):
                    raise ValueError(f"{eid}: depth frames, masks and timestamps do not align")
                if modality=="rgbd":
                    rgb=_rgb_image(g["rgb"])
                    if rgb.shape[1:3]!=depth.shape[1:3]: raise ValueError(f"{eid}: RGB and depth dimensions differ")
                    if len(rgb)!=len(g["rgb_timestamps"]): raise ValueError(f"{eid}: RGB frames and timestamps do not align")
                if o.ndim!=2 or o.shape[1]!=44 or n.shape!=o.shape or a.shape!=(len(o),3) or r.shape!=(len(o),):
                    raise ValueError(f"{eid}: expected aligned [N,44] observations, [N,3] actions and rewards")
                ot=np.asarray(g["observation_timestamps"] if "observation_timestamps" in g else g.get("sim_timestamps"),np.float64)
                nt=np.asarray(g["next_observation_timestamps"] if "next_observation_timestamps" in g else g.get("next_sim_timestamps"),np.float64)
                if ot.shape!=(len(o),) or nt.shape!=(len(o),): raise ValueError(f"{eid}: transition timestamps missing or misaligned")
                if modality=="depth":
                    i0=_frame_indices(g["depth_timestamps"],ot,eid)
                    i1=_frame_indices(g["depth_timestamps"],nt,eid)
                    camera=(i0,i1)
                else:
                    i0,d0=_aligned_rgbd_indices(g["rgb_timestamps"],g["depth_timestamps"],ot,eid,sync_tolerance)
                    i1,d1=_aligned_rgbd_indices(g["rgb_timestamps"],g["depth_timestamps"],nt,eid,sync_tolerance)
                    camera=(i0,d0,i1,d1)
                obs.append(o); actions.append(a); nxt.append(n); rewards.append(r)
                self.records.append((eid,len(o),camera,depth.shape[1],depth.shape[2]))
                self.offsets.append(self.offsets[-1]+len(o))
        if not self.records: raise ValueError("No episodes with depth plus aligned proprioception found")
        self.obs=np.concatenate(obs); self.actions=np.concatenate(actions)
        self.next_obs=np.concatenate(nxt); self.rewards=np.concatenate(rewards)
        self._h5=None
    def __len__(self): return int(self.offsets[-1])
    def _file(self):
        if self._h5 is None: self._h5=h5py.File(self.shard,"r")
        return self._h5
    def __getitem__(self,index):
        ep=bisect.bisect_right(self.offsets,index)-1
        eid,_,camera,_,_=self.records[ep]; local=index-self.offsets[ep]
        g=self._file()["episodes"][eid]
        if self.modality=="rgbd":
            ri0,di0,ri1,di1=camera
            r0=_rgb_tensor(g["rgb"][int(ri0[local])]); r1=_rgb_tensor(g["rgb"][int(ri1[local])])
            d0=np.asarray(g["depth"][int(di0[local])],np.float32)
            d1=np.asarray(g["depth"][int(di1[local])],np.float32)
            i0,i1=di0,di1
        else:
            i0,i1=camera
            d0=np.asarray(g["depth"][int(i0[local])],np.float32)
            d1=np.asarray(g["depth"][int(i1[local])],np.float32)
        if d0.ndim==3 and d0.shape[-1]==1: d0=d0[...,0]
        if d1.ndim==3 and d1.shape[-1]==1: d1=d1[...,0]
        if "depth_valid" in g:
            v0=np.asarray(g["depth_valid"][int(i0[local])],np.float32)
            v1=np.asarray(g["depth_valid"][int(i1[local])],np.float32)
            if v0.ndim==3: v0=v0[...,0]
            if v1.ndim==3: v1=v1[...,0]
        else:
            v0=((d0>0)&np.isfinite(d0)).astype(np.float32)
            v1=((d1>0)&np.isfinite(d1)).astype(np.float32)
        common=(self.obs[index],self.actions[index],self.next_obs[index],self.rewards[index])
        if self.modality=="depth": values=common+(d0,v0,d1,v1)
        else: values=common+(r0,d0,v0,r1,d1,v1)
        return tuple(torch.as_tensor(x,dtype=torch.float32) for x in values)
    def close(self):
        if self._h5 is not None: self._h5.close(); self._h5=None


def _predict(modules,ob,ac,dep,mask,obs_mean,obs_std,act_mean,act_std):
    visual=modules["depth_encoder"](dep,mask)
    z=modules["fusion"](ob,visual)
    out=modules["predictor"](z,ac)
    zn=out[:,:-1]; reward=out[:,-1]
    delta=modules["decoder"](z,zn)
    return z,zn,delta,reward


def train(shard,split_file,output,epochs=80,batch_size=128,latent=128,
          lr=3e-4,seed=2026,device=None,ema=.995,patience=12,workers=0):
    out=Path(output)
    if out.exists(): raise FileExistsError(f"Refusing to overwrite visual JEPA checkpoint: {out}")
    if min(epochs,batch_size,latent,patience)<1 or lr<=0 or not 0<ema<1:
        raise ValueError("Invalid training parameters")
    torch.manual_seed(seed); np.random.seed(seed)
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    split=json.loads(Path(split_file).read_text()); validate_manifest(split)
    tr=VisualEpisodeDataset(shard,split["splits"]["train"])
    va=VisualEpisodeDataset(shard,split["splits"]["validation"])
    try:
        om=tr.obs.mean(0).astype(np.float32); os=tr.obs.std(0).clip(1e-6).astype(np.float32)
        am=tr.actions.mean(0).astype(np.float32); ass=tr.actions.std(0).clip(1e-6).astype(np.float32)
        # Store the compact standardized arrays on the dataset to avoid normalizing every batch.
        tr.obs=(tr.obs-om)/os; tr.actions=(tr.actions-am)/ass; tr.next_obs=(tr.next_obs-om)/os
        va.obs=(va.obs-om)/os; va.actions=(va.actions-am)/ass; va.next_obs=(va.next_obs-om)/os
        loader=DataLoader(tr,batch_size=batch_size,shuffle=True,num_workers=workers,
                          pin_memory=str(device).startswith("cuda"),
                          generator=torch.Generator().manual_seed(seed))
        modules={
            "depth_encoder":DepthEncoder(latent).to(device),
            "fusion":FusionEncoder(44,latent).to(device),
            "predictor":ActionPredictor(latent,3).to(device),
            "decoder":StateDecoder(latent,44).to(device)}
        target={k:copy.deepcopy(modules[k]).to(device).eval() for k in ("depth_encoder","fusion")}
        optimizer=torch.optim.AdamW([p for m in modules.values() for p in m.parameters()],lr=lr)
        best=float("inf"); best_state=None; stale=0
        for epoch in range(epochs):
            for m in modules.values(): m.train()
            for batch in loader:
                ob,ac,nob,rew,dep,mask,ndep,nmask=[x.to(device,non_blocking=True) for x in batch]
                _,zn,delta,pred_reward=_predict(modules,ob,ac,dep,mask,om,os,am,ass)
                with torch.no_grad():
                    tv=target["depth_encoder"](ndep,nmask)
                    tz=target["fusion"](nob,tv)
                loss=(nn.functional.mse_loss(zn,tz)
                      +nn.functional.mse_loss(delta,nob-ob)
                      +nn.functional.mse_loss(pred_reward,rew.reshape(-1)))
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_([p for m in modules.values() for p in m.parameters()],10.)
                optimizer.step()
                with torch.no_grad():
                    for k,target_module in target.items():
                        for tp,op in zip(target_module.parameters(),modules[k].parameters()):
                            tp.mul_(ema).add_(op,alpha=1-ema)
            for m in modules.values(): m.eval()
            val_losses=[]
            with torch.no_grad():
                for batch in DataLoader(va,batch_size=batch_size,shuffle=False,num_workers=0):
                    ob,ac,nob,rew,dep,mask,ndep,nmask=[x.to(device) for x in batch]
                    _,zn,delta,pred_reward=_predict(modules,ob,ac,dep,mask,om,os,am,ass)
                    tv=target["depth_encoder"](ndep,nmask); tz=target["fusion"](nob,tv)
                    val_losses.append(float((nn.functional.mse_loss(zn,tz)
                        +nn.functional.mse_loss(delta,nob-ob)
                        +nn.functional.mse_loss(pred_reward,rew.reshape(-1))).cpu()))
            score=float(np.mean(val_losses))
            if score<best:
                best=score; stale=0
                best_state={k:{n:v.detach().cpu().clone() for n,v in m.state_dict().items()} for k,m in modules.items()}
            else:
                stale+=1
                if stale>=patience: break
        if best_state is None: raise RuntimeError("Visual JEPA training did not produce a checkpoint")
        payload={"format_version":1,"model_type":"depth_action_conditioned_jepa",
            "obs_dim":44,"action_dim":3,"latent_dim":latent,"obs_mean":om,"obs_std":os,
            "action_mean":am,"action_std":ass,"depth_max_meters":5.0,
            "depth_encoder":best_state["depth_encoder"],"fusion":best_state["fusion"],
            "predictor":best_state["predictor"],"decoder":best_state["decoder"],
            "split_manifest":split,"train_episode_ids":[x[0] for x in tr.records],
            "validation_episode_ids":[x[0] for x in va.records],"seed":seed,"ema":ema,
            "best_validation_loss":best,
            "mc_dropout_samples":5,"mc_dropout_probability":0.1,
            "uncertainty_method":"MC-dropout standard deviation of normalized predicted state delta plus reward standard deviation",
            "camera_alignment":"latest depth frame with timestamp <= planner observation timestamp"}
        out.parent.mkdir(parents=True,exist_ok=True); torch.save(payload,out)
        return {"checkpoint":str(out),"best_validation_loss":best,"epochs_run":epoch+1,
            "device":str(device),"train_episodes":len(tr.records),"validation_episodes":len(va.records),
            "transitions":len(tr),"note":"Depth-conditioned action JEPA; latent prediction and physical-state probe, no future image pixel decoder."}
    finally:
        tr.close(); va.close()


def evaluate(shard,checkpoint,split_name="test_id",device=None,batch_size=128):
    p=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if p.get("model_type")!="depth_action_conditioned_jepa": raise ValueError("Not a depth JEPA checkpoint")
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds=VisualEpisodeDataset(shard,p["split_manifest"]["splits"][split_name])
    try:
        modules={"depth_encoder":DepthEncoder(p["latent_dim"]).to(device),
            "fusion":FusionEncoder(44,p["latent_dim"]).to(device),
            "predictor":ActionPredictor(p["latent_dim"],3,p.get("mc_dropout_probability",0.1)).to(device),
            "decoder":StateDecoder(p["latent_dim"],44).to(device)}
        for k,m in modules.items(): m.load_state_dict(p[k]); m.eval()
        errors=[]; reward_errors=[]; latent_errors=[]; cursor=0
        loader=DataLoader(ds,batch_size=batch_size,shuffle=False)
        with torch.no_grad():
            for batch in loader:
                ob,ac,nob,rew,dep,mask,ndep,nmask=[x.to(device) for x in batch]
                batch_stop=cursor+len(ob)
                ob=(ob-torch.as_tensor(p["obs_mean"],device=device))/torch.as_tensor(p["obs_std"],device=device)
                ac=(ac-torch.as_tensor(p["action_mean"],device=device))/torch.as_tensor(p["action_std"],device=device)
                nob=(nob-torch.as_tensor(p["obs_mean"],device=device))/torch.as_tensor(p["obs_std"],device=device)
                _,zn,delta,pred_reward=_predict(modules,ob,ac,dep,mask,None,None,None,None)
                target=modules["fusion"](nob,modules["depth_encoder"](ndep,nmask))
                predicted_delta=(delta*torch.as_tensor(p["obs_std"],device=device)).cpu().numpy()
                target_delta=ds.next_obs[cursor:batch_stop]-ds.obs[cursor:batch_stop]
                errors.append(predicted_delta-target_delta)
                reward_errors.append((pred_reward-rew.reshape(-1)).cpu().numpy())
                latent_errors.append((zn-target).pow(2).mean(1).cpu().numpy())
                cursor=batch_stop
        er=np.concatenate(errors); rr=np.concatenate(reward_errors); le=np.concatenate(latent_errors)
        return {"split":split_name,"episodes":len(ds.records),"transitions":len(ds),
            "state_delta_rmse":float(np.sqrt(np.mean(er**2))),
            "reward_rmse":float(np.sqrt(np.mean(rr**2))),
            "next_latent_mse":float(np.mean(le)),
            "camera_alignment":p["camera_alignment"],
            "note":"One-step held-out depth-conditioned evaluation; open-loop latent rollout not represented by these metrics."}
    finally: ds.close()


def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def _predict_rgbd(modules,ob,ac,rgb,depth,valid):
    z=modules["fusion"](ob,modules["rgbd_encoder"](rgb,depth,valid))
    out=modules["predictor"](z,ac)
    zn=out[:,:-1]
    return z,zn,modules["decoder"](z,zn),out[:,-1]


def _rgbd_modules(latent,obs_dim=44,action_dim=3,dropout=.1,device="cpu"):
    return {"rgbd_encoder":RGBDEncoder(latent).to(device),
            "fusion":FusionEncoder(obs_dim,latent).to(device),
            "predictor":ActionPredictor(latent,action_dim,dropout).to(device),
            "decoder":StateDecoder(latent,obs_dim).to(device)}


def train_rgbd(shard,split_file,output,epochs=80,batch_size=128,latent=128,
               lr=3e-4,seed=2026,device=None,ema=.995,patience=12,
               workers=0,sync_tolerance=.051):
    """Train RGB + metric-depth JEPA with online/EMA encoders and no pixel decoder."""
    out=Path(output)
    if out.exists(): raise FileExistsError(f"Refusing to overwrite RGB-D JEPA checkpoint: {out}")
    if min(epochs,batch_size,latent,patience)<1 or lr<=0 or not 0<ema<1:
        raise ValueError("Invalid training parameters")
    torch.manual_seed(seed); np.random.seed(seed)
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    split=json.loads(Path(split_file).read_text()); validate_manifest(split)
    tr=VisualEpisodeDataset(shard,split["splits"]["train"],"rgbd",sync_tolerance)
    va=VisualEpisodeDataset(shard,split["splits"]["validation"],"rgbd",sync_tolerance)
    try:
        om=tr.obs.mean(0).astype(np.float32); os=tr.obs.std(0).clip(1e-6).astype(np.float32)
        am=tr.actions.mean(0).astype(np.float32); ass=tr.actions.std(0).clip(1e-6).astype(np.float32)
        tr.obs=(tr.obs-om)/os; tr.actions=(tr.actions-am)/ass; tr.next_obs=(tr.next_obs-om)/os
        va.obs=(va.obs-om)/os; va.actions=(va.actions-am)/ass; va.next_obs=(va.next_obs-om)/os
        loader=DataLoader(tr,batch_size=batch_size,shuffle=True,num_workers=workers,
                          pin_memory=str(device).startswith("cuda"),generator=torch.Generator().manual_seed(seed))
        modules=_rgbd_modules(latent,device=device)
        target={k:copy.deepcopy(modules[k]).to(device).eval() for k in ("rgbd_encoder","fusion")}
        optimizer=torch.optim.AdamW([p for m in modules.values() for p in m.parameters()],lr=lr)
        best=float("inf"); best_state=None; stale=0
        for epoch in range(epochs):
            for m in modules.values(): m.train()
            for batch in loader:
                ob,ac,nob,rew,rgb,dep,mask,nrgb,ndep,nmask=[x.to(device,non_blocking=True) for x in batch]
                _,zn,delta,pred_reward=_predict_rgbd(modules,ob,ac,rgb,dep,mask)
                with torch.no_grad(): tz=target["fusion"](nob,target["rgbd_encoder"](nrgb,ndep,nmask))
                loss=(nn.functional.mse_loss(zn,tz)+nn.functional.mse_loss(delta,nob-ob)
                      +nn.functional.mse_loss(pred_reward,rew.reshape(-1)))
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_([p for m in modules.values() for p in m.parameters()],10.)
                optimizer.step()
                with torch.no_grad():
                    for k,target_module in target.items():
                        for tp,op in zip(target_module.parameters(),modules[k].parameters()):
                            tp.mul_(ema).add_(op,alpha=1-ema)
            for m in modules.values(): m.eval()
            vals=[]
            with torch.no_grad():
                for batch in DataLoader(va,batch_size=batch_size,shuffle=False,num_workers=0):
                    ob,ac,nob,rew,rgb,dep,mask,nrgb,ndep,nmask=[x.to(device) for x in batch]
                    _,zn,delta,pred_reward=_predict_rgbd(modules,ob,ac,rgb,dep,mask)
                    tz=target["fusion"](nob,target["rgbd_encoder"](nrgb,ndep,nmask))
                    vals.append(float((nn.functional.mse_loss(zn,tz)+nn.functional.mse_loss(delta,nob-ob)
                                       +nn.functional.mse_loss(pred_reward,rew.reshape(-1))).cpu()))
            score=float(np.mean(vals))
            if score<best:
                best=score; stale=0
                best_state={k:{n:v.detach().cpu().clone() for n,v in m.state_dict().items()} for k,m in modules.items()}
            else:
                stale+=1
                if stale>=patience: break
        if best_state is None: raise RuntimeError("RGB-D JEPA training did not produce a checkpoint")
        out.parent.mkdir(parents=True,exist_ok=True)
        payload={"format_version":2,"model_type":"rgbd_action_conditioned_jepa",
            "obs_dim":44,"action_dim":3,"latent_dim":latent,"obs_mean":om,"obs_std":os,
            "action_mean":am,"action_std":ass,"depth_max_meters":5.0,
            **best_state,"split_manifest":split,"train_episode_ids":[x[0] for x in tr.records],
            "validation_episode_ids":[x[0] for x in va.records],"seed":seed,"ema":ema,
            "best_validation_loss":best,"mc_dropout_samples":5,"mc_dropout_probability":.1,
            "input_sha256":{"simulation_shard":_sha256(shard),"split_manifest":_sha256(split_file)},
            "preprocessing":{"rgb":"HWC or CHW, uint8/0..255 scaled to 0..1; geometry retained",
                "depth":"metric meters, finite values clamped to [0,5] by DepthEncoder",
                "depth_valid":"explicit mask preferred; otherwise finite positive depth",
                "alignment":"latest RGB and depth frames with timestamps <= query; pair skew <= tolerance",
                "sync_tolerance_seconds":float(sync_tolerance)},
            "camera_metadata":_camera_metadata(shard,[x[0] for x in tr.records]+[x[0] for x in va.records]),
            "uncertainty_method":"MC-dropout spread proxy; not calibrated without held-out calibration",
            "rollout":"initial RGB-D latent only; subsequent latent states are model predicted"}
        torch.save(payload,out)
        return {"checkpoint":str(out),"best_validation_loss":best,"epochs_run":epoch+1,
                "device":str(device),"train_episodes":len(tr.records),"validation_episodes":len(va.records),
                "transitions":len(tr),"checkpoint_sha256":_sha256(out),"note":"RGB-D JEPA unit implementation; not an empirical result."}
    finally: tr.close(); va.close()


def _camera_metadata(shard,episode_ids):
    values={}
    with h5py.File(shard,"r") as h5:
        for eid in episode_ids:
            g=h5["episodes"][eid]
            raw=g.attrs.get("metadata_json","{}")
            try: meta=json.loads(raw)
            except (TypeError,ValueError): meta={"raw_metadata_json":str(raw)}
            camera=meta.get("camera_metadata",meta.get("camera",{}))
            values[eid]=camera
    return values


def load_rgbd_encoder(checkpoint,device="cpu"):
    p=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if p.get("model_type")!="rgbd_action_conditioned_jepa":
        raise ValueError("Not an RGB-D JEPA checkpoint")
    encoder=RGBDEncoder(int(p["latent_dim"])).to(device)
    encoder.load_state_dict(p["rgbd_encoder"]); encoder.eval()
    return p,encoder


def encode_rgbd_frames(checkpoint,rgb,depth,valid=None,device=None,batch_size=64):
    """Encode frames with training preprocessing; accepts [N,H,W,C] or [N,C,H,W]."""
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    p,encoder=load_rgbd_encoder(checkpoint,device)
    rg=_rgb_image(rgb); d=_image(depth)
    if len(rg)!=len(d) or rg.shape[1:3]!=d.shape[1:3]: raise ValueError("RGB-D frames do not align")
    if valid is None: v=((d>0)&np.isfinite(d)).astype(np.float32)
    else: v=_image(valid).astype(np.float32)
    if v.shape!=d.shape: raise ValueError("Depth validity mask shape mismatch")
    result=[]
    with torch.no_grad():
        for start in range(0,len(d),batch_size):
            stop=min(len(d),start+batch_size)
            rt=torch.as_tensor(np.stack([_rgb_tensor(x) for x in rg[start:stop]]),device=device)
            dt=torch.as_tensor(d[start:stop],dtype=torch.float32,device=device)
            vt=torch.as_tensor(v[start:stop],dtype=torch.float32,device=device)
            result.append(encoder(rt,dt,vt).cpu().numpy())
    return np.concatenate(result) if result else np.empty((0,int(p["latent_dim"])),np.float32)


def evaluate_rgbd(shard,checkpoint,split_name="test_id",device=None,batch_size=128,sync_tolerance=.051):
    p=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if p.get("model_type")!="rgbd_action_conditioned_jepa": raise ValueError("Not an RGB-D JEPA checkpoint")
    device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    ids=p["split_manifest"]["splits"][split_name]
    ds=VisualEpisodeDataset(shard,ids,"rgbd",sync_tolerance)
    try:
        modules=_rgbd_modules(p["latent_dim"],dropout=p.get("mc_dropout_probability",.1),device=device)
        for k,m in modules.items(): m.load_state_dict(p[k]); m.eval()
        errs=[]; rewards=[]; latents=[]; cursor=0
        with torch.no_grad():
            for batch in DataLoader(ds,batch_size=batch_size,shuffle=False):
                ob,ac,nob,rew,rgb,dep,mask,nrgb,ndep,nmask=[x.to(device) for x in batch]
                stop=cursor+len(ob)
                ob=(ob-torch.as_tensor(p["obs_mean"],device=device))/torch.as_tensor(p["obs_std"],device=device)
                ac=(ac-torch.as_tensor(p["action_mean"],device=device))/torch.as_tensor(p["action_std"],device=device)
                nob=(nob-torch.as_tensor(p["obs_mean"],device=device))/torch.as_tensor(p["obs_std"],device=device)
                _,zn,delta,rhat=_predict_rgbd(modules,ob,ac,rgb,dep,mask)
                target=modules["fusion"](nob,modules["rgbd_encoder"](nrgb,ndep,nmask))
                errs.append(delta.cpu().numpy()*p["obs_std"]-(ds.next_obs[cursor:stop]-ds.obs[cursor:stop]))
                rewards.append((rhat-rew.reshape(-1)).cpu().numpy())
                latents.append((zn-target).pow(2).mean(1).cpu().numpy()); cursor=stop
        e=np.concatenate(errs); r=np.concatenate(rewards); z=np.concatenate(latents)
        return {"split":split_name,"episode_ids":[x[0] for x in ds.records],"episodes":len(ds.records),
            "transitions":len(ds),"state_delta_rmse":float(np.sqrt(np.mean(e**2))),
            "reward_rmse":float(np.sqrt(np.mean(r**2))),"next_latent_mse":float(z.mean()),
            "checkpoint_sha256":_sha256(checkpoint),"input_shard_sha256":_sha256(shard),
            "preprocessing":p["preprocessing"],"claim_boundary":"Matched simulation evaluation; unit-tested only until run on a research shard."}
    finally: ds.close()


def train_rgbd_main():
    p=argparse.ArgumentParser(description="Train RGB-D action-conditioned JEPA")
    p.add_argument("--shard",required=True); p.add_argument("--split",required=True); p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,default=80); p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--latent",type=int,default=128); p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--sync-tolerance",type=float,default=.051); p.add_argument("--workers",type=int,default=0)
    p.add_argument("--report",default=None,help="New JSON report path; defaults to <checkpoint>.train.json")
    a=p.parse_args(); report=Path(a.report) if a.report else Path(str(a.output)+".train.json")
    if report.resolve()==Path(a.output).resolve():
        raise ValueError("Training report and checkpoint must use different paths")
    if report.exists(): raise FileExistsError(f"Refusing to overwrite training report: {report}")
    result=train_rgbd(a.shard,a.split,a.output,epochs=a.epochs,
        batch_size=a.batch_size,latent=a.latent,seed=a.seed,sync_tolerance=a.sync_tolerance,workers=a.workers)
    # The training summary already includes checkpoint hash and split counts.
    payload={**result,"checkpoint":str(a.output),"checkpoint_sha256":_sha256(a.output),
        "input_shard_sha256":_sha256(a.shard),"split_manifest_sha256":_sha256(a.split),
        "split_ids":json.loads(Path(a.split).read_text()).get("splits",{}),
        "preprocessing":torch.load(a.output,map_location="cpu",weights_only=False).get("preprocessing"),
        "status":"implemented; this report is a run record, not an experiment claim"}
    report.parent.mkdir(parents=True,exist_ok=True); report.write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))


def evaluate_rgbd_main():
    p=argparse.ArgumentParser(description="Matched RGB-D JEPA simulation evaluation")
    p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--split-name",default="test_id"); p.add_argument("--output",required=True)
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise FileExistsError(f"Refusing to overwrite report: {out}")
    result=evaluate_rgbd(a.shard,a.checkpoint,a.split_name); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))


def train_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard",required=True); p.add_argument("--split",required=True); p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,default=80); p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--latent",type=int,default=128); p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--workers",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(train(a.shard,a.split,a.output,epochs=a.epochs,batch_size=a.batch_size,
        latent=a.latent,seed=a.seed,workers=a.workers),indent=2))


def evaluate_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--split-name",default="test_id"); p.add_argument("--output",required=True)
    a=p.parse_args(); out=Path(a.output)
    if out.exists(): raise FileExistsError(f"Refusing to overwrite evaluation file: {out}")
    result=evaluate(a.shard,a.checkpoint,a.split_name)
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__": train_main()

