"""Action-conditioned model inference and finite-candidate MPC proposal generation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .dynamics import DynamicsMLP
from .ensemble import GaussianDynamicsMLP
from .jepa import Decoder, Encoder, Predictor


def validate_planning_checkpoint(kind, payload):
    """Fail closed unless a checkpoint matches the simulator-oracle planning contract."""
    if kind not in ("mlp", "ensemble", "jepa", "visual_jepa", "rgbd_jepa"):
        raise ValueError("kind must be mlp, ensemble, jepa, visual_jepa or rgbd_jepa")
    obs_dim = int(payload.get("obs_dim", -1))
    action_dim = int(payload.get("action_dim", -1))
    if obs_dim != 44:
        raise ValueError(
            f"Incompatible {kind} checkpoint: obs_dim={obs_dim}, expected 44. "
            "Phase 8 extracts actor observation indices [0:6] + [9:end]. "
            "Convert the saved rollout NPZ episodes to the 44-D planning schema; "
            "do not pass the 47-D full actor-observation checkpoint directly."
        )
    if action_dim != 3:
        raise ValueError(f"Incompatible {kind} checkpoint: action_dim={action_dim}, expected 3.")
    if kind in ("mlp", "ensemble"):
        input_dim = int(payload.get("input_dim", -1))
        target_dim = int(payload.get("target_dim", -1))
        if input_dim != obs_dim + action_dim:
            raise ValueError(f"Incompatible {kind} checkpoint: input_dim={input_dim}, expected {obs_dim + action_dim}.")
        if target_dim != obs_dim + 1:
            raise ValueError(
                f"Incompatible {kind} checkpoint: target_dim={target_dim}, expected {obs_dim + 1} "
                "(44 next-state deltas plus a separately predicted scalar reward). "
                "A state-only output cannot be used by this reward-based MPC scorer."
            )
        if payload.get("target_schema") not in (None, "state_delta_plus_scalar_reward"):
            raise ValueError(f"Unsupported target_schema={payload.get('target_schema')!r}.")
        for key, expected in (("x_mean", input_dim), ("x_std", input_dim),
                              ("y_mean", target_dim), ("y_std", target_dim)):
            if np.asarray(payload.get(key, [])).shape != (expected,):
                raise ValueError(f"Checkpoint {key} must have shape ({expected},).")
        if kind == "ensemble" and not payload.get("models"):
            raise ValueError("Ensemble checkpoint contains no member models.")
    elif kind == "visual_jepa":
        if payload.get("model_type") != "depth_action_conditioned_jepa":
            raise ValueError("visual_jepa requires a depth_action_conditioned_jepa checkpoint")
        for key, expected in (("obs_mean", obs_dim), ("obs_std", obs_dim),
                              ("action_mean", action_dim), ("action_std", action_dim)):
            if np.asarray(payload.get(key, [])).shape != (expected,):
                raise ValueError(f"Visual JEPA checkpoint {key} must have shape ({expected},).")
    elif kind == "rgbd_jepa":
        if payload.get("model_type") != "rgbd_action_conditioned_jepa":
            raise ValueError("rgbd_jepa requires an rgbd_action_conditioned_jepa checkpoint")
        for key, expected in (("obs_mean", obs_dim), ("obs_std", obs_dim),
                              ("action_mean", action_dim), ("action_std", action_dim)):
            if np.asarray(payload.get(key, [])).shape != (expected,):
                raise ValueError(f"RGB-D JEPA checkpoint {key} must have shape ({expected},).")
    else:
        for key in ("obs_mean", "obs_std"):
            if np.asarray(payload.get(key, [])).shape != (obs_dim,):
                raise ValueError(f"JEPA checkpoint {key} must have shape ({obs_dim},).")
        for key in ("action_mean", "action_std"):
            if np.asarray(payload.get(key, [])).shape != (action_dim,):
                raise ValueError(f"JEPA checkpoint {key} must have shape ({action_dim},).")
    return True


class WorldModelPredictor:
    def __init__(self,kind,checkpoint,device=None):
        self.kind=kind; self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.p=torch.load(checkpoint,map_location="cpu",weights_only=False)
        validate_planning_checkpoint(kind, self.p)
        if kind=="mlp":
            p=self.p; self.model=DynamicsMLP(p["input_dim"],p["target_dim"],p["hidden"]).to(self.device)
            self.model.load_state_dict(p["state_dict"]); self.model.eval()
        elif kind=="ensemble":
            p=self.p; self.models=[]
            for st in p["models"]:
                m=GaussianDynamicsMLP(p["input_dim"],p["target_dim"],p["hidden_dim"]).to(self.device)
                m.load_state_dict(st); m.eval(); self.models.append(m)
        elif kind=="jepa":
            p=self.p; self.encoder=Encoder(p["obs_dim"],p["latent_dim"]).to(self.device); self.encoder.load_state_dict(p["online_encoder"])
            self.predictor=Predictor(p["latent_dim"],p["action_dim"]).to(self.device); self.predictor.load_state_dict(p["predictor"])
            self.decoder=Decoder(p["latent_dim"],p["obs_dim"]).to(self.device); self.decoder.load_state_dict(p["decoder"])
            self.encoder.eval(); self.predictor.eval(); self.decoder.eval()
        elif kind in ("visual_jepa","rgbd_jepa"):
            from .visual_jepa import (
                ActionPredictor,
                DepthEncoder,
                FusionEncoder,
                RGBDEncoder,
                StateDecoder,
            )
            p=self.p; latent=int(p["latent_dim"])
            self.visual_encoder=(DepthEncoder(latent) if kind=="visual_jepa" else RGBDEncoder(latent)).to(self.device)
            self.fusion=FusionEncoder(p["obs_dim"],latent).to(self.device)
            self.predictor=ActionPredictor(
                latent,p["action_dim"],p.get("mc_dropout_probability",0.1)
            ).to(self.device)
            self.decoder=StateDecoder(latent,p["obs_dim"]).to(self.device)
            encoder_key="depth_encoder" if kind=="visual_jepa" else "rgbd_encoder"
            for key,module in ((encoder_key,self.visual_encoder),("fusion",self.fusion),
                               ("predictor",self.predictor),("decoder",self.decoder)):
                module.load_state_dict(p[key]); module.eval()
        else: raise ValueError("kind must be mlp, ensemble, jepa or visual_jepa")
        self.obs_dim=int(self.p["obs_dim"]); self.action_dim=int(self.p["action_dim"])

    @property
    def requires_visual_context(self):
        """Whether prediction requires an image-derived initial latent state."""
        return self.kind in ("visual_jepa", "rgbd_jepa")
    def encode_depth_batch(self,depth,valid=None):
        if self.kind!="visual_jepa": raise RuntimeError("encode_depth_batch requires depth-only visual_jepa")
        d=np.asarray(depth,dtype=np.float32)
        if d.ndim==4 and d.shape[-1]==1: d=d[...,0]
        if d.ndim!=3: raise ValueError("depth batch must be [B,H,W]")
        v=((d>0)&np.isfinite(d)).astype(np.float32) if valid is None else np.asarray(valid,dtype=np.float32)
        if v.ndim==4 and v.shape[-1]==1: v=v[...,0]
        if v.shape!=d.shape: raise ValueError("depth validity mask batch must match depth batch")
        with torch.no_grad():
            dt=torch.as_tensor(d,dtype=torch.float32,device=self.device)
            vt=torch.as_tensor(v,dtype=torch.float32,device=self.device)
            return self.visual_encoder(dt,vt).cpu().numpy()

    def encode_depth(self,depth,valid=None):
        if self.kind!="visual_jepa": raise RuntimeError("encode_depth requires depth-only visual_jepa")
        d=np.asarray(depth,dtype=np.float32)
        if d.ndim==3 and d.shape[-1]==1: d=d[...,0]
        if d.ndim!=2: raise ValueError("depth must be [H,W]")
        v=((d>0)&np.isfinite(d)).astype(np.float32) if valid is None else np.asarray(valid,dtype=np.float32)
        if v.ndim==3 and v.shape[-1]==1: v=v[...,0]
        if v.shape!=d.shape: raise ValueError("depth validity mask shape mismatch")
        with torch.no_grad():
            dt=torch.as_tensor(d[None],dtype=torch.float32,device=self.device)
            vt=torch.as_tensor(v[None],dtype=torch.float32,device=self.device)
            return self.visual_encoder(dt,vt).cpu().numpy()[0]
    def encode_rgbd_batch(self,rgb,depth,valid=None):
        if self.kind!="rgbd_jepa": raise RuntimeError("encode_rgbd_batch requires rgbd_jepa")
        from .visual_jepa import _rgb_tensor
        r=np.asarray(rgb); d=np.asarray(depth,dtype=np.float32)
        if r.ndim==4 and r.shape[-1]==3: pass
        elif r.ndim==4 and r.shape[1]==3: r=np.moveaxis(r,1,-1)
        else: raise ValueError("RGB batch must be [B,H,W,3] or [B,3,H,W]")
        if d.ndim==4 and d.shape[-1]==1: d=d[...,0]
        if d.ndim!=3 or len(r)!=len(d) or r.shape[1:3]!=d.shape[1:3]:
            raise ValueError("RGB and depth batch shapes do not align")
        v=((d>0)&np.isfinite(d)).astype(np.float32) if valid is None else np.asarray(valid,dtype=np.float32)
        if v.ndim==4 and v.shape[-1]==1: v=v[...,0]
        if v.shape!=d.shape: raise ValueError("Depth validity mask batch must match depth")
        rt=torch.as_tensor(np.stack([_rgb_tensor(x) for x in r]),dtype=torch.float32,device=self.device)
        dt=torch.as_tensor(d,dtype=torch.float32,device=self.device); vt=torch.as_tensor(v,dtype=torch.float32,device=self.device)
        with torch.no_grad(): return self.visual_encoder(rt,dt,vt).cpu().numpy()
    def encode_rgbd(self,rgb,depth,valid=None):
        r=np.asarray(rgb); d=np.asarray(depth)
        if r.ndim==3: r=r[None]
        if d.ndim==2: d=d[None]
        if valid is None: v=None
        else:
            v=np.asarray(valid)
            if v.ndim==3 and v.shape[-1]==1: v=v[...,0]
            if v.ndim==2: v=v[None]
        return self.encode_rgbd_batch(r,d,v)[0]
    def predict_with_hidden(self,obs,action,hidden):
        if self.kind not in ("visual_jepa","rgbd_jepa"):
            raise RuntimeError("predict_with_hidden requires visual_jepa or rgbd_jepa")
        o=np.asarray(obs,dtype=np.float32); a=np.asarray(action,dtype=np.float32); h=np.asarray(hidden,dtype=np.float32)
        if o.ndim==1:o=o[None,:]
        if a.ndim==1:a=a[None,:]
        if h.ndim==1:h=np.broadcast_to(h,(len(o),len(h))).copy()
        if o.shape!=(len(a),self.obs_dim) or a.shape[1]!=self.action_dim or h.shape[0]!=len(o):
            raise ValueError("visual JEPA batched inputs have incompatible shapes")
        p=self.p
        if h.shape!=(len(o),int(p["latent_dim"])):
            raise ValueError("visual JEPA hidden-state shape is invalid")
        samples=int(p.get("mc_dropout_samples",5))
        if samples<2:
            raise ValueError("visual JEPA MC-dropout requires at least two samples")
        with torch.no_grad():
            ot=torch.as_tensor((o-p["obs_mean"])/p["obs_std"],dtype=torch.float32,device=self.device)
            at=torch.as_tensor((a-p["action_mean"])/p["action_std"],dtype=torch.float32,device=self.device)
            ht=torch.as_tensor(h,dtype=torch.float32,device=self.device)
            z=self.fusion(ot,ht)
            delta_samples=[]; reward_samples=[]; latent_samples=[]
            obs_scale=torch.as_tensor(p["obs_std"],dtype=torch.float32,device=self.device)
            for _ in range(samples):
                out=self.predictor(z,at,mc_dropout=True)
                zn=out[:,:-1]
                delta_samples.append(self.decoder(z,zn)*obs_scale)
                reward_samples.append(out[:,-1])
                latent_samples.append(zn)
            delta_stack=torch.stack(delta_samples,dim=0)
            reward_stack=torch.stack(reward_samples,dim=0)
            latent_stack=torch.stack(latent_samples,dim=0)
            delta=delta_stack.mean(0).cpu().numpy()
            reward=reward_stack.mean(0).cpu().numpy()
            # MC-dropout epistemic proxy: normalized physical-state spread
            # plus reward spread. Calibration must be reported separately.
            norm_spread=(delta_stack/obs_scale).std(0,unbiased=False).mean(1)
            uncertainty=(norm_spread+reward_stack.std(0,unbiased=False)).cpu().numpy()
            next_hidden=latent_stack.mean(0).cpu().numpy()
        return delta,reward,uncertainty,next_hidden
    def predict(self,obs,action):
        if self.kind in ("visual_jepa","rgbd_jepa"):
            raise RuntimeError(f"{self.kind} requires image-derived hidden state; use predict_with_hidden")

        o=np.asarray(obs,dtype=np.float32); a=np.asarray(action,dtype=np.float32)
        if o.ndim==1:o=o[None,:]
        if a.ndim==1:a=a[None,:]
        if o.shape[0]!=a.shape[0] or o.shape[1]!=self.obs_dim or a.shape[1]!=self.action_dim:
            raise ValueError(f"Shape mismatch obs={o.shape}, action={a.shape}")
        p=self.p
        if self.kind=="jepa":
            with torch.no_grad():
                ot=torch.tensor((o-p["obs_mean"])/p["obs_std"],dtype=torch.float32,device=self.device)
                at=torch.tensor((a-p["action_mean"])/p["action_std"],dtype=torch.float32,device=self.device)
                z=self.encoder(ot); out=self.predictor(z,at); delta=self.decoder(z,out[:,:p["latent_dim"]]).cpu().numpy()*p["obs_std"]
                rew=out[:,p["latent_dim"]:].cpu().numpy().reshape(-1)
            return delta,rew,np.zeros(len(o),dtype=np.float32)
        x=np.concatenate((o,a),axis=1); xt=torch.tensor((x-p["x_mean"])/p["x_std"],dtype=torch.float32,device=self.device)
        with torch.no_grad():
            if self.kind=="mlp":
                y=self.model(xt).cpu().numpy()*p["y_std"]+p["y_mean"]
                if y.shape[1] != self.obs_dim + 1:
                    raise RuntimeError(f"MLP emitted {y.shape[1]} targets; expected {self.obs_dim + 1}.")
                return y[:,:self.obs_dim],y[:,-1],np.zeros(len(o),dtype=np.float32)
            means=[]; vars=[]
            for m in self.models:
                mu,lv=m(xt); means.append(mu.cpu().numpy()*p["y_std"]+p["y_mean"]); vars.append(np.exp(lv.cpu().numpy())*np.square(p["y_std"]))
        z=np.stack(means); v=np.stack(vars); mean=z.mean(0)
        predictive_variance=np.mean(v,axis=0)+z.var(0)
        calibration_scale=np.asarray(
            p.get("calibration_variance_scale",np.ones(mean.shape[1])),dtype=np.float32
        )
        if calibration_scale.shape!=(mean.shape[1],) or not np.isfinite(calibration_scale).all() or np.any(calibration_scale<=0):
            raise ValueError("Ensemble checkpoint has invalid calibration_variance_scale")
        uncertainty=np.mean(predictive_variance*calibration_scale[None,:],axis=1)
        if mean.shape[1] != self.obs_dim + 1:
            raise RuntimeError(f"Ensemble emitted {mean.shape[1]} targets; expected {self.obs_dim + 1}.")
        return mean[:,:self.obs_dim],mean[:,-1],uncertainty

def make_candidates(base,n=128,horizon=10,seed=2026):
    if n < 2:
        raise ValueError("At least two candidate sequences are required to measure a ranking margin.")
    if horizon < 1:
        raise ValueError("horizon must be at least one.")
    rng=np.random.default_rng(seed); bounds=np.array([[-.5,1.0],[-.5,.5],[-.5,.5]],np.float32)
    c=rng.uniform(bounds[:,0],bounds[:,1],size=(n,horizon,3)).astype(np.float32)
    if base is not None:
        c[0]=np.broadcast_to(np.asarray(base,np.float32),(horizon,3))
    return np.clip(c,bounds[:,0],bounds[:,1])

def score_candidates(predictor,obs,candidates):
    # Each candidate is rolled forward open-loop; all are evaluated from the same state.
    scores=[]; member_scores=[]
    for seq in candidates:
        state=np.asarray(obs,np.float32).copy(); total=0.; uncertainty=0.
        for a in seq:
            delta,reward,u=predictor.predict(state,a)
            state=state+delta[0]; total+=float(reward[0]); uncertainty+=float(u[0])
        scores.append(-total); member_scores.append({"predicted_return":total,"uncertainty_proxy":uncertainty/len(seq)})
    scores=np.asarray(scores)
    order=np.argsort(scores)
    margin=float(scores[order[1]]-scores[order[0]]) if len(scores)>1 else 0.
    return order,scores,member_scores,margin

def generate_candidate_population(
    predictor, obs, base_action, n_candidates=128, horizon=10, seed=2026,
    generator="cem", elite_count=None, iterations=4, initial_hidden=None,
):
    """Build the finite candidate set used by model selection and simulator oracle.

    CEM is the research default: candidates come from the final CEM population
    optimized under the world model. Uniform random candidates remain available
    as a diagnostic baseline. Oracle regret is always relative to this exact set.
    """
    if n_candidates < 2 or horizon < 1:
        raise ValueError("n_candidates must be >=2 and horizon must be positive")
    if generator == "uniform":
        candidates = make_candidates(base_action, n_candidates, horizon, seed)
        if bool(getattr(predictor, "requires_visual_context", False)):
            if initial_hidden is None: raise ValueError("visual world-model candidate generation requires initial_hidden")
            from .cem import _score_population
            order, scores, _, info, margin, _ = _score_population(
                predictor, obs, candidates, initial_hidden=initial_hidden
            )
        else:
            order, scores, info, margin = score_candidates(predictor, obs, candidates)
        return candidates, scores, info, order, margin, {
            "generator": "uniform", "iterations": 0, "elite_count": None
        }
    if generator != "cem":
        raise ValueError("generator must be 'cem' or 'uniform'")
    from .cem import cem_optimize

    elites = int(elite_count if elite_count is not None else max(1, n_candidates // 4))
    if not 1 <= elites < n_candidates:
        raise ValueError("elite_count must be in [1, n_candidates)")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    initial_mean = np.broadcast_to(
        np.asarray(base_action, dtype=np.float32), (horizon, predictor.action_dim)
    ).copy()
    plan = cem_optimize(
        predictor, obs, horizon=horizon, population_size=n_candidates,
        elite_count=elites, iterations=iterations, seed=seed,
        initial_mean=initial_mean, initial_hidden=initial_hidden,
    )
    candidates = np.asarray(plan["final_population_sequences"], dtype=np.float32)
    scores = np.asarray(plan["final_population_scores"], dtype=np.float32)
    info = plan["final_population_info"]
    order = np.argsort(scores, kind="stable")
    margin = float(scores[order[1]] - scores[order[0]])
    return candidates, scores, info, order, margin, {
        "generator": "cem", "iterations": int(iterations),
        "elite_count": elites, "seed": int(seed),
        "objective": "predicted cumulative reward cost; uncertainty_penalty=0",
    }


def score_common_candidates(predictors, observations, candidate_sequences,
                            initial_hidden_by_model=None):
    """Score identical states and candidate arrays with each supplied model.

    This is separate from model-specific CEM: callers must generate/freeze the
    common panel before invoking any predictor.
    """
    from .cem import _score_population
    candidates=np.asarray(candidate_sequences,dtype=np.float32)
    if candidates.ndim!=3 or candidates.shape[0]<2 or not np.isfinite(candidates).all():
        raise ValueError("candidate_sequences must be finite [candidates,horizon,action_dim]")
    hidden_map=initial_hidden_by_model or {}
    results={}
    for name,predictor in predictors.items():
        obs=np.asarray(observations[name] if isinstance(observations,dict) else observations,
                       dtype=np.float32)
        if candidates.shape[2]!=int(predictor.action_dim):
            raise ValueError(f"{name}: common candidate action dimension mismatch")
        order,scores,_objective,info,margin,_=_score_population(
            predictor,obs,candidates,initial_hidden=hidden_map.get(name))
        results[name]={"candidate_sequences":candidates.copy(),"predicted_costs":scores,
                       "selected_index":int(order[0]),"ranking":order,
                       "ranking_margin":margin,"candidate_info":info,
                       "finite_candidate_predicted_minimum":float(np.min(scores))}
    return results


def generate_decisions(
    shard, checkpoint, kind, output, split_file=None, split_name="test_id",
    n_candidates=128, horizon=10, stride=25, seed=2026,
    candidate_generator="cem", elite_count=None, iterations=4,
):
    out = Path(output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite decision file: {out}")
    if stride < 1:
        raise ValueError("stride must be positive")
    predictor = WorldModelPredictor(kind, checkpoint)
    if split_file:
        split = json.loads(Path(split_file).read_text())
        ids = split["splits"][split_name]
    else:
        with h5py.File(shard, "r") as f:
            ids = sorted(
                name for name, group in f["episodes"].items()
                if not name.startswith("_pending_")
                and str(group.attrs.get("commit_state", "complete")) == "complete"
            )
    rows = []
    with h5py.File(shard, "r") as f:
        for eid in ids:
            g = f["episodes"][eid]
            meta = json.loads(g.attrs.get("metadata_json", "{}"))
            obs = np.asarray(g["obs"], np.float32)
            actions = np.asarray(g["actions"], np.float32)
            if obs.ndim != 2 or obs.shape[1] != predictor.obs_dim:
                raise ValueError(f"{eid}: state dimension does not match predictor")
            if actions.shape != (len(obs), predictor.action_dim):
                raise ValueError(f"{eid}: action dimension does not match predictor")
            for t in range(0, len(obs), stride):
                decision_seed = int(seed + len(rows))
                initial_hidden = None
                visual_context_timestamp = None
                if kind in ("visual_jepa","rgbd_jepa"):
                    keys=("depth","depth_timestamps","observation_timestamps")
                    if kind=="rgbd_jepa": keys=keys+("rgb","rgb_timestamps")
                    for key in keys:
                        if key not in g: raise ValueError(f"{eid}: {kind} requires {key}")
                    source_time=float(g["observation_timestamps"][t])
                    frame_times=np.asarray(g["depth_timestamps"],dtype=np.float64)
                    frame_index=int(np.searchsorted(frame_times,source_time,side="right")-1)
                    if frame_index<0: raise ValueError(f"{eid}:{t}: no causal depth frame")
                    depth=np.asarray(g["depth"][frame_index],dtype=np.float32)
                    valid=np.asarray(g["depth_valid"][frame_index],dtype=np.float32) if "depth_valid" in g else None
                    if kind=="rgbd_jepa":
                        from .visual_jepa import _aligned_rgbd_indices
                        rgb_times=np.asarray(g["rgb_timestamps"],dtype=np.float64)
                        ri,di=_aligned_rgbd_indices(rgb_times,frame_times,[source_time],eid,
                            float(predictor.p.get("preprocessing",{}).get("sync_tolerance_seconds",.051)))
                        depth=np.asarray(g["depth"][int(di[0])],dtype=np.float32)
                        valid=np.asarray(g["depth_valid"][int(di[0])],dtype=np.float32) if "depth_valid" in g else None
                        rgb=np.asarray(g["rgb"][int(ri[0])])
                        initial_hidden=predictor.encode_rgbd(rgb,depth,valid)
                        visual_context_timestamp={"rgb":float(rgb_times[ri[0]]),"depth":float(frame_times[di[0]])}
                    else:
                        initial_hidden=predictor.encode_depth(depth,valid)
                        visual_context_timestamp=float(frame_times[frame_index])
                candidates, scores, info, order, margin, generation = (
                    generate_candidate_population(
                        predictor, obs[t], actions[t], n_candidates, horizon,
                        decision_seed, candidate_generator, elite_count, iterations,
                        initial_hidden=initial_hidden,
                    )
                )
                # Predictions/uncertainty are pre-decision features. No oracle
                # outcomes are passed to candidate generation or scoring.
                model_payload = predictor.p
                obs_scale = (
                    model_payload["obs_std"] if kind in ("jepa","visual_jepa","rgbd_jepa")
                    else model_payload["x_std"][:predictor.obs_dim]
                )
                decision = {
                    "decision_id": f"{eid}:{t}",
                    "episode_id": eid,
                    "timestep": t,
                    "obs": obs[t].tolist(),
                    "candidate_sequences": candidates.tolist(),
                    "candidate_scores": scores.tolist(),
                    "candidate_info": info,
                    "selected_candidate": int(order[0]),
                    "best_predicted_cost": float(scores[order[0]]),
                    "second_best_predicted_cost": float(scores[order[1]]),
                    "predicted_margin": float(margin),
                    "candidate_generation": generation,
                    "visual_context_timestamp": visual_context_timestamp,
                    "source_metadata": meta,
                    "model_type": kind,
                    "oracle_context": {
                        "seed": meta.get("seed"),
                        "task": meta.get("task"),
                        "simulator_git_commit": meta.get("simulator_git_commit"),
                        "controller_checkpoint": meta.get("controller_checkpoint") or meta.get("checkpoint"),
                        "checkpoint_sha256": meta.get("checkpoint_sha256"),
                        "collection_spec_fingerprint": meta.get("collection_spec_fingerprint"),
                        "domain_randomization_overrides": meta.get("domain_randomization_overrides", {}),
                        "domain_randomization_realized": meta.get("domain_randomization_realized", {}),
                        "camera": meta.get("camera", {}),
                        "package_versions": meta.get("package_versions", {}),
                        "planner_sensor_corruption": meta.get("planner_sensor_corruption", {}),
                        "rough_terrain": bool(meta.get("rough_terrain", False)),
                        "push_disturbance": bool(meta.get("push_disturbance", False)),
                        "replay_prefix_commands": actions[:t].tolist(),
                        "initial_model_observation": obs[t].tolist(),
                        "initial_obs_scale": np.asarray(obs_scale).tolist(),
                        "control_dt_seconds": meta.get("control_dt_seconds"),
                    },
                }
                canonical = json.dumps(decision, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False)
                decision["decision_fingerprint"] = hashlib.sha256(
                    canonical.encode("utf-8")
                ).hexdigest()
                rows.append(decision)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row) + "\n")
    return {
        "output": str(out), "decisions": len(rows),
        "candidate_count": n_candidates, "horizon": horizon,
        "candidate_generator": candidate_generator,
    }

def main_generate():
    p=argparse.ArgumentParser()
    p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--model",choices=["mlp","ensemble","jepa","visual_jepa","rgbd_jepa"],required=True)
    p.add_argument("--output",required=True); p.add_argument("--split")
    p.add_argument("--split-name",default="test_id")
    p.add_argument("--candidates",type=int,default=128)
    p.add_argument("--horizon",type=int,default=10)
    p.add_argument("--stride",type=int,default=25)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--candidate-generator",choices=["cem","uniform"],default="cem")
    p.add_argument("--elites",type=int,default=None)
    p.add_argument("--iterations",type=int,default=4)
    a=p.parse_args()
    result=generate_decisions(
        a.shard,a.checkpoint,a.model,a.output,a.split,a.split_name,
        a.candidates,a.horizon,a.stride,a.seed,a.candidate_generator,
        a.elites,a.iterations,
    )
    print(json.dumps(result,indent=2))
def main_attach():
    p=argparse.ArgumentParser()
    p.add_argument("--decisions",required=True); p.add_argument("--oracle",required=True); p.add_argument("--output",required=True)
    p.add_argument("--allow-partial",action="store_true",
                   help="Explicitly allow missing oracle rows; complete labels are required by default.")
    a=p.parse_args()
    out=Path(a.output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite oracle-labeled decisions: {out}")
    decisions=[json.loads(line) for line in Path(a.decisions).read_text().splitlines() if line.strip()]
    oracle={}
    for line in Path(a.oracle).read_text().splitlines():
        if not line.strip(): continue
        row=json.loads(line); did=row["decision_id"]
        if did in oracle: raise ValueError(f"Duplicate oracle decision_id: {did}")
        oracle[did]=row
    decision_ids=[r["decision_id"] for r in decisions]
    if len(set(decision_ids)) != len(decision_ids):
        raise ValueError("Decision file contains duplicate decision_id values.")
    missing=sorted(set(decision_ids)-set(oracle))
    extra=sorted(set(oracle)-set(decision_ids))
    if extra:
        raise ValueError(f"Oracle file contains {len(extra)} IDs absent from decisions; first: {extra[:5]}")
    if missing and not a.allow_partial:
        raise ValueError(
            f"Oracle coverage incomplete: {len(missing)}/{len(decisions)} decisions are unlabeled. "
            "Complete the oracle run or pass --allow-partial deliberately."
        )
    rows=[]
    for row in decisions:
        result=oracle.get(row["decision_id"])
        if result is not None:
            if (not row.get("decision_fingerprint")
                    or result.get("decision_fingerprint")!=row["decision_fingerprint"]):
                raise ValueError(f"Oracle fingerprint mismatch for {row['decision_id']}")
            costs=np.asarray(result.get("candidate_costs"),dtype=np.float64)
            candidates=np.asarray(row.get("candidate_sequences"),dtype=np.float64)
            if (candidates.ndim!=3 or costs.shape!=(len(candidates),)
                    or not np.isfinite(costs).all() or not np.isfinite(candidates).all()):
                raise ValueError(f"Malformed finite-candidate oracle record for {row['decision_id']}")
            row["oracle"]=result; rows.append(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as stream:
        stream.write("".join(json.dumps(row)+"\n" for row in rows))
    print(json.dumps({"output":str(out),"labeled_decisions":len(rows),
                      "missing_decisions":len(missing),"complete":not missing},indent=2))

