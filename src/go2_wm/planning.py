"""Action-conditioned model inference and finite-candidate MPC proposal generation."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch
from torch import nn
import h5py
from .dynamics import DynamicsMLP
from .ensemble import GaussianDynamicsMLP
from .jepa import Encoder,Predictor,Decoder

class WorldModelPredictor:
    def __init__(self,kind,checkpoint,device=None):
        self.kind=kind; self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.p=torch.load(checkpoint,map_location="cpu",weights_only=False)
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
        else: raise ValueError("kind must be mlp, ensemble or jepa")
        self.obs_dim=int(self.p["obs_dim"]); self.action_dim=3
    def predict(self,obs,action):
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
                return y[:,:self.obs_dim],y[:,-1],np.zeros(len(o),dtype=np.float32)
            means=[]; vars=[]
            for m in self.models:
                mu,lv=m(xt); means.append(mu.cpu().numpy()*p["y_std"]+p["y_mean"]); vars.append(np.exp(lv.cpu().numpy())*np.square(p["y_std"]))
        z=np.stack(means); v=np.stack(vars); mean=z.mean(0); uncertainty=np.mean(v,axis=(0,2))+np.mean(z.var(0),axis=1)
        return mean[:,:self.obs_dim],mean[:,-1],uncertainty

def make_candidates(base,n=128,horizon=10,seed=2026):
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

def generate_decisions(shard,checkpoint,kind,output,split_file=None,split_name="test_id",n_candidates=128,horizon=10,stride=25,seed=2026):
    predictor=WorldModelPredictor(kind,checkpoint)
    if split_file:
        split=json.loads(Path(split_file).read_text()); ids=split["splits"][split_name]
    else:
        with h5py.File(shard,"r") as f: ids=sorted(f["episodes"].keys())
    rows=[]
    with h5py.File(shard,"r") as f:
        for eid in ids:
            g=f["episodes"][eid]; meta=json.loads(g.attrs.get("metadata_json","{}"))
            obs=np.asarray(g["obs"],np.float32); actions=np.asarray(g["actions"],np.float32)
            for t in range(0,len(obs),stride):
                c=make_candidates(actions[t],n_candidates,horizon,seed+len(rows))
                order,scores,info,margin=score_candidates(predictor,obs[t],c)
                # Predictions/uncertainty are pre-decision features. No oracle outcomes enter here.
                # Phase 8 needs the exact deterministic prefix and provenance to
                # reconstruct this decision state in the simulator. These are replay
                # inputs, not learned risk features.
                model_payload=predictor.p
                obs_scale=(model_payload["obs_std"] if kind=="jepa" else model_payload["x_std"][:predictor.obs_dim])
                decision={"decision_id":f"{eid}:{t}","episode_id":eid,"timestep":t,"obs":obs[t].tolist(),
                    "candidate_sequences":c.tolist(),"candidate_scores":scores.tolist(),"candidate_info":info,
                    "selected_candidate":int(order[0]),"best_predicted_cost":float(scores[order[0]]),
                    "second_best_predicted_cost":float(scores[order[1]]) if len(order)>1 else None,
                    "predicted_margin":margin,"source_metadata":meta,"model_type":kind,
                    "oracle_context":{"seed":meta.get("seed"),"task":meta.get("task"),
                        "simulator_git_commit":meta.get("simulator_git_commit"),
                        "controller_checkpoint":meta.get("controller_checkpoint") or meta.get("checkpoint"),
                        "checkpoint_sha256":meta.get("checkpoint_sha256"),
                        "domain_randomization_overrides":meta.get("domain_randomization_overrides",{}),
                        "replay_prefix_commands":actions[:t].tolist(),
                        "initial_model_observation":obs[t].tolist(),
                        "initial_obs_scale":np.asarray(obs_scale).tolist(),
                        "control_dt_seconds":meta.get("control_dt_seconds")}}
                rows.append(decision)
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w") as fp:
        for r in rows: fp.write(json.dumps(r)+"\n")
    return {"output":str(out),"decisions":len(rows),"candidate_count":n_candidates,"horizon":horizon}

def main_generate():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--model",choices=["mlp","ensemble","jepa"],required=True); p.add_argument("--output",required=True)
    p.add_argument("--split"); p.add_argument("--split-name",default="test_id"); p.add_argument("--candidates",type=int,default=128)
    p.add_argument("--horizon",type=int,default=10); p.add_argument("--stride",type=int,default=25); p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args(); print(json.dumps(generate_decisions(a.shard,a.checkpoint,a.model,a.output,a.split,a.split_name,a.candidates,a.horizon,a.stride,a.seed),indent=2))
def main_attach():
    p=argparse.ArgumentParser(); p.add_argument("--decisions",required=True); p.add_argument("--oracle",required=True); p.add_argument("--output",required=True)
    a=p.parse_args(); oracle={}
    with open(a.oracle) as f:
        for line in f:
            if line.strip():
                r=json.loads(line); oracle[r["decision_id"]]=r
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); n=0
    with open(a.decisions) as src,out.open("w") as dst:
        for line in src:
            r=json.loads(line); q=oracle.get(r["decision_id"])
            if q is not None: r["oracle"]=q; dst.write(json.dumps(r)+"\n"); n+=1
    print(json.dumps({"output":str(out),"labeled_decisions":n},indent=2))
