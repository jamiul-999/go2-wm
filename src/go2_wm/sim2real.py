"""Observed-trajectory open-loop transfer evaluation for Phase 11."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .data import load_episodes
from .planning import WorldModelPredictor

def evaluate_real(shard,checkpoint,kind,output):
    model=WorldModelPredictor(kind,checkpoint); errors=[]; reward_errors=[]; episodes=[]
    for eid,rec,meta in load_episodes(shard):
        if meta.get("data_domain")!="physical_unitree_go2": continue
        if rec["obs"].shape[1]!=model.obs_dim or rec["actions"].shape[1]!=3: raise ValueError("Real data dimensions/action convention do not match model")
        obs=np.asarray(rec["obs"],np.float32); act=np.asarray(rec["actions"],np.float32); nxt=np.asarray(rec["next_obs"],np.float32)
        per=[]
        for t in range(len(obs)):
            delta,rhat,_=model.predict(obs[t],act[t]); e=delta[0]-(nxt[t]-obs[t]); per.append(e); errors.append(e)
            if meta.get("reward_observed",False): reward_errors.append(float(rhat[0]-rec["rewards"][t]))
        episodes.append({"episode_id":eid,"transitions":len(obs),"reward_observed":bool(meta.get("reward_observed",False)),
                         "state_delta_rmse":float(np.sqrt(np.mean(np.asarray(per)**2)))})
    if not errors: raise ValueError("No physical_unitree_go2 episodes found")
    E=np.asarray(errors)
    report={"dataset":str(shard),"model":kind,"episodes":episodes,"transitions":len(E),
        "one_step_state_delta_rmse":float(np.sqrt(np.mean(E**2))),
        "one_step_state_delta_mae":float(np.mean(np.abs(E))),
        "reward_rmse":float(np.sqrt(np.mean(np.square(reward_errors)))) if reward_errors else None,
        "claim_boundary":"Observed-trajectory open-loop prediction transfer only. No real counterfactual regret, closed-loop safety, or hardware intervention is measured."}
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)); return report

def main():
    p=argparse.ArgumentParser(); p.add_argument("--real-shard",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--model",choices=["mlp","ensemble","jepa"],required=True); p.add_argument("--output",default="outputs/phase11_real_transfer.json")
    a=p.parse_args(); print(json.dumps(evaluate_real(a.real_shard,a.checkpoint,a.model,a.output),indent=2))
if __name__=="__main__": main()
