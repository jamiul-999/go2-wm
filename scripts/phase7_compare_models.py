#!/usr/bin/env python3
"""Matched held-out comparison of deterministic MLP, Gaussian ensemble and JEPA."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import h5py,numpy as np
from go2_wm.dynamics import evaluate as eval_mlp
from go2_wm.ensemble import evaluate as eval_ensemble
from go2_wm.ensemble_eval import evaluate_multistep
from go2_wm.jepa import evaluate as eval_jepa
from go2_wm.planning import WorldModelPredictor

def latency(shard,split,kind,checkpoint,repeats=100):
    s=json.loads(Path(split).read_text()); ids=s["splits"].get("test_id",[])
    if not ids:return None
    with h5py.File(shard,"r") as f:
        g=f["episodes"][ids[0]]; o=np.asarray(g["obs"][:1],np.float32); a=np.asarray(g["actions"][:1],np.float32)
    model=WorldModelPredictor(kind,checkpoint); model.predict(o,a)
    t=time.perf_counter()
    for _ in range(repeats): model.predict(o,a)
    elapsed=time.perf_counter()-t
    return {"repeats":repeats,"seconds_per_transition":elapsed/repeats,"device":model.device}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--shard",required=True); p.add_argument("--split",required=True)
    p.add_argument("--mlp"); p.add_argument("--ensemble"); p.add_argument("--jepa")
    p.add_argument("--output",default="outputs/phase7_model_comparison.json"); a=p.parse_args()
    cps={k:v for k,v in {"mlp":a.mlp,"ensemble":a.ensemble,"jepa":a.jepa}.items() if v}
    if len(cps)<2:p.error("Provide at least two trained checkpoints")
    ev={"mlp":eval_mlp,"ensemble":eval_ensemble,"jepa":eval_jepa}; out={"protocol":"Common episode-level splits; one-step state/reward errors, ensemble calibration diagnostics, available multi-step rollout errors and inference latency.","models":{}}
    for kind,cp in cps.items():
        entry={"checkpoint":cp,"splits":{}}
        for split_name in ("test_id","test_ood"):
            try:
                r=ev[kind](a.shard,cp,split_name)
                if kind=="ensemble":r["multi_step"]=evaluate_multistep(a.shard,cp,a.split,split_name)["multi_step_rollout_rmse_by_horizon"]
                entry["splits"][split_name]=r
            except (KeyError,ValueError) as e:entry["splits"][split_name]={"not_evaluated":str(e)}
        entry["inference_latency"]=latency(a.shard,a.split,kind,cp)
        out["models"][kind]=entry
    q=Path(a.output);q.parent.mkdir(parents=True,exist_ok=True);q.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=="__main__":main()
