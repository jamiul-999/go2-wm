"""Run actual receding-horizon CEM or risk-aware CEM episodes in Go2 MuJoCo."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .cem import run_closed_loop_cem, run_closed_loop_risk_aware_cem
from .collect_cli import profile_overrides
from .mjlab_adapter import PINNED_UNITREE_COMMIT, PinnedGo2MjlabAdapter
from .planning import WorldModelPredictor

def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def _json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["mlp","ensemble","jepa"],required=True)
    p.add_argument("--world-model",type=Path,required=True)
    p.add_argument("--controller-checkpoint",type=Path,required=True)
    p.add_argument("--planner",choices=["standard","risk_aware"],default="standard")
    p.add_argument("--risk-checkpoint",type=Path,default=None)
    p.add_argument("--profile",choices=["nominal","train_randomized","ood_low_friction","ood_com_shift"],default="nominal")
    p.add_argument("--simulator-root",type=Path,default=Path.cwd())
    p.add_argument("--task",default="Unitree-GO2-Flat")
    p.add_argument("--episodes",type=int,default=5)
    p.add_argument("--max-steps",type=int,default=500)
    p.add_argument("--horizon",type=int,default=10)
    p.add_argument("--population",type=int,default=128)
    p.add_argument("--elites",type=int,default=16)
    p.add_argument("--iterations",type=int,default=4)
    p.add_argument("--seed",type=int,default=31000)
    p.add_argument("--risk-threshold",type=float,default=None)
    p.add_argument("--uncertainty-penalty",type=float,default=1.0)
    p.add_argument("--device",default=None)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min(a.episodes,a.max_steps,a.horizon,a.population,a.elites,a.iterations)<1 or a.elites>=a.population:
        p.error("episodes/steps/horizon/iterations must be positive and 1 <= elites < population")
    if a.planner=="risk_aware" and a.risk_checkpoint is None:
        p.error("--risk-checkpoint is required for risk_aware planner")
    if a.planner=="standard" and a.risk_checkpoint is not None:
        p.error("--risk-checkpoint is only valid for risk_aware planner")
    out=a.output.expanduser().resolve()
    if out.exists():raise FileExistsError(f"Refusing to overwrite MPC report: {out}")
    model_path=a.world_model.expanduser().resolve()
    policy_path=a.controller_checkpoint.expanduser().resolve()
    risk_path=a.risk_checkpoint.expanduser().resolve() if a.risk_checkpoint else None
    for required in (model_path,policy_path):
        if not required.is_file():raise FileNotFoundError(required)
    if risk_path and not risk_path.is_file():raise FileNotFoundError(risk_path)
    predictor=WorldModelPredictor(a.model,model_path,device=a.device)
    overrides=profile_overrides(a.profile)
    episodes=[]
    for index in range(a.episodes):
        seed=a.seed+index
        adapter=PinnedGo2MjlabAdapter(
            checkpoint=policy_path,seed=seed,task=a.task,
            simulator_root=a.simulator_root,
            expected_simulator_commit=PINNED_UNITREE_COMMIT,
            domain_randomization_overrides=overrides,device=a.device,
        )
        try:
            if a.planner=="standard":
                result=run_closed_loop_cem(
                    predictor,adapter,max_steps=a.max_steps,horizon=a.horizon,
                    population_size=a.population,elite_count=a.elites,
                    iterations=a.iterations,seed=seed,
                )
            else:
                result=run_closed_loop_risk_aware_cem(
                    predictor,adapter,risk_path,max_steps=a.max_steps,
                    horizon=a.horizon,population_size=a.population,
                    elite_count=a.elites,iterations=a.iterations,seed=seed,
                    risk_threshold=a.risk_threshold,
                    uncertainty_penalty=a.uncertainty_penalty,
                )
            episodes.append({
                "episode_index":index,"seed":seed,"profile":a.profile,
                "domain_randomization_overrides":overrides,
                "adapter_metadata":adapter.metadata(),"result":result,
            })
        finally:
            adapter.close()
        print(f"Completed {index+1}/{a.episodes}: seed={seed}")
    payload={
        "planner":a.planner,"world_model_type":a.model,"world_model_path":str(model_path),
        "world_model_sha256":_sha256(model_path),"controller_checkpoint":str(policy_path),
        "controller_checkpoint_sha256":_sha256(policy_path),
        "risk_checkpoint":str(risk_path) if risk_path else None,
        "risk_checkpoint_sha256":_sha256(risk_path) if risk_path else None,
        "simulator_git_commit":PINNED_UNITREE_COMMIT,"task":a.task,"profile":a.profile,
        "episodes":episodes,"settings":{
            "episodes":a.episodes,"max_steps":a.max_steps,"horizon":a.horizon,
            "population":a.population,"elites":a.elites,"iterations":a.iterations,
            "seed":a.seed,"risk_threshold":a.risk_threshold,
            "uncertainty_penalty":a.uncertainty_penalty,
        },
        "scope_note":"Closed-loop simulator episodes are evaluated under the exact pinned Mjlab checkout. This run is not a physical-robot safety or sim-to-real validation.",
    }
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,default=_json_default))
    print(f"Saved: {out}")

if __name__=="__main__":
    main()
