"""Run resumable receding-horizon CEM or risk-aware CEM episodes in Go2 MuJoCo."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .cem import run_closed_loop_cem, run_closed_loop_risk_aware_cem
from .collect_cli import (
    profile_overrides,
    push_profile_enabled,
    sensor_profile_overrides,
    terrain_profile_enabled,
)
from .mjlab_adapter import PINNED_UNITREE_COMMIT, PinnedGo2MjlabAdapter
from .planning import WorldModelPredictor


def _sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()

def _json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["mlp","ensemble","jepa","visual_jepa","rgbd_jepa"],required=True)
    p.add_argument("--world-model",type=Path,required=True)
    p.add_argument("--controller-checkpoint",type=Path,required=True)
    p.add_argument("--planner",choices=["standard","risk_aware"],default="standard")
    p.add_argument("--risk-checkpoint",type=Path,default=None)
    p.add_argument("--profile",choices=["nominal","train_randomized","ood_low_friction","ood_com_shift","ood_mass_scale","ood_actuator_shift","ood_sensor_noise","ood_observation_delay","ood_joint_position_dropout","ood_rough_terrain","ood_push_disturbance"],default="nominal")
    p.add_argument("--simulator-root",type=Path,default=Path.cwd())
    p.add_argument("--task",default="Unitree-GO2-Flat")
    p.add_argument("--episodes",type=int,default=5);p.add_argument("--max-steps",type=int,default=500)
    p.add_argument("--horizon",type=int,default=10);p.add_argument("--population",type=int,default=128)
    p.add_argument("--elites",type=int,default=16);p.add_argument("--iterations",type=int,default=4)
    p.add_argument("--seed",type=int,default=31000);p.add_argument("--risk-threshold",type=float,default=None)
    p.add_argument("--uncertainty-penalty",type=float,default=1.0)
    p.add_argument("--device",default=None);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min(a.episodes,a.max_steps,a.horizon,a.population,a.elites,a.iterations)<1 or a.elites>=a.population:
        p.error("episodes/steps/horizon/iterations must be positive and 1 <= elites < population")
    if a.planner=="risk_aware" and a.risk_checkpoint is None:p.error("--risk-checkpoint is required for risk_aware planner")
    if a.planner=="standard" and a.risk_checkpoint is not None:p.error("--risk-checkpoint is only valid for risk_aware planner")
    out=a.output.expanduser().resolve()
    if out.exists():raise FileExistsError(f"Refusing to overwrite MPC report: {out}")
    model_path=a.world_model.expanduser().resolve();policy_path=a.controller_checkpoint.expanduser().resolve()
    risk_path=a.risk_checkpoint.expanduser().resolve() if a.risk_checkpoint else None
    for required in (model_path,policy_path):
        if not required.is_file():raise FileNotFoundError(required)
    if risk_path and not risk_path.is_file():raise FileNotFoundError(risk_path)
    model_hash=_sha256(model_path);policy_hash=_sha256(policy_path)
    risk_hash=_sha256(risk_path) if risk_path else None
    settings={"episodes":a.episodes,"max_steps":a.max_steps,"horizon":a.horizon,
        "population":a.population,"elites":a.elites,"iterations":a.iterations,
        "seed":a.seed,"risk_threshold":a.risk_threshold,"uncertainty_penalty":a.uncertainty_penalty}
    run_identity={"planner":a.planner,"model":a.model,"model_sha256":model_hash,
        "controller_sha256":policy_hash,"risk_sha256":risk_hash,"profile":a.profile,
        "task":a.task,"settings":settings,"simulator_commit":PINNED_UNITREE_COMMIT}
    fingerprint=hashlib.sha256(json.dumps(run_identity,sort_keys=True).encode()).hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    episode_log=out.with_suffix(out.suffix+".episodes.jsonl")
    completed={}
    if episode_log.exists():
        for line_number,line in enumerate(episode_log.read_text().splitlines(),1):
            if not line.strip():continue
            row=json.loads(line)
            seed=int(row["seed"])
            if seed in completed:raise ValueError(f"Duplicate episode seed in MPC log: {seed}")
            if row.get("run_fingerprint")!=fingerprint:
                raise ValueError(f"MPC episode log line {line_number} belongs to a different run configuration")
            completed[seed]=row
    predictor=WorldModelPredictor(a.model,model_path,device=a.device)
    overrides=profile_overrides(a.profile)
    with episode_log.open("a",encoding="utf-8") as log:
        for index in range(a.episodes):
            seed=a.seed+index
            if seed in completed:
                print(f"Skipping already logged MPC episode seed={seed}")
                continue
            adapter=PinnedGo2MjlabAdapter(
                checkpoint=policy_path,seed=seed,task=a.task,
                simulator_root=a.simulator_root,
                expected_simulator_commit=PINNED_UNITREE_COMMIT,
                domain_randomization_overrides=overrides,device=a.device,
                **sensor_profile_overrides(a.profile),
                camera_depth=(a.model in ("visual_jepa","rgbd_jepa")),
                camera_rgb=(a.model=="rgbd_jepa"),
                camera_width=64, camera_height=64, camera_interval=5,
                rough_terrain=terrain_profile_enabled(a.profile),
                push_disturbance=push_profile_enabled(a.profile))
            try:
                if a.planner=="standard":
                    result=run_closed_loop_cem(predictor,adapter,max_steps=a.max_steps,
                        horizon=a.horizon,population_size=a.population,elite_count=a.elites,
                        iterations=a.iterations,seed=seed)
                else:
                    result=run_closed_loop_risk_aware_cem(predictor,adapter,risk_path,
                        max_steps=a.max_steps,horizon=a.horizon,population_size=a.population,
                        elite_count=a.elites,iterations=a.iterations,seed=seed,
                        risk_threshold=a.risk_threshold,uncertainty_penalty=a.uncertainty_penalty)
                row={"episode_index":index,"seed":seed,"profile":a.profile,
                    "domain_randomization_overrides":overrides,
                    "planner_sensor_corruption":sensor_profile_overrides(a.profile),
                    "rough_terrain":terrain_profile_enabled(a.profile),
                    "push_disturbance":push_profile_enabled(a.profile),
                    "adapter_metadata":adapter.metadata(),
                    "result":result,"run_fingerprint":fingerprint}
            finally:
                adapter.close()
            log.write(json.dumps(row,default=_json_default)+"\n")
            log.flush();os.fsync(log.fileno())
            completed[seed]=json.loads(json.dumps(row,default=_json_default))
            print(f"Committed MPC episode {index+1}/{a.episodes}: seed={seed}")
    payload={**run_identity,"run_fingerprint":fingerprint,
        "world_model_path":str(model_path),"controller_checkpoint":str(policy_path),
        "risk_checkpoint":str(risk_path) if risk_path else None,
        "episode_log":str(episode_log),"episodes":[completed[s] for s in sorted(completed)]}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as stream:
        stream.write(json.dumps(payload,indent=2,default=_json_default))
        stream.flush();os.fsync(stream.fileno())
    print(f"Saved: {out}")

if __name__=="__main__":main()

