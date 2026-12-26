#!/usr/bin/env python3
"""Export the resolved mjlab Go2 task/RL config and package provenance for Phase 2."""
from __future__ import annotations
import argparse,dataclasses,enum,hashlib,importlib.metadata,json,subprocess
from pathlib import Path
import numpy as np

def jsonable(x):
    if x is None or isinstance(x,(str,int,float,bool)):return x
    if isinstance(x,enum.Enum):return x.value
    if isinstance(x,Path):return str(x)
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if dataclasses.is_dataclass(x):return {f.name:jsonable(getattr(x,f.name)) for f in dataclasses.fields(x)}
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)):return [jsonable(v) for v in x]
    if callable(x):return f"{getattr(x,'__module__','')}.{getattr(x,'__qualname__',repr(x))}"
    return repr(x)
def main():
    p=argparse.ArgumentParser();p.add_argument("--task",default="Unitree-GO2-Flat");p.add_argument("--output",default="outputs/phase2_resolved_config.json")
    p.add_argument("--play-config",action="store_true");a=p.parse_args()
    import mjlab.tasks
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
    env=load_env_cfg(a.task,play=a.play_config);rl=load_rl_cfg(a.task)
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except Exception:commit=None
    info={"task":a.task,"play_config":a.play_config,"simulator_git_commit":commit,
          "environment_config":jsonable(env),"rl_config":jsonable(rl),"package_versions":{}}
    for pkg in ("mjlab","mujoco","mujoco-warp","rsl-rl-lib","torch","numpy"):
        try: info["package_versions"][pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError: info["package_versions"][pkg]=None
    raw=json.dumps(info,sort_keys=True,separators=(",",":"));info["config_sha256"]=hashlib.sha256(raw.encode()).hexdigest()
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(info,indent=2))
    print(json.dumps({"output":str(out),"task":a.task,"simulator_git_commit":commit,"config_sha256":info["config_sha256"]},indent=2))
if __name__=="__main__":main()
