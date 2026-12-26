#!/usr/bin/env python3
"""Evidence-only characterization of a Phase 1 Go2 simulator rollout."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

def summarize(x):
    a=np.asarray(x)
    finite=np.isfinite(a) if a.dtype.kind in "fc" else np.ones(a.shape,dtype=bool)
    out={"shape":list(a.shape),"dtype":str(a.dtype),"finite":bool(finite.all())}
    if a.dtype.kind in "fiu" and a.size and finite.all():
        z=a.astype(np.float64)
        out.update(mean=float(z.mean()),std=float(z.std()),min=float(z.min()),max=float(z.max()))
    return out

def characterize(npz_path, manifest_path=None):
    p=Path(npz_path)
    mp=Path(manifest_path) if manifest_path else p.parent/"rollout_manifest.json"
    manifest=json.loads(mp.read_text()) if mp.exists() else {}
    with np.load(p,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    report={"source":str(p),"manifest":str(mp),"task":manifest.get("task"),
            "seed":manifest.get("seed"),"simulator_git_commit":manifest.get("simulator_git_commit"),
            "arrays":{k:summarize(v) for k,v in d.items()},"checks":{},"limitations":[
            "This describes a simulator rollout; it does not validate physical Go2 performance.",
            "One episode cannot establish command-space coverage, policy quality or robustness."]}
    report["checks"]["all_numeric_arrays_finite"]=all(v["finite"] for v in report["arrays"].values())
    for k in ("obs__actor","next_obs__actor","obs__critic","next_obs__critic"):
        if k in d and d[k].ndim==2:
            report["checks"][k+"_nonempty"]=len(d[k])>0
    for a,b in (("obs__actor","next_obs__actor"),("obs__critic","next_obs__critic")):
        if a in d and b in d: report["checks"][a+"_shape_matches_"+b]=d[a].shape==d[b].shape
    if "command_twist" in d and "obs__critic" in d and d["obs__critic"].shape[1]>=6:
        cmd=np.asarray(d["command_twist"],float)
        critic=np.asarray(d["obs__critic"],float)
        actual=np.column_stack((critic[:,0],critic[:,1],critic[:,5]))
        n=min(len(cmd),len(actual)); err=actual[:n]-cmd[:n]
        report["command_tracking_diagnostic"]={"command_mean":cmd[:n].mean(0).tolist(),
            "actual_velocity_mean":actual[:n].mean(0).tolist(),
            "mae_per_axis":np.abs(err).mean(0).tolist(),
            "rmse_per_axis":np.sqrt(np.mean(err**2,axis=0)).tolist(),
            "note":"critic base linear x/y and angular z velocity; diagnostic, not a controller benchmark"}
    for k in ("ground_truth__joint_pos","ground_truth__joint_vel"):
        if k in d: report["checks"][k+"_max_abs"]=float(np.max(np.abs(d[k])))
    if "ground_truth__foot_found" in d:
        f=np.asarray(d["ground_truth__foot_found"],bool)
        report["contacts"]={"shape":list(f.shape),"fraction_found_per_foot":f.reshape(len(f),-1).mean(0).tolist()}
    if "terminated" in d: report["checks"]["terminated_count"]=int(np.asarray(d["terminated"],bool).sum())
    if "truncated" in d: report["checks"]["truncated_count"]=int(np.asarray(d["truncated"],bool).sum())
    if "ground_truth__sim_time" in d:
        t=np.asarray(d["ground_truth__sim_time"],float).reshape(-1)
        report["checks"]["sim_time_strictly_increasing"]=bool(len(t)<2 or np.all(np.diff(t)>0))
        if len(t)>1: report["checks"]["median_control_dt_seconds"]=float(np.median(np.diff(t)))
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--npz",required=True); ap.add_argument("--manifest")
    ap.add_argument("--output",default="outputs/phase2_characterization.json")
    a=ap.parse_args(); result=characterize(a.npz,a.manifest)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2))
    print(json.dumps({"output":str(out),"checks":result["checks"]},indent=2))
    if not result["checks"].get("all_numeric_arrays_finite",False): raise SystemExit(1)
if __name__=="__main__": main()
