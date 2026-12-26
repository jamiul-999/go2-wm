#!/usr/bin/env python3
"""Run the Go2 simulator oracle over JSONL MPC decisions; resume completed records."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from phase8_mjlab_adapter import evaluate_decision

def run(decisions,output,start=0,stop=None,max_state_error=.05):
    src=Path(decisions); rows=[json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    end=len(rows) if stop is None else min(stop,len(rows))
    if not 0<=start<=end<=len(rows): raise ValueError("Invalid decision range")
    ids=[r.get("decision_id") for r in rows]
    if any(x is None for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("Decision JSONL must contain unique, non-empty decision_id values.")
    if not np.isfinite(max_state_error) or max_state_error <= 0:
        raise ValueError("max_state_error must be a positive finite value.")
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    done={}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                x=json.loads(line)
                if x["decision_id"] in done:
                    raise ValueError(f"Duplicate decision_id in existing oracle output: {x['decision_id']}")
                done[x["decision_id"]]=x
    unknown_existing = sorted(set(done) - set(ids))
    if unknown_existing:
        raise ValueError(
            "Existing oracle output contains decision IDs absent from the requested "
            f"decision file: {unknown_existing[:10]}"
        )
    with out.open("a") as f:
        for i in range(start,end):
            r=rows[i]; did=r["decision_id"]
            if did in done: continue
            ctx=dict(r["oracle_context"])
            if ctx.get("seed") is None or not ctx.get("controller_checkpoint") or not ctx.get("simulator_git_commit"):
                raise ValueError(f"{did}: missing seed/checkpoint/simulator revision; refusing oracle run")
            result=evaluate_decision(ctx,np.asarray(r["candidate_sequences"],np.float32))
            costs=np.asarray(result["simulator_costs"],np.float32).reshape(-1)
            err=float(result["initial_state_error"])
            if not np.isfinite(err) or err>max_state_error:
                raise ValueError(f"{did}: replay mismatch {err} > {max_state_error}; no labels written")
            if costs.shape!=(len(r["candidate_sequences"]),) or not np.isfinite(costs).all():
                raise ValueError(f"{did}: invalid simulator costs")
            row={"decision_id":did,"episode_id":r["episode_id"],"timestep":r["timestep"],
                 "candidate_costs":costs.tolist(),"initial_state_error":err,
                 "source_replay_state_error":result.get("source_replay_state_error",err),
                 "candidate_replay_state_errors":result.get("candidate_replay_state_errors",[]),
                 "cost_definition":result.get("cost_definition"),"simulator_git_commit":ctx["simulator_git_commit"]}
            f.write(json.dumps(row)+"\n"); f.flush()
            done[did]=row
            print(f"{i+1}/{end}: {did} replay_error={err:.6g}")
    return {"decisions_total":len(rows),"oracle_records":len(done),
            "records_in_requested_range":sum(1 for r in rows[start:end] if r["decision_id"] in done),
            "output":str(out)}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--decisions",required=True)
    p.add_argument("--output",default="outputs/phase8_oracle.jsonl"); p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int); p.add_argument("--max-state-error",type=float,default=.05)
    a=p.parse_args(); print(json.dumps(run(a.decisions,a.output,a.start,a.stop,a.max_state_error),indent=2))
if __name__=="__main__": main()
