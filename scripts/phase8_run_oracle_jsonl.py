#!/usr/bin/env python3
"""Run the Go2 simulator oracle over JSONL MPC decisions; resume completed records."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from phase8_mjlab_adapter import evaluate_decision


def _canonical_hash(row):
    payload={k:v for k,v in row.items() if k!="decision_fingerprint"}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),
                                   allow_nan=False).encode("utf-8")).hexdigest()

def _read_jsonl_recover_tail(path, recover=False):
    """Read complete rows and discard only a torn, non-newline-terminated tail."""
    data=path.read_bytes()
    if data and not data.endswith(b"\n"):
        if not recover:
            raise ValueError(f"JSONL input has an incomplete final line: {path}")
        boundary=data.rfind(b"\n")+1
        with path.open("r+b") as stream:
            stream.truncate(boundary); stream.flush(); os.fsync(stream.fileno())
        data=data[:boundary]
    rows=[]
    for number,line in enumerate(data.splitlines(),1):
        if not line.strip(): continue
        try: rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL record at line {number}") from exc
    return rows

def run(decisions,output,start=0,stop=None,max_state_error=.05):
    src=Path(decisions); rows=_read_jsonl_recover_tail(src)
    end=len(rows) if stop is None else min(stop,len(rows))
    if not 0<=start<=end<=len(rows): raise ValueError("Invalid decision range")
    ids=[r.get("decision_id") for r in rows]
    if any(x is None for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("Decision JSONL must contain unique, non-empty decision_id values.")
    fingerprints={}
    for row in rows:
        did=row["decision_id"]
        if not isinstance(row.get("oracle_context"), dict):
            raise TypeError(f"{did}: oracle_context must be an object")
        candidates=np.asarray(row.get("candidate_sequences"),dtype=np.float32)
        obs=np.asarray(row.get("obs"),dtype=np.float32)
        if candidates.ndim!=3 or candidates.shape[0]<2 or candidates.shape[1]<1 or candidates.shape[2]!=3:
            raise ValueError(f"{did}: malformed candidate_sequences")
        if not np.isfinite(candidates).all() or obs.ndim!=1 or not np.isfinite(obs).all():
            raise ValueError(f"{did}: non-finite or malformed decision state/candidates")
        fingerprint=_canonical_hash(row)
        if row.get("decision_fingerprint")!=fingerprint:
            raise ValueError(f"{did}: decision fingerprint missing or inconsistent")
        fingerprints[did]=fingerprint
    if not np.isfinite(max_state_error) or max_state_error <= 0:
        raise ValueError("max_state_error must be a positive finite value.")
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True)
    done={}
    if out.exists():
        for x in _read_jsonl_recover_tail(out,recover=True):
            did=x.get("decision_id")
            if did in done:
                raise ValueError(f"Duplicate decision_id in existing oracle output: {did}")
            if did not in fingerprints:
                raise ValueError(f"Existing oracle output contains unknown decision ID: {did}")
            if x.get("decision_fingerprint")!=fingerprints[did]:
                raise ValueError(f"Existing oracle row for {did} has a stale/conflicting decision fingerprint")
            costs=np.asarray(x.get("candidate_costs"),dtype=np.float64)
            if costs.shape!=(len(rows[ids.index(did)]["candidate_sequences"]),) or not np.isfinite(costs).all():
                raise ValueError(f"Existing oracle row for {did} is malformed")
            done[did]=x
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
            if (ctx.get("seed") is None or not ctx.get("controller_checkpoint")
                    or not ctx.get("checkpoint_sha256") or not ctx.get("simulator_git_commit")
                    or not ctx.get("collection_spec_fingerprint")):
                raise ValueError(f"{did}: missing seed/spec/controller/simulator provenance; refusing replay labels")
            result=evaluate_decision(ctx,np.asarray(r["candidate_sequences"],np.float32))
            costs=np.asarray(result["simulator_costs"],np.float32).reshape(-1)
            err=float(result["initial_state_error"])
            if not np.isfinite(err) or err>max_state_error:
                raise ValueError(f"{did}: replay mismatch {err} > {max_state_error}; no labels written")
            if (result.get("source_replay_state_error",err) is None
                    or not np.isfinite(float(result.get("source_replay_state_error",err)))):
                raise ValueError(f"{did}: invalid source replay state error")
            if costs.shape!=(len(r["candidate_sequences"]),) or not np.isfinite(costs).all():
                raise ValueError(f"{did}: invalid simulator costs")
            row={"decision_id":did,"episode_id":r["episode_id"],"timestep":r["timestep"],
                 "decision_fingerprint":fingerprints[did],
                 "candidate_costs":costs.tolist(),"initial_state_error":err,
                 "source_replay_state_error":result.get("source_replay_state_error",err),
                 "candidate_replay_state_errors":result.get("candidate_replay_state_errors",[]),
                 "cost_definition":result.get("cost_definition"),"simulator_git_commit":ctx["simulator_git_commit"],
                 "label_scope":"finite_candidate_simulator_replay_reference",
                 "ground_truth_claim":False}
            f.write(json.dumps(row,allow_nan=False)+"\n"); f.flush(); os.fsync(f.fileno())
            done[did]=row
            print(f"{i+1}/{end}: {did} replay_error={err:.6g}")
    if start==0 and stop is None and len(done)!=len(rows):
        raise ValueError(f"Oracle output incomplete: {len(done)}/{len(rows)} records")
    return {"decisions_total":len(rows),"oracle_records":len(done),
            "records_in_requested_range":sum(1 for r in rows[start:end] if r["decision_id"] in done),
            "output":str(out)}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--decisions",required=True)
    p.add_argument("--output",default="outputs/phase8_oracle.jsonl"); p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int); p.add_argument("--max-state-error",type=float,default=.05)
    a=p.parse_args(); print(json.dumps(run(a.decisions,a.output,a.start,a.stop,a.max_state_error),indent=2))
if __name__=="__main__": main()
