#!/usr/bin/env python3
"""Offline per-decision intervention analysis on oracle-labeled finite candidate sets.

Compares standard model MPC, uncertainty-triggered fallback, and decision-risk-triggered
fallback. Threshold and fallback strength are tuned on validation decisions only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from go2_wm.risk import _features, _sigmoid


def run(decisions,risk_checkpoint,split_file,output,epsilon=None,uncertainty_quantile=.90):
    p=json.loads(Path(risk_checkpoint).read_text()); split=json.loads(Path(split_file).read_text())["splits"]
    records=[]
    for line in Path(decisions).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if not isinstance(r.get("oracle"),dict) or "candidate_costs" not in r["oracle"]: continue
        costs=np.asarray(r["oracle"]["candidate_costs"],float); scores=np.asarray(r["candidate_scores"],float)
        if costs.shape!=scores.shape or not np.isfinite(costs).all(): continue
        feat=_features(r); prob=float(_sigmoid(((feat-np.asarray(p["mean"]))/np.asarray(p["std"]))@np.asarray(p["weights"])+p["bias"]))
        unc=np.asarray([z.get("uncertainty_proxy",0.) for z in r["candidate_info"]],float)
        records.append({"episode_id":r["episode_id"],"pred":scores,"oracle":costs,"unc":unc,
                        "selected":int(r["selected_candidate"]),"prob":prob})
    if not records: raise ValueError("No oracle-labeled decisions")
    # Group by episode split (not random transition rows).
    def mask(group): return np.array([x["episode_id"] in set(split.get(group,[])) for x in records])
    val=mask("validation")
    if not val.any(): raise ValueError("No validation decisions")
    selected_unc=np.array([x["unc"][x["selected"]] for x in records])
    unc_threshold=float(np.quantile(selected_unc[val],uncertainty_quantile))
    grid=[0.,.05,.1,.25,.5,1.,2.,4.]
    beta_scores=[]
    for beta in grid:
        ix=np.array([np.argmin(x["pred"]+beta*x["unc"]) for x in records])
        costs=np.array([records[i]["oracle"][ix[i]] for i in range(len(records))])
        beta_scores.append(float(costs[val].mean()))
    beta=float(grid[int(np.argmin(beta_scores))])
    risk_threshold=float(p["probability_threshold"])
    predictions=np.array([x["selected"] for x in records])
    robust=np.array([np.argmin(x["pred"]+beta*x["unc"]) for x in records])
    probs=np.array([x["prob"] for x in records])
    chosen={"standard_model_mpc":predictions,
            "uncertainty_triggered_fallback":np.where(selected_unc>=unc_threshold,robust,predictions),
            "decision_risk_triggered_fallback":np.where(probs>=risk_threshold,robust,predictions)}
    eps=float(epsilon if epsilon is not None else p["regret_epsilon"])
    report={"decisions":len(records),"fallback_beta":beta,"fallback_beta_grid":grid,
        "fallback_validation_mean_costs":beta_scores,"uncertainty_threshold":unc_threshold,
        "uncertainty_quantile":uncertainty_quantile,"risk_probability_threshold":risk_threshold,
        "regret_epsilon":eps,"fallback_definition":"Both trigger methods use the same uncertainty-penalized finite-candidate fallback; only their trigger scores and validation-selected thresholds differ.",
        "scope":"Offline finite-candidate intervention analysis only; not sequential closed-loop MPC or a physical safety result.",
        "methods":{}}
    for name,idx in chosen.items():
        actual=np.array([records[i]["oracle"][idx[i]] for i in range(len(records))])
        best=np.array([np.min(x["oracle"]) for x in records]); regret=actual-best
        report["methods"][name]={}
        examples=[]
        for group in ("validation","test_id","test_ood"):
            m=mask(group)
            if not m.any(): continue
            report["methods"][name][group]={"n":int(m.sum()),"mean_cost":float(actual[m].mean()),
                "mean_finite_set_regret":float(regret[m].mean()),"p95_regret":float(np.quantile(regret[m],.95)),
                "high_regret_rate":float(np.mean(regret[m]>eps)),
                "intervention_rate":float(np.mean(idx[m]!=predictions[m]))}
            if group!="validation":
                for i in np.flatnonzero(m & (idx!=predictions))[:5]:
                    examples.append({"episode_id":records[i]["episode_id"],"split":group,
                        "selected_candidate":int(predictions[i]),"fallback_candidate":int(idx[i]),
                        "risk_probability":float(records[i]["prob"]),
                        "regret_before":float(records[i]["oracle"][predictions[i]]-best[i]),
                        "regret_after":float(regret[i])})
        report["methods"][name]["intervention_examples"]=examples
    q=Path(output); q.parent.mkdir(parents=True,exist_ok=True)
    with q.open("x",encoding="utf-8") as stream: stream.write(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser(); p.add_argument("--decisions",required=True); p.add_argument("--risk-checkpoint",required=True)
    p.add_argument("--split",required=True); p.add_argument("--output",default="outputs/phase10_intervention.json")
    p.add_argument("--epsilon",type=float); p.add_argument("--uncertainty-quantile",type=float,default=.90)
    a=p.parse_args(); r=run(a.decisions,a.risk_checkpoint,a.split,a.output,a.epsilon,a.uncertainty_quantile)
    print(json.dumps(r,indent=2))
if __name__=="__main__": main()
