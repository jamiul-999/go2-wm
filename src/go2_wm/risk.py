"""Train and calibrate pre-decision high-regret recognition from simulator-oracle labels."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np

FEATURES=("predicted_margin","best_predicted_cost","candidate_cost_proxy_std",
          "mean_candidate_uncertainty","max_candidate_uncertainty")
FORBIDDEN=("oracle","regret","residual","actual","future","ground_truth","simulator_cost","label","target")

def _features(row):
    for k in row:
        if any(token in k.lower() for token in FORBIDDEN):
            # Oracle and target fields may coexist in the record, but are never read as features.
            continue
    scores=np.asarray(row["candidate_scores"],float)
    unc=np.asarray([x.get("uncertainty_proxy",0.) for x in row["candidate_info"]],float)
    return np.asarray([row.get("predicted_margin",0.),float(np.min(scores)),
        float(np.std(scores)),float(np.mean(unc)),float(np.max(unc))],float)

def load_labeled(path,epsilon):
    rows=[]
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line); oracle=r.get("oracle")
            if not oracle or "candidate_costs" not in oracle: continue
            costs=np.asarray(oracle["candidate_costs"],float)
            if len(costs)!=len(r["candidate_scores"]) or not np.isfinite(costs).all(): continue
            selected=int(r["selected_candidate"])
            regret=float(costs[selected]-np.min(costs))
            rows.append({"episode_id":r["episode_id"],"features":_features(r).tolist(),
                "regret":regret,"label":int(regret>epsilon),"decision_id":r["decision_id"]})
    if not rows: raise ValueError("No valid oracle-labeled decisions; check Phase 8 output and candidate_costs")
    return rows

def _sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def _fit(X,y,steps=5000,lr=.03,l2=1e-3):
    w=np.zeros(X.shape[1]); b=0.
    for _ in range(steps):
        p=_sigmoid(X@w+b); e=p-y
        w-=lr*((X.T@e)/len(y)+l2*w); b-=lr*e.mean()
    return w,b
def _metrics(y,pred,prob):
    tp=int(((y==1)&(pred==1)).sum()); fp=int(((y==0)&(pred==1)).sum()); fn=int(((y==1)&(pred==0)).sum())
    tn=int(((y==0)&(pred==0)).sum())
    return {"n":len(y),"positives":int(y.sum()),"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),
        "f1":2*tp/max(2*tp+fp+fn,1),"specificity":tn/max(tn+fp,1),
        "brier":float(np.mean((prob-y)**2)),"threshold":None if len(pred)==0 else float(np.nan)}

def train_risk(decisions,split_file,output,epsilon=.1):
    split=json.loads(Path(split_file).read_text())["splits"]; rows=load_labeled(decisions,epsilon)
    def group(name): return [r for r in rows if r["episode_id"] in set(split.get(name,[]))]
    tr,va=group("train"),group("validation")
    if not tr or not va: raise ValueError("Need labeled train and validation episodes")
    X=np.asarray([r["features"] for r in tr]); y=np.asarray([r["label"] for r in tr],float)
    mu=X.mean(0); sd=X.std(0).clip(1e-6); Xn=(X-mu)/sd
    w,b=_fit(Xn,y); xv=np.asarray([r["features"] for r in va]); yv=np.asarray([r["label"] for r in va])
    pv=_sigmoid(((xv-mu)/sd)@w+b)
    thresholds=np.linspace(.05,.95,91)
    # Select threshold for highest validation F1; ties choose the higher threshold.
    scored=[(2*((pv>=t)*yv).sum()/max((pv>=t).sum()+yv.sum(),1),t) for t in thresholds]
    _,threshold=max(scored,key=lambda x:(x[0],x[1]))
    payload={"model_type":"linear_logistic_predecision_regret","feature_names":list(FEATURES),
        "weights":w.tolist(),"bias":float(b),"mean":mu.tolist(),"std":sd.tolist(),
        "probability_threshold":float(threshold),"regret_epsilon":float(epsilon),
        "split_file":str(split_file),"training_decisions":len(tr),"validation_decisions":len(va)}
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(payload,indent=2))
    return payload

def evaluate_risk(decisions,split_file,checkpoint,split_name="test_id"):
    p=json.loads(Path(checkpoint).read_text()); ids=set(json.loads(Path(split_file).read_text())["splits"].get(split_name,[]))
    rows=[r for r in load_labeled(decisions,p["regret_epsilon"]) if r["episode_id"] in ids]
    if not rows: raise ValueError(f"No labeled decisions for {split_name}")
    X=np.asarray([r["features"] for r in rows]); y=np.asarray([r["label"] for r in rows]); prob=_sigmoid(((X-p["mean"])/p["std"])@p["weights"]+p["bias"])
    threshold=p["probability_threshold"]; pred=(prob>=threshold).astype(int)
    report=_metrics(y,pred,prob); report.update({"split":split_name,"regret_epsilon":p["regret_epsilon"],
        "threshold":threshold,"auroc":None,"note":"No future outcomes, residuals, oracle costs or regret are used as model inputs."})
    # AUROC via pairwise ranking, robust to missing sklearn.
    pos=prob[y==1]; neg=prob[y==0]
    if len(pos) and len(neg): report["auroc"]=float(((pos[:,None]>neg[None,:]).sum()+.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg)))
    return report

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("train"); t.add_argument("--decisions",required=True); t.add_argument("--split",required=True)
    t.add_argument("--output",default="checkpoints/risk.json"); t.add_argument("--epsilon",type=float,default=.1)
    e=sub.add_parser("evaluate"); e.add_argument("--decisions",required=True); e.add_argument("--split",required=True)
    e.add_argument("--checkpoint",required=True); e.add_argument("--split-name",default="test_id"); e.add_argument("--output",default="outputs/risk_metrics.json")
    a=p.parse_args()
    if a.cmd=="train": r=train_risk(a.decisions,a.split,a.output,a.epsilon)
    else:
        r=evaluate_risk(a.decisions,a.split,a.checkpoint,a.split_name); q=Path(a.output); q.parent.mkdir(parents=True,exist_ok=True); q.write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
if __name__=="__main__": main()
