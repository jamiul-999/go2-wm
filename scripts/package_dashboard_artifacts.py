#!/usr/bin/env python3
"""Copy small saved JSON/JSONL reports into a separate dashboard bundle.
Never copies or modifies HDF5 datasets, model checkpoints, or the PPO checkpoint.
"""
import argparse, json, shutil
from pathlib import Path

def copy_file(src, dst):
    if not src.is_file(): return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--output", default="dashboard_bundle")
    a=p.parse_args()
    src=Path(a.source).expanduser().resolve()
    out=Path(a.output).expanduser().resolve()
    if not src.is_dir(): raise SystemExit(f"Source directory not found: {src}")
    if out == src or src in out.parents: raise SystemExit("Output must be outside the research source directory.")
    out.mkdir(parents=True, exist_ok=True)

    names=[
      "ensemble_decisions_test_id.jsonl","ensemble_decisions_test_ood.jsonl",
      "visual_jepa_decisions_test_id.jsonl","visual_jepa_decisions_test_ood.jsonl",
      "jepa_decisions_test_id.jsonl","jepa_decisions_test_ood.jsonl",
    ]
    decisions=[n for n in names if copy_file(src/n, out/"decisions"/n)]
    oracle=[]
    for f in src.glob("*oracle*.jsonl"):
        if copy_file(f, out/"oracle"/f.name): oracle.append(f.name)

    # Recorded metrics from the existing 3-member, 3-epoch Kaggle evaluation.
    metrics={
      "test_id":{"episodes":2,"transitions":2000,"state_delta_rmse":0.232376,"reward_rmse":0.006692,"mean_ensemble_disagreement":0.001373,"mean_predictive_variance":0.039136,"coverage_90pct":0.91227},
      "test_ood":{"episodes":2,"transitions":2000,"state_delta_rmse":0.295674,"reward_rmse":0.007704,"mean_ensemble_disagreement":0.001826,"mean_predictive_variance":0.045925,"coverage_90pct":0.86491},
      "caveat":"Preliminary descriptive results from two episodes per split; not a robust generalization/calibration claim."
    }
    (out/"metrics").mkdir(parents=True,exist_ok=True)
    (out/"metrics"/"ensemble_metrics.json").write_text(json.dumps(metrics,indent=2))
    manifest={
      "project":"Go2 World-Model Reliability",
      "research_question":"When should a world model be trusted for MPC decisions?",
      "source_directory":str(src),
      "dataset_copied":False,"checkpoints_copied":False,
      "decision_files":decisions,"oracle_files":oracle,
      "dataset":{"complete_episodes":371,"incomplete_episodes_excluded":1,"transitions":371000,
                 "split":{"train":223,"validation":48,"test_id":48,"test_ood":52}},
      "evaluation_sample_size":"2 episodes per test split in the recorded prototype run"
    }
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    status={
      "dataset":"available · 371 complete episodes",
      "ensemble":"available · 2 ID + 2 OOD evaluation episodes",
      "visual_jepa":"trained · decision logs copied if present",
      "planning":f"available · {len(decisions)} decision files copied",
      "oracle":"available · output files copied" if oracle else "pending · no oracle output found",
      "regret":"pending · complete candidate oracle costs required",
      "risk_aware":"pending · no verified intervention result",
      "real_world":"pending · no physical Go2 validation result"
    }
    (out/"run_metadata.json").write_text(json.dumps({"status":status,"source":str(src)},indent=2))
    print(json.dumps({"bundle":str(out),"decisions":decisions,"oracle":oracle,
                      "dataset_copied":False,"checkpoints_copied":False},indent=2))

if __name__=="__main__": main()
