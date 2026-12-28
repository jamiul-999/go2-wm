from __future__ import annotations
import json, os
from pathlib import Path
from typing import Any
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Go2 World-Model Reliability", page_icon="🐕", layout="wide")

ROOT = Path(__file__).resolve().parents[1]

def setting(name, default=""):
    value = os.getenv(name, "")
    if not value:
        try:
            value = st.secrets.get(name, default)
        except Exception:
            value = default
    return str(value).strip()

def resolve_bundle():
    configured = setting("GO2_WM_ARTIFACTS_DIR")
    if configured and Path(configured).exists():
        return Path(configured)
    local = ROOT / "dashboard_bundle"
    if local.exists():
        return local
    repo_id = setting("HF_DATASET_REPO")
    if repo_id:
        try:
            from huggingface_hub import snapshot_download
            path = snapshot_download(
                repo_id=repo_id, repo_type="dataset",
                token=setting("HF_TOKEN") or None,
                allow_patterns=["manifest.json", "run_metadata.json", "metrics/**", "decisions/**", "oracle/**"],
            )
            return Path(path)
        except Exception as exc:
            st.error(f"Could not load the Hugging Face artifact dataset: {exc}")
    return None

def read_json(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}

def read_jsonl(path):
    rows = []
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    try: rows.append(json.loads(line))
                    except json.JSONDecodeError: pass
    return rows

def load_records(bundle):
    decisions = []
    for p in sorted((bundle / "decisions").glob("*.jsonl")):
        for row in read_jsonl(p):
            row["_source_file"] = p.name
            decisions.append(row)
    oracle_by_id = {}
    for p in sorted((bundle / "oracle").glob("*.jsonl")):
        for row in read_jsonl(p):
            if row.get("decision_id"):
                oracle_by_id[str(row["decision_id"])] = row
    for row in decisions:
        if isinstance(row.get("oracle"), dict):
            oracle_by_id[str(row.get("decision_id"))] = row["oracle"]
        elif str(row.get("decision_id")) in oracle_by_id:
            row["oracle"] = oracle_by_id[str(row["decision_id"])]
    return decisions

def has_complete_oracle(row):
    costs = (row.get("oracle") or {}).get("candidate_costs") or []
    scores = row.get("candidate_scores") or []
    selected = row.get("selected_candidate")
    replay_error = (row.get("oracle") or {}).get("initial_state_error")
    return (
        isinstance(selected, int)
        and len(costs) == len(scores)
        and len(costs) > 1
        and all(isinstance(x, (int, float)) for x in costs)
        and isinstance(replay_error, (int, float))
        and replay_error <= 0.05
    )

def regret(row):
    costs = row["oracle"]["candidate_costs"]
    return float(costs[row["selected_candidate"]] - min(costs))

st.title("Go2 World-Model Reliability")
st.caption("Decision-aware reliability for Unitree Go2 locomotion · When should an MPC planner trust its world model?")
bundle = resolve_bundle()
if bundle is None:
    st.warning("No artifact bundle connected. Package the saved Kaggle outputs, then set GO2_WM_ARTIFACTS_DIR or HF_DATASET_REPO.")
    st.code("python scripts/package_dashboard_artifacts.py --source outputs/research/poc_20261227T102259Z --output dashboard_bundle")
    st.stop()

manifest = read_json(bundle / "manifest.json")
metadata = read_json(bundle / "run_metadata.json")
metrics = read_json(bundle / "metrics" / "ensemble_metrics.json")
decisions = load_records(bundle)
if not decisions:
    st.warning("Bundle found, but no decision JSONL records were found.")
    st.stop()

models = sorted({str(r.get("model_type", "unknown")) for r in decisions})
files = sorted({r.get("_source_file", "unknown") for r in decisions})
with st.sidebar:
    st.header("Experiment filters")
    selected_models = st.multiselect("Models", models, default=models)
    selected_files = st.multiselect("Decision files", files, default=files)
    st.caption("Read-only artifact viewer. It does not train models or run MuJoCo.")

rows = [r for r in decisions if str(r.get("model_type", "unknown")) in selected_models and r.get("_source_file") in selected_files]
oracle_rows = [r for r in rows if has_complete_oracle(r)]
id_metrics, ood_metrics = metrics.get("test_id", {}), metrics.get("test_ood", {})

c1,c2,c3,c4 = st.columns(4)
c1.metric("Decision records", f"{len(rows):,}")
c2.metric("Models represented", len(selected_models))
c3.metric("Ensemble ID state RMSE", f'{id_metrics["state_delta_rmse"]:.4f}' if "state_delta_rmse" in id_metrics else "Not packaged")
c4.metric("Ensemble OOD state RMSE", f'{ood_metrics["state_delta_rmse"]:.4f}' if "state_delta_rmse" in ood_metrics else "Not packaged")

overview, explorer, uncertainty, oracle, provenance = st.tabs(["Overview", "Decision explorer", "Uncertainty", "Oracle & regret", "Provenance"])

with overview:
    st.subheader("Experiment snapshot")
    st.write("The learned model scores candidate twist-command sequences. When oracle results exist, the same candidates are replayed in MuJoCo from a reconstructed initial state.")
    a,b = st.columns(2)
    with a:
        st.markdown("**Saved ensemble evaluation**")
        if id_metrics and ood_metrics:
            df = pd.DataFrame([
                {"Split":"test_id", **id_metrics},
                {"Split":"test_ood", **ood_metrics},
            ])
            keep = [x for x in ["Split","episodes","transitions","state_delta_rmse","reward_rmse","mean_ensemble_disagreement","mean_predictive_variance"] if x in df.columns]
            st.dataframe(df[keep], use_container_width=True, hide_index=True)
            st.caption("Preliminary: two episodes per split. Not a robust generalization or calibration claim.")
        else:
            st.info("Ensemble metrics file is not in this bundle.")
    with b:
        st.markdown("**Decision generation coverage**")
        if rows:
            coverage = pd.DataFrame(rows).groupby(["model_type","_source_file"], dropna=False).size().reset_index(name="decisions")
            st.dataframe(coverage, use_container_width=True, hide_index=True)
        else:
            st.info("No records match the current sidebar filters.")
        st.caption("Decision generation confirms the model/planner interface ran; it does not establish decision quality.")
    st.markdown("**Pipeline status**")
    status = metadata.get("status", {})
    st.dataframe(pd.DataFrame([(k,v) for k,v in status.items()], columns=["Component","Status"]), use_container_width=True, hide_index=True)

with explorer:
    st.subheader("Inspect one MPC decision")
    labels = [f'{r.get("model_type")} · {r.get("episode_id")} · t={r.get("timestep")} · {r.get("decision_id")}' for r in rows]
    if not rows:
        st.info("No decisions match the current filters.")
    else:
        idx = st.selectbox("Decision", range(len(rows)), format_func=lambda i: labels[i])
        row = rows[idx]
        scores, info = row.get("candidate_scores", []), row.get("candidate_info", [])
        selected = row.get("selected_candidate")
        if scores:
            cand = pd.DataFrame({
                "Candidate":[f"C{i}" for i in range(len(scores))],
                "Predicted cost":scores,
                "Uncertainty proxy":[info[i].get("uncertainty_proxy") if i < len(info) and isinstance(info[i],dict) else None for i in range(len(scores))],
                "Planner choice":["Selected" if i == selected else "Other" for i in range(len(scores))],
            })
            st.plotly_chart(px.bar(cand, x="Candidate", y="Predicted cost", color="Planner choice", hover_data=["Uncertainty proxy"], title="Model-predicted candidate costs"), use_container_width=True)
            st.caption("Lower predicted cost is preferred. The selected candidate is the planner's choice.")
            seqs = row.get("candidate_sequences", [])
            if seqs:
                chosen = st.selectbox("Candidate sequence", range(min(len(scores),len(seqs))), index=min(int(selected or 0), max(0,min(len(scores),len(seqs))-1)), format_func=lambda i: f"Candidate {i}" + (" · selected" if i == selected else ""))
                actions = []
                for step, act in enumerate(seqs[chosen]):
                    if len(act) >= 3:
                        actions.extend([{"Horizon step":step,"Command":"vx (m/s)","Value":act[0]},{"Horizon step":step,"Command":"vy (m/s)","Value":act[1]},{"Horizon step":step,"Command":"yaw rate (rad/s)","Value":act[2]}])
                if actions:
                    st.plotly_chart(px.line(pd.DataFrame(actions), x="Horizon step", y="Value", color="Command", markers=True, title="Body-frame twist sequence"), use_container_width=True)
            st.json({k:row.get(k) for k in ["decision_id","episode_id","timestep","model_type","predicted_margin","selected_candidate"]})
        else:
            st.warning("No candidate_scores in this record.")

with uncertainty:
    st.subheader("Uncertainty diagnostics")
    points = []
    for r in rows:
        for i, item in enumerate(r.get("candidate_info", [])):
            if isinstance(item,dict) and item.get("uncertainty_proxy") is not None:
                scores = r.get("candidate_scores", [])
                points.append({"Model":r.get("model_type"),"Decision":r.get("decision_id"),"Candidate":i,"Uncertainty proxy":item["uncertainty_proxy"],"Predicted cost":scores[i] if i < len(scores) else None,"Selected":i == r.get("selected_candidate")})
    if points:
        udf = pd.DataFrame(points)
        st.plotly_chart(px.scatter(udf, x="Uncertainty proxy", y="Predicted cost", color="Model", symbol="Selected", hover_data=["Decision","Candidate"], title="Predicted cost versus uncertainty proxy"), use_container_width=True)
        st.dataframe(udf, use_container_width=True, hide_index=True)
        st.caption("Ensemble uncertainty combines predictive variance and between-member disagreement. It is not calibrated decision risk. A zero/absent Visual JEPA proxy does not mean certainty.")
    else:
        st.info("No per-candidate uncertainty values found in the selected logs.")

with oracle:
    st.subheader("MuJoCo oracle and finite-set regret")
    if not oracle_rows:
        st.warning("No complete oracle records are available for the selected decisions.")
        st.write("Run the Phase 8 replay smoke test. Regret is displayed only when every candidate has an oracle cost and the initial-state replay error is at most 0.05.")
    else:
        vals = [regret(r) for r in oracle_rows]
        st.metric("Decisions with complete oracle costs", len(vals))
        st.metric("Mean finite-set regret", f"{sum(vals)/len(vals):.6f}")
        rdf = pd.DataFrame([{"Decision":r.get("decision_id"),"Model":r.get("model_type"),"Regret":regret(r)} for r in oracle_rows])
        st.plotly_chart(px.bar(rdf, x="Decision", y="Regret", color="Model", title="Oracle-grounded regret"), use_container_width=True)
        st.dataframe(rdf, use_container_width=True, hide_index=True)
        st.caption("Regret = oracle cost of selected candidate minus minimum oracle cost among the same sampled candidates. Not global optimality.")

with provenance:
    st.subheader("Artifact provenance and limitations")
    st.json(manifest or {"warning":"manifest.json missing"})
    st.json(metadata or {"warning":"run_metadata.json missing"})
    st.markdown("""
- Simulator: Unitree Go2 in MuJoCo/Mjlab.
- Low-level controller: fixed PPO checkpoint; this dashboard does not retrain it.
- Planner action: body-frame twist [vx, vy, yaw_rate].
- Model state: 44-D proprioceptive state for the saved synthetic experiment.
- Oracle: MuJoCo replay, not a physical Go2 robot.
- HDF5 and model checkpoints are intentionally not required by the web UI.
""")
