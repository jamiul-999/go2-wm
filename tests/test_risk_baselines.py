import json
import numpy as np

from go2_wm.risk import evaluate_risk, train_risk


def test_risk_report_compares_decision_aware_and_predecision_baselines(tmp_path):
    split = {
        "splits": {
            "train": ["tr1", "tr2", "tr3", "tr4"],
            "validation": ["va1", "va2", "va3", "va4"],
            "test_id": ["te1", "te2", "te3", "te4"],
            "test_ood": ["ood1", "ood2"],
        }
    }
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split))
    rows = []
    for ids in split["splits"].values():
        for i, episode_id in enumerate(ids):
            high_risk = int(i % 2 == 0)
            margin = 0.02 if high_risk else 0.5
            uncertainty = 0.9 if high_risk else 0.1
            scores = [0.0, 0.2, 0.4, 0.6]
            rows.append({
                "decision_id": f"{episode_id}:0",
                "episode_id": episode_id,
                "obs": [0.1, 0.2, 0.3],
                "candidate_scores": scores,
                "candidate_info": [{"uncertainty_proxy": uncertainty} for _ in scores],
                "predicted_margin": margin,
                "selected_candidate": 0,
                "oracle": {"candidate_costs": [1.0 if high_risk else 0.0, 0.0, 0.0, 0.0]},
            })
    decisions = tmp_path / "decisions.jsonl"
    decisions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    checkpoint = tmp_path / "risk.json"
    payload = train_risk(decisions, split_path, checkpoint, epsilon=0.5)
    assert set(payload["baseline_thresholds"]) == {"uncertainty_only", "decision_margin_only"}
    report = evaluate_risk(decisions, split_path, checkpoint, "test_id")
    assert set(report["baselines"]) == {"uncertainty_only", "decision_margin_only"}
    assert report["decision_aware_model"]["n"] == 4
    assert report["baselines"]["uncertainty_only"]["n"] == 4
