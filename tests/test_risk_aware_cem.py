import numpy as np

from go2_wm.cem import run_closed_loop_risk_aware_cem
from go2_wm.risk import FEATURES, predict_risk_probability


def risk_payload(threshold=0.4):
    return {
        "model_type": "linear_logistic_predecision_regret",
        "feature_names": list(FEATURES),
        "mean": [0.0] * len(FEATURES),
        "std": [1.0] * len(FEATURES),
        "weights": [0.0] * len(FEATURES),
        "bias": 0.0,
        "probability_threshold": threshold,
    }


def test_risk_probability_uses_only_predecision_inputs():
    row = {
        "obs": [0.1, -0.2],
        "candidate_scores": [0.2, 0.4, 0.6],
        "candidate_info": [
            {"uncertainty_proxy": 0.1},
            {"uncertainty_proxy": 0.2},
            {"uncertainty_proxy": 0.3},
        ],
        "predicted_margin": 0.2,
        "oracle": {"regret": 1000.0, "candidate_costs": [999.0]},
    }
    before = predict_risk_probability(row, risk_payload())
    row["oracle"] = {"regret": 0.0, "candidate_costs": [-999.0]}
    after = predict_risk_probability(row, risk_payload())
    assert before == after == 0.5


class RiskAwarePredictor:
    obs_dim = 2
    action_dim = 3

    def predict(self, obs, action):
        action = np.asarray(action, dtype=np.float32)
        if action.ndim == 1:
            action = action[None, :]
        return (
            np.zeros((len(action), 2), dtype=np.float32),
            -np.sum(action ** 2, axis=1),
            np.full(len(action), 0.2, dtype=np.float32),
        )


class FakeAdapter:
    def __init__(self):
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return {"obs": np.zeros(2, dtype=np.float32)}

    def step(self, command):
        self.steps += 1
        return {
            "next_obs": np.zeros(2, dtype=np.float32),
            "reward": 1.0,
            "terminated": self.steps == 2,
            "truncated": False,
        }


def test_risk_aware_cem_triggers_and_records_intervention():
    result = run_closed_loop_risk_aware_cem(
        RiskAwarePredictor(),
        FakeAdapter(),
        risk_payload(),
        max_steps=4,
        horizon=3,
        population_size=24,
        elite_count=6,
        iterations=2,
        seed=9,
    )
    assert result["controller"] == "risk_aware_cem"
    assert result["steps"] == 2
    assert result["interventions"] == 2
    assert all(row["risk_probability"] == 0.5 for row in result["transitions"])
    assert all(row["intervened"] for row in result["transitions"])
