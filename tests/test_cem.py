import numpy as np
import pytest

from go2_wm.cem import cem_optimize, run_closed_loop_cem


class QuadraticPredictor:
    obs_dim = 2
    action_dim = 2

    def __init__(self):
        self.batch_sizes = []

    def predict(self, obs, action):
        action = np.asarray(action, dtype=np.float32)
        self.batch_sizes.append(len(action) if action.ndim > 1 else 1)
        if action.ndim == 1:
            action = action[None, :]
        reward = -np.sum((action - np.asarray([0.2, -0.1])) ** 2, axis=1)
        return np.zeros((len(action), self.obs_dim), dtype=np.float32), reward, np.zeros(len(action), dtype=np.float32)


def test_cem_is_reproducible_bounded_and_improves_cost():
    predictor = QuadraticPredictor()
    kwargs = dict(horizon=4, population_size=64, elite_count=8, iterations=4, seed=12,
                  action_low=[-1., -1.], action_high=[1., 1.])
    first = cem_optimize(predictor, np.zeros(2), **kwargs)
    second = cem_optimize(predictor, np.zeros(2), **kwargs)
    assert np.array_equal(first["action_sequence"], second["action_sequence"])
    assert first["action_sequence"].shape == (4, 2)
    assert np.all(first["action_sequence"] >= -1.) and np.all(first["action_sequence"] <= 1.)
    assert first["predicted_cost"] < 0.2
    assert len(first["trace"]) == 4
    assert predictor.batch_sizes == [64] * (4 * 4 * 2)


def test_cem_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        cem_optimize(QuadraticPredictor(), np.zeros(2), population_size=1)
    with pytest.raises(ValueError):
        cem_optimize(QuadraticPredictor(), np.zeros(2), action_low=[1., 0.], action_high=[0., 1.])


class FakeAdapter:
    def __init__(self):
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return {"obs": np.zeros(2, dtype=np.float32)}

    def step(self, command):
        self.steps += 1
        return {"next_obs": np.zeros(2, dtype=np.float32), "reward": 1.0,
                "terminated": self.steps == 3, "truncated": False}


def test_closed_loop_executes_first_action_and_replans_until_terminal():
    result = run_closed_loop_cem(
        QuadraticPredictor(), FakeAdapter(), max_steps=8, horizon=3,
        population_size=24, elite_count=6, iterations=2, seed=3,
        action_low=[-1., -1.], action_high=[1., 1.],
    )
    assert result["steps"] == 3
    assert result["terminated"]
    assert result["episode_return"] == 3.0
    assert all(row["command"].shape == (2,) for row in result["transitions"])
    assert all(len(row["cem_trace"]) == 2 for row in result["transitions"])
