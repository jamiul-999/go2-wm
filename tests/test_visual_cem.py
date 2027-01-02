import numpy as np

from go2_wm.planning import generate_candidate_population


class FakeVisualDynamics:
    obs_dim = 5
    action_dim = 3
    requires_visual_context = True

    def predict(self, obs, action):
        raise AssertionError("visual model must use predict_with_hidden")

    def predict_with_hidden(self, obs, action, hidden):
        action = np.asarray(action, dtype=np.float32)
        hidden = np.asarray(hidden, dtype=np.float32)
        if action.ndim == 1:
            action = action[None, :]
        if hidden.ndim == 1:
            hidden = np.broadcast_to(hidden, (len(action), len(hidden))).copy()
        delta = np.zeros((len(action), self.obs_dim), dtype=np.float32)
        reward = -np.square(action).sum(axis=1)
        uncertainty = np.full(len(action), 0.1, dtype=np.float32)
        next_hidden = hidden + action[:, :1]
        return delta, reward, uncertainty, next_hidden


def test_cem_candidate_generation_propagates_visual_hidden_state():
    candidates, scores, info, order, margin, metadata = generate_candidate_population(
        FakeVisualDynamics(),
        np.zeros(5, dtype=np.float32),
        np.asarray([0.2, 0.0, 0.0], dtype=np.float32),
        n_candidates=16,
        horizon=5,
        seed=14,
        generator="cem",
        elite_count=4,
        iterations=2,
        initial_hidden=np.asarray([0.5, -0.2], dtype=np.float32),
    )
    assert candidates.shape == (16, 5, 3)
    assert scores.shape == (16,)
    assert len(info) == 16
    assert np.array_equal(np.sort(order), np.arange(16))
    assert np.isfinite(margin) and margin >= 0
    assert metadata["generator"] == "cem"


def test_numeric_predictor_is_not_dispatched_by_hidden_method_presence():
    class Numeric(FakeVisualDynamics):
        requires_visual_context = False

        def predict(self, obs, action):
            action = np.asarray(action, dtype=np.float32)
            if action.ndim == 1:
                action = action[None, :]
            return (np.zeros((len(action), self.obs_dim), np.float32),
                    np.zeros(len(action), np.float32),
                    np.zeros(len(action), np.float32))

    result = generate_candidate_population(
        Numeric(), np.zeros(5, np.float32), np.zeros(3, np.float32),
        n_candidates=8, horizon=2, generator="uniform",
    )
    assert result[0].shape == (8, 2, 3)
