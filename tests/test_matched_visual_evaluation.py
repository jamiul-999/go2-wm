import json
import numpy as np

import go2_wm.matched_evaluation as matched
from go2_wm.data import write_episode


class FakeVisualPredictor:
    def encode_depth_batch(self, depth, valid):
        return np.ones((len(depth), 8), dtype=np.float32)

    def encode_depth(self, depth, valid):
        return np.ones(8, dtype=np.float32)

    def predict_with_hidden(self, obs, actions, hidden):
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs[None, :]
        if actions.ndim == 1:
            actions = actions[None, :]
        hidden = np.asarray(hidden, dtype=np.float32)
        if hidden.ndim == 1:
            hidden = np.broadcast_to(hidden, (len(obs), len(hidden))).copy()
        return (
            np.zeros((len(obs), 44), dtype=np.float32),
            np.zeros(len(obs), dtype=np.float32),
            np.full(len(obs), 0.25, dtype=np.float32),
            hidden + 0.1,
        )


def test_matched_evaluation_supports_causally_aligned_visual_jepa(tmp_path, monkeypatch):
    shard = tmp_path / "visual_eval.h5"
    record = {
        "obs": np.zeros((3, 44), dtype=np.float32),
        "actions": np.zeros((3, 3), dtype=np.float32),
        "rewards": np.ones(3, dtype=np.float32),
        "next_obs": np.zeros((3, 44), dtype=np.float32),
        "terminated": np.zeros(3, dtype=bool),
        "truncated": np.zeros(3, dtype=bool),
        "depth": np.ones((3, 8, 8), dtype=np.float32),
        "depth_valid": np.ones((3, 8, 8), dtype=np.uint8),
        "depth_timestamps": np.asarray([0.0, 0.1, 0.2]),
        "observation_timestamps": np.asarray([0.0, 0.1, 0.2]),
    }
    for eid in ("train", "validation", "test_id", "test_ood"):
        write_episode(shard, eid, record, {"seed": 1})
    split = tmp_path / "split.json"
    split.write_text(json.dumps({
        "splits": {
            "train": ["train"],
            "validation": ["validation"],
            "test_id": ["test_id"],
            "test_ood": ["test_ood"],
        }
    }))
    checkpoint = tmp_path / "visual.pt"
    checkpoint.write_bytes(b"fake checkpoint hash input")
    monkeypatch.setattr(
        matched, "WorldModelPredictor",
        lambda kind, path, device=None: FakeVisualPredictor(),
    )

    report = matched.evaluate_matched(
        shard, split, {"visual_jepa": checkpoint},
        split_name="test_id", horizons=(1, 2), rollout_stride=1,
    )
    visual = report["models"]["visual_jepa"]
    assert visual["one_step"]["transitions"] == 3
    assert visual["one_step"]["uncertainty_proxy_mean"] == 0.25
    assert visual["open_loop_by_horizon"]["1"]["starting_windows"] == 3
    assert visual["open_loop_by_horizon"]["2"]["starting_windows"] == 2
    assert report["protocol"]["visual_rollout"].startswith("Only the initial image-derived latent")
