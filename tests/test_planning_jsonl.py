import json
import h5py
import numpy as np

import go2_wm.planning as planning
from go2_wm.data import write_episode


class DummyPlanner:
    obs_dim = 44
    action_dim = 3
    p = {"x_std": np.ones(47, dtype=np.float32)}

    def predict(self, obs, action):
        actions = np.asarray(action, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        return (
            np.zeros((len(actions), self.obs_dim), dtype=np.float32),
            -np.sum(actions ** 2, axis=1),
            np.zeros(len(actions), dtype=np.float32),
        )


def test_generate_decisions_writes_parseable_jsonl_with_actual_line_breaks(tmp_path, monkeypatch):
    shard = tmp_path / "episodes.h5"
    record = {
        "obs": np.zeros((2, 44), dtype=np.float32),
        "actions": np.zeros((2, 3), dtype=np.float32),
        "rewards": np.ones(2, dtype=np.float32),
        "next_obs": np.zeros((2, 44), dtype=np.float32),
        "terminated": np.zeros(2, dtype=bool),
        "truncated": np.zeros(2, dtype=bool),
    }
    write_episode(shard, "episode_1", record, {
        "seed": 123, "task": "Unitree-GO2-Flat",
        "simulator_git_commit": "pinned", "controller_checkpoint": "/policy.pt",
        "checkpoint_sha256": "abc", "control_dt_seconds": 0.02,
    })
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"splits": {"test_id": ["episode_1"]}}))
    monkeypatch.setattr(planning, "WorldModelPredictor", lambda *args, **kwargs: DummyPlanner())
    output = tmp_path / "decisions.jsonl"

    result = planning.generate_decisions(
        shard, "unused.pt", "mlp", output, split, "test_id",
        n_candidates=8, horizon=2, stride=1, seed=7,
        candidate_generator="cem", elite_count=2, iterations=2,
    )

    raw = output.read_text(encoding="utf-8")
    parsed = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert result["decisions"] == 2
    assert len(parsed) == 2
    assert [row["decision_id"] for row in parsed] == ["episode_1:0", "episode_1:1"]
    assert all(len(row["candidate_sequences"]) == 8 for row in parsed)
