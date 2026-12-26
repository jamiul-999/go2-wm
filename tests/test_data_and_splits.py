import numpy as np
import pytest

from go2_wm.data import validate_episode
from go2_wm.splits import make_split, validate_manifest


def episode(n=4):
    return {
        "obs": np.zeros((n, 3), dtype=np.float32),
        "actions": np.zeros((n, 2), dtype=np.float32),
        "rewards": np.zeros(n, dtype=np.float32),
        "next_obs": np.ones((n, 3), dtype=np.float32),
        "terminated": np.zeros(n, dtype=bool),
        "truncated": np.zeros(n, dtype=bool),
    }


def test_valid_episode():
    assert validate_episode(episode()) == 4


def test_reject_misaligned_arrays():
    data = episode()
    data["actions"] = np.zeros((3, 2))
    with pytest.raises(ValueError):
        validate_episode(data)


def test_reject_nonfinite_values():
    data = episode()
    data["obs"][0, 0] = np.nan
    with pytest.raises(ValueError):
        validate_episode(data)


def test_episode_splits_are_disjoint_and_deterministic():
    ids = [f"ep{i}" for i in range(20)]
    a = make_split(ids, seed=17)
    b = make_split(ids, seed=17)
    assert a == b
    assert validate_manifest(a)
    all_ids = sum(a["splits"].values(), [])
    assert sorted(all_ids) == sorted(ids)
