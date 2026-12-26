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

from go2_wm.data import write_episode, list_episodes, load_episodes
from go2_wm.validation import validate_shard


def test_hdf5_episode_roundtrip(tmp_path):
    path = tmp_path / "tiny.h5"
    write_episode(path, "episode-000", episode(5), {"seed": 9})
    assert list_episodes(path) == ["episode-000"]
    loaded = list(load_episodes(path))
    assert len(loaded) == 1
    eid, record, metadata = loaded[0]
    assert eid == "episode-000"
    assert record["obs"].shape == (5, 3)
    assert metadata["seed"] == 9
    report = validate_shard(path)
    assert report["errors"] == []
    assert report["transitions"] == 5

def test_ood_episodes_are_held_out():
    ids = [f"ep{i}" for i in range(30)]
    ood = ["ep28", "ep29"]
    manifest = make_split(ids, seed=7, ood_episode_ids=ood)
    assert manifest["splits"]["test_ood"] == sorted(ood)
    assert not (set(ood) & set(manifest["splits"]["train"]))
    assert validate_manifest(manifest)


def test_split_rejects_unknown_ood_ids():
    with pytest.raises(ValueError):
        make_split(["a", "b", "c"], ood_episode_ids=["not-present"])
