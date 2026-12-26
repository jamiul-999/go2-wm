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



class FakeGo2Adapter:
    def __init__(self, seed):
        self.seed = seed
        self.obs = np.zeros(3, dtype=np.float32)
        self.closed = False

    def reset(self, seed=None):
        self.obs = np.zeros(3, dtype=np.float32)
        return {"obs": self.obs.copy()}

    def step(self, command):
        action = np.asarray(command, dtype=np.float32)
        nxt = self.obs + np.array([action[0], action[1], 0.1], dtype=np.float32)
        transition = {
            "next_obs": nxt.copy(),
            "action": action.copy(),
            "reward": 1.0,
            "terminated": False,
            "truncated": False,
            "sim_timestamp": float(np.sum(nxt)),
        }
        self.obs = nxt
        return transition

    def metadata(self):
        return {"adapter": "fake", "seed": self.seed}

    def close(self):
        self.closed = True


def test_resumable_batch_collector_skips_completed_episodes(tmp_path):
    from go2_wm.collector import collect_batch

    shard = tmp_path / "batch.h5"
    manifest = tmp_path / "batch.jsonl"
    created = []

    def adapter_factory(spec):
        created.append(spec["episode_id"])
        return FakeGo2Adapter(spec["seed"])

    def schedule_factory(spec):
        return lambda step: np.asarray([0.1, -0.1], dtype=np.float32)

    first = collect_batch(
        adapter_factory, [{"episode_id": "ep-a", "seed": 11}], shard,
        schedule_factory, max_steps=3, manifest_path=manifest,
    )
    assert first["written_episode_ids"] == ["ep-a"]
    second = collect_batch(
        adapter_factory,
        [{"episode_id": "ep-a", "seed": 11}, {"episode_id": "ep-b", "seed": 12}],
        shard, schedule_factory, max_steps=3, manifest_path=manifest,
    )
    assert second["skipped_existing_episode_ids"] == ["ep-a"]
    assert second["written_episode_ids"] == ["ep-b"]
    assert created == ["ep-a", "ep-b"]
    assert list_episodes(shard) == ["ep-a", "ep-b"]
    assert len(manifest.read_text().splitlines()) == 2


def test_batch_collector_rejects_duplicate_episode_specs(tmp_path):
    from go2_wm.collector import collect_batch

    with pytest.raises(ValueError, match="duplicate"):
        collect_batch(
            lambda spec: FakeGo2Adapter(spec["seed"]),
            [{"episode_id": "same", "seed": 1}, {"episode_id": "same", "seed": 2}],
            tmp_path / "batch.h5",
            lambda spec: lambda step: np.zeros(2, dtype=np.float32),
            max_steps=2,
        )



def test_multimodal_schema_accepts_native_rate_streams_and_roundtrips(tmp_path):
    from go2_wm.data import write_episode, load_episodes
    from go2_wm.validation import validate_shard

    record = episode(5)
    record.update({
        "imu_accel": np.zeros((20, 3), dtype=np.float32),
        "imu_gyro": np.ones((20, 3), dtype=np.float32),
        "imu_timestamps": np.arange(20, dtype=np.float64) * 0.005,
        "rgb": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "rgb_timestamps": np.asarray([0.02, 0.08], dtype=np.float64),
        "contact_state": np.zeros((10, 4), dtype=np.uint8),
        "contact_timestamps": np.arange(10, dtype=np.float64) * 0.01,
    })
    path = tmp_path / "multimodal.h5"
    write_episode(path, "episode-mm", record, {"sensor_clock": "sim_time_seconds"})
    loaded = list(load_episodes(path))
    assert loaded[0][1]["imu_accel"].shape == (20, 3)
    assert loaded[0][1]["rgb"].shape == (2, 8, 8, 3)
    assert validate_shard(path)["errors"] == []
    import h5py
    with h5py.File(path, "r") as h5:
        assert h5.attrs["schema_version"] == "1.1"


def test_multimodal_schema_rejects_missing_or_nonmonotonic_sensor_timestamps():
    from go2_wm.data import validate_episode

    record = episode(4)
    record["imu_accel"] = np.zeros((6, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="requires imu_timestamps"):
        validate_episode(record)
    record["imu_timestamps"] = np.asarray([0., 0.01, 0.02, 0.02, 0.04, 0.05])
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_episode(record)
