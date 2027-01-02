"""Tests for time-aligned asynchronous image streams and preserved sensor fields."""
import h5py
import numpy as np

from go2_wm.collector import collect_batch
from go2_wm.data import validate_episode
from go2_wm.validation import validate_shard


class MultimodalFakeAdapter:
    def __init__(self, seed):
        self.seed = seed
        self.obs = np.zeros(4, dtype=np.float32)
        self.step_count = 0

    def reset(self, seed=None):
        self.step_count = 0
        return {
            "obs": self.obs.copy(),
            "camera_timestamp": 0.0,
            "depth_frame": np.ones((8, 8), dtype=np.float32),
            "depth_valid_frame": np.ones((8, 8), dtype=np.uint8),
            "rgb_frame": np.zeros((8, 8, 3), dtype=np.uint8),
        }

    def step(self, command):
        self.step_count += 1
        self.obs = self.obs + np.asarray([0.1, 0.0, 0.0, 0.0], dtype=np.float32)
        t = float(self.step_count)
        transition = {
            "next_obs": self.obs.copy(),
            "action": np.asarray(command, dtype=np.float32),
            "reward": 1.0,
            "terminated": False,
            "truncated": False,
            "sim_timestamp": t - 1.0,
            "next_sim_timestamp": t,
            "imu_accel": np.asarray([0.0, 0.0, 9.81], dtype=np.float32),
            "imu_gyro": np.zeros(3, dtype=np.float32),
            "imu_timestamp": t - 1.0,
            "planner_observation_timestamp": t - 1.0,
            "next_planner_observation_timestamp": t,
            "foot_current_air_time": np.zeros(4, dtype=np.float32),
            "foot_last_air_time": np.zeros(4, dtype=np.float32),
            "foot_current_contact_time": np.ones(4, dtype=np.float32),
            "foot_last_contact_time": np.zeros(4, dtype=np.float32),
            "next_foot_current_air_time": np.zeros(4, dtype=np.float32),
            "next_foot_last_air_time": np.zeros(4, dtype=np.float32),
            "next_foot_current_contact_time": np.ones(4, dtype=np.float32),
            "next_foot_last_contact_time": np.zeros(4, dtype=np.float32),
        }
        if self.step_count % 2 == 0:
            transition.update({
                "camera_timestamp": t,
                "depth_frame": np.full((8, 8), 2.0, dtype=np.float32),
                "depth_valid_frame": np.ones((8, 8), dtype=np.uint8),
                "rgb_frame": np.full((8, 8, 3), 127, dtype=np.uint8),
            })
        return transition

    def metadata(self):
        return {"seed": self.seed, "camera_capture": True}

    def close(self):
        pass


def test_multimodal_collector_preserves_asynchronous_frames_and_sensor_fields(tmp_path):
    shard = tmp_path / "multimodal.h5"
    manifest = tmp_path / "multimodal.jsonl"
    result = collect_batch(
        lambda spec: MultimodalFakeAdapter(spec["seed"]),
        [{"episode_id": "episode_1", "seed": 11}],
        shard,
        lambda spec: lambda step: np.zeros(3, dtype=np.float32),
        max_steps=4,
        manifest_path=manifest,
    )
    assert result["episodes_written"] == 1
    report = validate_shard(shard)
    assert report["errors"] == []
    with h5py.File(shard, "r") as h5:
        group = h5["episodes"]["episode_1"]
        assert group["depth"].shape == (3, 8, 8)
        assert group["depth_valid"].shape == (3, 8, 8)
        assert np.asarray(group["depth_timestamps"]).tolist() == [0.0, 2.0, 4.0]
        assert group["rgb"].shape == (3, 8, 8, 3)
        assert np.asarray(group["rgb_timestamps"]).tolist() == [0.0, 2.0, 4.0]
        assert group["imu_accel"].shape == (4, 3)
        assert group["imu_gyro"].shape == (4, 3)
        assert np.asarray(group["imu_timestamps"]).tolist() == [0.0, 1.0, 2.0, 3.0]
        for key in (
            "foot_current_air_time", "foot_last_air_time",
            "foot_current_contact_time", "foot_last_contact_time",
            "next_foot_current_air_time", "next_foot_last_air_time",
            "next_foot_current_contact_time", "next_foot_last_contact_time",
        ):
            assert group[key].shape == (4, 4)
        metadata = group.attrs["metadata_json"]
        assert '"camera_capture": true' in metadata


def test_depth_stream_must_have_same_shape_validity_mask():
    base = {
        "obs": np.zeros((2, 4), dtype=np.float32),
        "actions": np.zeros((2, 3), dtype=np.float32),
        "rewards": np.zeros(2, dtype=np.float32),
        "next_obs": np.zeros((2, 4), dtype=np.float32),
        "terminated": np.zeros(2, dtype=bool),
        "truncated": np.zeros(2, dtype=bool),
        "depth": np.zeros((1, 8, 8), dtype=np.float32),
        "depth_valid": np.ones((1, 8, 8), dtype=np.uint8),
        "depth_timestamps": np.asarray([0.0]),
    }
    assert validate_episode(base) == 2
    base["depth_valid"] = np.ones((1, 4, 4), dtype=np.uint8)
    try:
        validate_episode(base)
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("Expected invalid depth mask shape to fail")


def test_rgbd_record_rejects_bad_sync_and_dimensions():
    base={"obs":np.zeros((1,4),np.float32),"actions":np.zeros((1,3),np.float32),
          "rewards":np.zeros(1,np.float32),"next_obs":np.zeros((1,4),np.float32),
          "terminated":np.zeros(1,bool),"truncated":np.zeros(1,bool),
          "rgb":np.zeros((2,8,8,3),np.uint8),"rgb_timestamps":np.array([0.,1.]),
          "depth":np.ones((2,8,8),np.float32),"depth_valid":np.ones((2,8,8),np.uint8),
          "depth_timestamps":np.array([0.,1.])}
    assert validate_episode(base)==1
    bad={**base,"depth_timestamps":np.array([0.,1.2])}
    try:
        validate_episode(bad)
    except ValueError as exc:
        assert "synchronization" in str(exc)
    else:
        raise AssertionError("Expected RGB-D synchronization mismatch to fail")
    bad={**base,"depth":np.ones((2,7,8),np.float32),
         "depth_valid":np.ones((2,7,8),np.uint8)}
    try:
        validate_episode(bad)
    except ValueError as exc:
        assert "dimensions" in str(exc)
    else:
        raise AssertionError("Expected RGB/depth geometry mismatch to fail")
