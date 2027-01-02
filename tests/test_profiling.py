import h5py
import numpy as np

from go2_wm.data import write_episode
from go2_wm.profiling import profile_dataset


def test_storage_profile_estimates_collection_scale_from_real_hdf5_sizes(tmp_path):
    shard = tmp_path / "profile.h5"
    record = {
        "obs": np.zeros((4, 44), dtype=np.float32),
        "actions": np.zeros((4, 3), dtype=np.float32),
        "rewards": np.ones(4, dtype=np.float32),
        "next_obs": np.ones((4, 44), dtype=np.float32),
        "terminated": np.zeros(4, dtype=bool),
        "truncated": np.zeros(4, dtype=bool),
        "depth": np.ones((2, 8, 8), dtype=np.float32),
        "depth_timestamps": np.asarray([0.0, 0.1]),
    }
    for idx in range(2):
        write_episode(
            shard, f"episode_{idx}", record,
            {"seed": idx, "collection_spec": {
                "profile": "train_randomized", "metadata": {"split_role": "id"}
            }},
        )
    report = profile_dataset(shard, target_episodes=10, target_steps_per_episode=8)
    assert report["episode_count"] == 2
    assert report["transition_count"] == 8
    assert report["scale_estimate"]["estimated_file_bytes"] > report["file_bytes"]
    assert report["image_frame_shapes"]["depth"] == [[8, 8]]
    assert report["collection_profiles"]["train_randomized"] == 2
