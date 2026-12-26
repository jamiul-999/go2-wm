import json
import numpy as np
import pytest
import h5py

from go2_wm.phase11 import (
    compose_sim_state, compose_real_state, import_real_npz, prepare_sim_shard,
)


def test_compose_sim_state_converts_world_gyro_and_reorders_joints():
    from go2_wm.phase11 import CANONICAL_JOINT_NAMES
    n = 2
    # Entity order is deliberately reversed to exercise name-based reordering.
    names = list(reversed(CANONICAL_JOINT_NAMES))
    q = np.tile(np.arange(12, dtype=np.float32), (n,1))
    dq = q + 10
    pose = np.tile([0,0,0,1,0,0,0], (n,1)).astype(np.float64)
    vel = np.tile([0,0,0,1,2,3], (n,1)).astype(np.float64)
    s = compose_sim_state(pose, vel, q, dq, names)
    assert s.shape == (n,30)
    assert np.allclose(s[:,0:3], [1,2,3])
    assert np.allclose(s[:,3:6], [0,0,-1])
    expected_order = [names.index(name) for name in CANONICAL_JOINT_NAMES]
    assert np.array_equal(s[:,6:18], q[:,expected_order])


def test_compose_real_state_feature_order_and_validation():
    n = 4
    s = compose_real_state(np.zeros((n,3)), np.ones((n,3)),
                           np.ones((n,12))*2, np.ones((n,12))*3)
    assert s.shape == (n,30)
    assert np.all(s[:,0:3] == 0)
    assert np.all(s[:,3:6] == 1)
    assert np.all(s[:,6:18] == 2)
    assert np.all(s[:,18:30] == 3)
    with pytest.raises(ValueError):
        compose_real_state(np.zeros((n,2)), np.ones((n,3)),
                           np.ones((n,12)), np.ones((n,12)))


def test_import_real_npz_builds_transitions_and_rejects_time_gaps(tmp_path):
    n = 8
    path = tmp_path / "episode.npz"
    np.savez(path, gyro_body=np.zeros((n,3)), gravity_body=np.tile([0,0,-1],(n,1)),
             joint_pos=np.zeros((n,12)), joint_vel=np.zeros((n,12)),
             timestamps=np.arange(n)/50.0)
    shard = tmp_path / "real.h5"
    result = import_real_npz(path, shard, "quad_000")
    assert result["transitions"] == n-1
    with h5py.File(shard, "r") as f:
        g = f["episodes/quad_000"]
        assert g["obs"].shape == (n-1,30)
        assert g["next_obs"].shape == (n-1,30)
        meta = json.loads(g.attrs["metadata_json"])
        assert meta["action_available"] is False
    bad = tmp_path / "bad.npz"
    np.savez(bad, gyro_body=np.zeros((n,3)), gravity_body=np.zeros((n,3)),
             joint_pos=np.zeros((n,12)), joint_vel=np.zeros((n,12)),
             timestamps=np.array([0,.02,.04,.06,.08,.10,.12,.3]))
    with pytest.raises(ValueError, match="gap"):
        import_real_npz(bad, tmp_path/"bad.h5", "bad")


def test_prepare_sim_shard_preserves_episode_ids_and_projects(tmp_path):
    src, dst = tmp_path/"sim.h5", tmp_path/"shared.h5"
    with h5py.File(src, "w") as f:
        root = f.create_group("episodes")
        g = root.create_group("ep1")
        obs = np.arange(5*44, dtype=np.float32).reshape(5,44)
        g.create_dataset("obs", data=obs)
        g.create_dataset("next_obs", data=obs+1)
        g.attrs["metadata_json"] = json.dumps({"control_dt_seconds": .02})
    # The simulator projection requires raw physical fields and the recorded joint order.
    with h5py.File(src, "a") as f:
        g=f["episodes/ep1"]
        n=5
        g.create_dataset("ground_truth_base_pose_w", data=np.tile([0,0,0,1,0,0,0],(n,1)))
        g.create_dataset("ground_truth_base_velocity_w", data=np.tile([0,0,0,1,2,3],(n,1)))
        g.create_dataset("ground_truth_joint_pos", data=np.zeros((n,12)))
        g.create_dataset("ground_truth_joint_vel", data=np.zeros((n,12)))
        g.create_dataset("next_ground_truth_base_pose_w", data=np.tile([0,0,0,1,0,0,0],(n,1)))
        g.create_dataset("next_ground_truth_base_velocity_w", data=np.tile([0,0,0,1,2,3],(n,1)))
        g.create_dataset("next_ground_truth_joint_pos", data=np.ones((n,12)))
        g.create_dataset("next_ground_truth_joint_vel", data=np.ones((n,12)))
        g.attrs["metadata_json"] = json.dumps({"control_dt_seconds": .02,
            "joint_names_entity_order": __import__("go2_wm.phase11",fromlist=["CANONICAL_JOINT_NAMES"]).CANONICAL_JOINT_NAMES})
    result = prepare_sim_shard(src, dst)
    assert result["episodes"] == 1
    with h5py.File(dst, "r") as f:
        assert f["episodes/ep1/obs"].shape == (5,30)
        assert np.allclose(f["episodes/ep1/obs"][:, :6], np.tile([1,2,3,0,0,-1],(5,1)))
