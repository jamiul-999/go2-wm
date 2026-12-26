import json
import numpy as np
import pytest
import h5py

from go2_wm.phase11 import (
    project_sim_state, compose_real_state, import_real_npz, prepare_sim_shard,
)


def test_project_sim_state_selects_shared_physical_features():
    x = np.arange(3*44, dtype=np.float32).reshape(3, 44)
    y = project_sim_state(x)
    assert y.shape == (3, 30)
    assert np.array_equal(y[:, :6], x[:, :6])
    assert np.array_equal(y[:, 6:], x[:, 8:32])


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
    result = prepare_sim_shard(src, dst)
    assert result["episodes"] == 1
    with h5py.File(dst, "r") as f:
        assert f["episodes/ep1/obs"].shape == (5,30)
        assert np.array_equal(f["episodes/ep1/obs"][:,6:], np.arange(5*44).reshape(5,44)[:,8:32])
