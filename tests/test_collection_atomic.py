import json

import h5py
import numpy as np
import pytest

from go2_wm.collector import collect_batch
from go2_wm.data import list_episodes, write_episode


def episode(n=3):
    return {"obs": np.zeros((n, 4), np.float32), "actions": np.zeros((n, 3), np.float32),
            "rewards": np.ones(n, np.float32), "next_obs": np.ones((n, 4), np.float32),
            "terminated": np.zeros(n, bool), "truncated": np.zeros(n, bool)}

class FakeAdapter:
    def __init__(self, seed):
        self.seed, self.obs, self.closed = seed, np.zeros(4, np.float32), False
    def reset(self, seed=None):
        self.obs = np.zeros(4, np.float32)
        return {"obs": self.obs.copy()}
    def step(self, command):
        nxt = self.obs + np.asarray([command[0], command[1], command[2], 0.1], np.float32)
        result = {"next_obs": nxt.copy(), "action": np.asarray(command, np.float32),
            "reward": 1.0, "terminated": False, "truncated": False,
            "high_level_command": np.asarray(command, np.float32),
            "low_level_action": np.zeros(12, np.float32), "policy_action_raw": np.ones(12, np.float32),
            "sim_timestamp": float(self.seed + self.obs[3]),
            "next_sim_timestamp": float(self.seed + self.obs[3] + 1),
            "ground_truth_joint_pos": np.zeros(12, np.float32),
            "next_ground_truth_joint_pos": np.ones(12, np.float32)}
        self.obs = nxt
        return result
    def metadata(self):
        return {"seed": self.seed, "task": "fake"}
    def close(self):
        self.closed = True

def test_hdf5_pending_group_is_not_reported_as_committed(tmp_path):
    shard=tmp_path/"pending.h5"
    with h5py.File(shard,"w") as h5:
        episodes=h5.create_group("episodes")
        episodes.create_group("_pending_ep-lost").attrs["commit_state"]="pending"
    assert list_episodes(shard)==[]
    write_episode(shard,"ep-ok",episode())
    assert list_episodes(shard)==["ep-ok"]

def test_collector_preserves_high_and_low_level_actions(tmp_path):
    shard,manifest=tmp_path/"data.h5",tmp_path/"data.jsonl"
    result=collect_batch(lambda spec:FakeAdapter(spec["seed"]),
        [{"episode_id":"ep1","seed":4}],shard,
        lambda spec:lambda step:np.asarray([0.1,0,0],np.float32),
        max_steps=3,manifest_path=manifest)
    assert result["episodes_written"]==1
    with h5py.File(shard,"r") as h5:
        group=h5["episodes"]["ep1"]
        assert group["actions"].shape==(3,3)
        assert group["high_level_commands"].shape==(3,3)
        assert group["low_level_actions"].shape==(3,12)
        assert group["policy_actions_raw"].shape==(3,12)
        assert group["ground_truth_joint_pos"].shape==(3,12)
        assert group["next_ground_truth_joint_pos"].shape==(3,12)

def test_collector_repairs_manifest_and_removes_abandoned_staging_group(tmp_path):
    shard,manifest=tmp_path/"data.h5",tmp_path/"data.jsonl"
    specs=[{"episode_id":"ep1","seed":5}]
    collect_batch(lambda spec:FakeAdapter(spec["seed"]),specs,shard,
        lambda spec:lambda step:np.zeros(3,np.float32),max_steps=2,manifest_path=manifest)
    manifest.write_text("")
    with h5py.File(shard,"a") as h5:
        stale=h5["episodes"].create_group("_pending_interrupted")
        stale.attrs["commit_state"]="pending"
    result=collect_batch(lambda spec:pytest.fail("Committed episode must not be recollected"),
        specs,shard,lambda spec:lambda step:np.zeros(3,np.float32),
        max_steps=2,manifest_path=manifest)
    rows=[json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rows)==1 and rows[0]["episode_id"]=="ep1"
    assert rows[0]["recovered_from_hdf5_commit"] is True
    assert rows[0]["collection_spec_fingerprint"]
    assert result["episodes_skipped"]==1
    assert result["recovered_manifest_rows"]==1
    assert result["discarded_pending_groups"]==1

def test_collector_resume_rejects_same_episode_id_with_changed_spec(tmp_path):
    shard=tmp_path/"data.h5"
    spec={"episode_id":"ep1","seed":5,"profile":"nominal"}
    collect_batch(lambda value:FakeAdapter(value["seed"]),[spec],shard,
        lambda value:lambda step:np.zeros(3,np.float32),max_steps=2)
    changed={**spec,"profile":"ood_low_friction"}
    with pytest.raises(ValueError,match="fingerprint"):
        collect_batch(lambda value:pytest.fail("incompatible data must not be skipped"),[changed],shard,
            lambda value:lambda step:np.zeros(3,np.float32),max_steps=2)

def test_collector_resume_rejects_manifest_hdf5_fingerprint_conflict(tmp_path):
    shard,manifest=tmp_path/"data.h5",tmp_path/"data.jsonl"
    spec={"episode_id":"ep1","seed":5}
    collect_batch(lambda value:FakeAdapter(value["seed"]),[spec],shard,
        lambda value:lambda step:np.zeros(3,np.float32),max_steps=2,manifest_path=manifest)
    row=json.loads(manifest.read_text().strip()); row["collection_spec_fingerprint"]="stale"
    manifest.write_text(json.dumps(row)+"\n")
    with pytest.raises(ValueError,match="Manifest/HDF5"):
        collect_batch(lambda value:pytest.fail("manifest conflict must fail"),[spec],shard,
            lambda value:lambda step:np.zeros(3,np.float32),max_steps=2,manifest_path=manifest)

def test_mjlab_adapter_model_state_removes_command_slots():
    from go2_wm.mjlab_adapter import model_observation
    actor=np.arange(47,dtype=np.float32)[None,:]
    result=model_observation({"actor":actor})
    assert result.shape==(44,)
    assert np.array_equal(result,np.concatenate((actor[0,:6],actor[0,9:])))

