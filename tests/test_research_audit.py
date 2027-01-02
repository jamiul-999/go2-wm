import h5py
import numpy as np

from go2_wm.data import write_episode
from go2_wm.research_audit import audit_shard


def record():
 n=3
 truncated=np.zeros(n,bool); truncated[-1]=True
 return {"obs":np.zeros((n,44),np.float32),"next_obs":np.zeros((n,44),np.float32),
 "actions":np.zeros((n,3),np.float32),"rewards":np.ones(n,np.float32),
 "terminated":np.zeros(n,bool),"truncated":truncated,
 "depth":np.ones((2,64,64),np.float32),"depth_valid":np.ones((2,64,64),np.uint8),
 "depth_timestamps":np.array([0.,.04]),"observation_timestamps":np.array([0.,.02,.04]),
 "next_observation_timestamps":np.array([.02,.04,.06]),
 "imu_accel":np.zeros((n,3),np.float32),"imu_gyro":np.zeros((n,3),np.float32),
 "imu_timestamps":np.array([0.,.02,.04]),
 "foot_found":np.ones((n,4),bool),"foot_force":np.ones((n,4),np.float32),
 "foot_current_air_time":np.zeros((n,4),np.float32),"foot_last_air_time":np.zeros((n,4),np.float32),
 "foot_current_contact_time":np.ones((n,4),np.float32),"foot_last_contact_time":np.ones((n,4),np.float32)}

def test_all_profiles_have_causal_depth_and_sensor_streams(tmp_path):
 shard=tmp_path/"audit.h5"
 profiles=("train_randomized","ood_low_friction","ood_com_shift","ood_mass_scale","ood_actuator_shift",
 "ood_sensor_noise","ood_observation_delay","ood_joint_position_dropout","ood_rough_terrain","ood_push_disturbance")
 for i,p in enumerate(profiles):
  corr={}
  if p=="ood_sensor_noise": corr={"planner_gyro_noise_std":.1}
  if p=="ood_observation_delay": corr={"planner_observation_delay_steps":3}
  if p=="ood_joint_position_dropout": corr={"planner_dropout_modalities":["joint_position"]}
  meta={"domain_randomization_realized":{"body_mass":[1.]},"rough_terrain":p=="ood_rough_terrain",
  "push_disturbance":p=="ood_push_disturbance","planner_sensor_corruption":corr,
  "simulator_git_commit":"pinned","checkpoint_sha256":"abc",
  "collection_spec":{"profile":p,"metadata":{"split_role":"ood" if p.startswith("ood_") else "id"}}}
  write_episode(shard,f"{p}_{i}",record(),meta)
 result=audit_shard(shard)
 assert result["complete"] and result["episodes"]==10 and result["depth_frames"]==20

def test_rgbd_audit_requires_rgb_and_synchronized_geometry(tmp_path):
 shard=tmp_path/"rgbd.h5"; rec=record(); rec["truncated"][-1]=True
 rec.update({"rgb":np.zeros((2,64,64,3),np.uint8),"rgb_timestamps":np.array([0.,.04])})
 meta={"domain_randomization_realized":{"body_mass":[1.]},"simulator_git_commit":"pinned",
       "checkpoint_sha256":"abc","collection_spec":{"profile":"train_randomized"}}
 write_episode(shard,"id",rec,meta)
 assert audit_shard(shard,profiles=["train_randomized"],modality="rgbd")["complete"]
 rec["rgb_timestamps"]=np.array([0.,.2])
 shard2=tmp_path/"bad_rgbd.h5"
 with h5py.File(shard2,"w") as h5:
  group=h5.create_group("episodes").create_group("id")
  for key,value in rec.items(): group.create_dataset(key,data=value)
  group.attrs["metadata_json"]=__import__("json").dumps(meta)
 report=audit_shard(shard2,profiles=["train_randomized"],modality="rgbd")
 assert not report["complete"] and any("synchronization" in x for x in report["errors"])

def test_audit_fails_when_depth_missing(tmp_path):
 shard=tmp_path/"missing.h5"; rec=record()
 for k in ("depth","depth_valid","depth_timestamps"): rec.pop(k)
 write_episode(shard,"train_randomized_0",rec,{"domain_randomization_realized":{"body_mass":[1.]},
 "collection_spec":{"profile":"train_randomized","metadata":{"split_role":"id"}}})
 result=audit_shard(shard,profiles=["train_randomized"])
 assert not result["complete"] and any("missing depth" in e for e in result["errors"])
