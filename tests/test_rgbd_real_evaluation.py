import json

import h5py
import numpy as np
import torch

from go2_wm.cem import run_closed_loop_cem
from go2_wm.data import write_episode
from go2_wm.matched_evaluation import evaluate_matched
from go2_wm.planning import WorldModelPredictor, generate_candidate_population
from go2_wm.real_rgbd import evaluate_real_rgbd, import_real_rgbd_npz
from go2_wm.visual_jepa import (
    ActionPredictor,
    DepthEncoder,
    FusionEncoder,
    RGBDEncoder,
    StateDecoder,
    train_rgbd,
)


def _rgbd_checkpoint(path, model_type="rgbd_action_conditioned_jepa"):
    latent=8
    enc=RGBDEncoder(latent) if model_type.startswith("rgbd") else DepthEncoder(latent)
    payload={"format_version":2 if model_type.startswith("rgbd") else 1,
        "model_type":model_type,"obs_dim":44,"action_dim":3,"latent_dim":latent,
        "obs_mean":np.zeros(44,np.float32),"obs_std":np.ones(44,np.float32),
        "action_mean":np.zeros(3,np.float32),"action_std":np.ones(3,np.float32),
        "mc_dropout_probability":.1,"mc_dropout_samples":2,
        "fusion":FusionEncoder(44,latent).state_dict(),
        "predictor":ActionPredictor(latent,3,.1).state_dict(),
        "decoder":StateDecoder(latent,44).state_dict(),
        "split_manifest":{"splits":{"train":["train"],"validation":["validation"],
            "test_id":["test_id"],"test_ood":["test_ood"]}},
        "preprocessing":{"sync_tolerance_seconds":.051}}
    key="rgbd_encoder" if model_type.startswith("rgbd") else "depth_encoder"
    payload[key]=enc.state_dict()
    torch.save(payload,path)
    return payload


def _write_sim_episode(path,eid,base=0.):
    n=3
    record={"obs":np.full((n,44),base,np.float32),"actions":np.zeros((n,3),np.float32),
        "rewards":np.zeros(n,np.float32),"next_obs":np.full((n,44),base+.1,np.float32),
        "terminated":np.zeros(n,bool),"truncated":np.zeros(n,bool),
        "rgb":np.full((3,8,8,3),100+int(base*10),np.uint8),
        "rgb_timestamps":np.asarray([0.,.1,.2]),
        "depth":np.full((3,8,8),1.+base,np.float32),
        "depth_valid":np.ones((3,8,8),np.uint8),
        "depth_timestamps":np.asarray([0.,.1,.2]),
        "observation_timestamps":np.asarray([0.,.1,.2]),
        "next_observation_timestamps":np.asarray([.01,.11,.21])}
    write_episode(path,eid,record,{"camera_metadata":{"name":"sim camera"}})


def test_depth_checkpoint_remains_loadable_and_rgbd_predictor_runs_cem(tmp_path):
    old=tmp_path/"legacy_depth.pt"; _rgbd_checkpoint(old,"depth_action_conditioned_jepa")
    legacy=WorldModelPredictor("visual_jepa",old,device="cpu")
    hidden=legacy.encode_depth(np.ones((8,8),np.float32))
    delta,reward,_uncertainty,next_hidden=legacy.predict_with_hidden(np.zeros(44),np.zeros(3),hidden)
    assert delta.shape==(1,44) and reward.shape==(1,) and next_hidden.shape==(1,8)

    path=tmp_path/"rgbd.pt"; _rgbd_checkpoint(path)
    predictor=WorldModelPredictor("rgbd_jepa",path,device="cpu")
    hidden=predictor.encode_rgbd(np.full((8,8,3),127,np.uint8),np.ones((8,8),np.float32))
    assert hidden.shape==(8,)
    result=generate_candidate_population(predictor,np.zeros(44,np.float32),np.zeros(3,np.float32),
        n_candidates=8,horizon=2,seed=9,generator="cem",elite_count=2,iterations=1,
        initial_hidden=hidden)
    assert result[0].shape==(8,2,3)
    assert np.isfinite(result[1]).all()


def test_closed_loop_cem_accepts_causal_rgbd_camera_context(tmp_path):
    path=tmp_path/"rgbd.pt"; _rgbd_checkpoint(path)
    predictor=WorldModelPredictor("rgbd_jepa",path,device="cpu")
    class Adapter:
        def reset(self,seed=None):
            return {"obs":np.zeros(44,np.float32),"planner_observation_timestamp":0.,
                "camera_timestamp":0.,"rgb_frame":np.zeros((8,8,3),np.uint8),
                "depth_frame":np.ones((8,8),np.float32),"depth_valid_frame":np.ones((8,8),np.uint8)}
        def step(self,command):
            return {"next_obs":np.zeros(44,np.float32),"reward":0.,"terminated":True,
                "truncated":False,"next_planner_observation_timestamp":.1,
                "camera_timestamp":.1,"rgb_frame":np.zeros((8,8,3),np.uint8),
                "depth_frame":np.ones((8,8),np.float32),"depth_valid_frame":np.ones((8,8),np.uint8)}
    result=run_closed_loop_cem(predictor,Adapter(),max_steps=1,horizon=2,
        population_size=4,elite_count=2,iterations=1,seed=22)
    assert result["steps"]==1
    assert result["transitions"][0]["visual_context_timestamp"]==0.


def test_matched_rgbd_evaluation_reuses_existing_harness(tmp_path):
    shard=tmp_path/"sim.h5"
    for eid in ("train","validation","test_id","test_ood"):
        _write_sim_episode(shard,eid)
    split=tmp_path/"split.json"
    manifest={"splits":{"train":["train"],"validation":["validation"],
        "test_id":["test_id"],"test_ood":["test_ood"]}}
    split.write_text(json.dumps(manifest))
    checkpoint=tmp_path/"rgbd.pt"; _rgbd_checkpoint(checkpoint)
    report=evaluate_matched(shard,split,{"rgbd_jepa":checkpoint},split_name="test_id",horizons=(1,2),rollout_stride=1)
    assert report["models"]["rgbd_jepa"]["one_step"]["transitions"]==3
    assert report["episode_ids"]==["test_id"]


def test_rgbd_training_writes_new_ema_checkpoint_with_hashes_and_preprocessing(tmp_path):
    shard=tmp_path/"training.h5"
    for eid in ("train","validation","test_id"):
        _write_sim_episode(shard,eid)
    split=tmp_path/"split.json"
    split.write_text(json.dumps({"splits":{"train":["train"],"validation":["validation"],
        "test_id":["test_id"]}}))
    checkpoint=tmp_path/"fresh_rgbd.pt"
    result=train_rgbd(shard,split,checkpoint,epochs=1,batch_size=3,latent=8,seed=3,device="cpu")
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    assert result["checkpoint_sha256"]
    assert payload["model_type"]=="rgbd_action_conditioned_jepa"
    assert payload["input_sha256"]["simulation_shard"]
    assert payload["train_episode_ids"]==["train"]
    assert payload["preprocessing"]["depth"]=="metric meters, finite values clamped to [0,5] by DepthEncoder"


def test_real_rgbd_import_and_representation_report_preserve_source_without_fake_state(tmp_path):
    npz=tmp_path/"real_ep.npz"
    depth=np.full((3,8,8),1000.,np.float32); depth[1,0,0]=np.nan
    np.savez(npz,rgb=np.full((3,8,8,3),130,np.uint8),depth=depth,
        rgb_timestamps=np.asarray([0.,.1,.2]),depth_timestamps=np.asarray([.01,.11,.21]),
        measured_velocity=np.zeros((3,3),np.float32),episode_ids=np.asarray(["real-episode-17"]))
    metadata=tmp_path/"meta.json"
    metadata.write_text(json.dumps({"source_dataset":"test/real_go2","license":"apache-2.0",
        "source_url":"https://example.invalid/real","source_revision":"abc123",
        "timestamp_convention":"seconds from episode start",
        "camera_metadata":{"camera":"D435i","fps":10},"depth_encoding":{"unit":"mm","codec":"test"},
        "action_semantics":"measured velocity, not a command"}))
    real=tmp_path/"real.h5"
    result=import_real_rgbd_npz([npz],real,metadata)
    assert result["episode_ids"]==["real-episode-17"]
    with h5py.File(real,"r") as f:
        g=f["episodes/real-episode-17"]
        assert "obs" not in g and "actions" not in g
        assert "measured_velocity" in g
        assert float(g["depth"][0,0,1])==1.0
        assert int(g["depth_valid"][1,0,0])==0
        m=json.loads(g.attrs["metadata_json"])
        assert m["license"]=="apache-2.0" and m["source_revision"]=="abc123"
        assert "not a command" in m["action_semantics"]

    sim=tmp_path/"sim.h5"
    _write_sim_episode(sim,"test_id")
    _write_sim_episode(sim,"test_ood",base=1.)
    split=tmp_path/"split.json"
    split.write_text(json.dumps({"splits":{"test_id":["test_id"],"test_ood":["test_ood"]}}))
    checkpoint=tmp_path/"rgbd.pt"; _rgbd_checkpoint(checkpoint)
    output=tmp_path/"report.json"
    report=evaluate_real_rgbd(sim,split,real,checkpoint,output,device="cpu",max_frames_per_episode=16)
    assert report["evaluation_type"]=="representation_distribution_only"
    assert report["sim_test_id_vs_real"]["count_a"]>0
    assert report["sim_test_ood_vs_real"] is not None
    assert "action-conditioned dynamics" in " ".join(report["limitations"])
    assert output.exists()
