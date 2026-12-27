import numpy as np
import pytest
from go2_wm.visual_jepa import _aligned_rgbd_indices, _frame_indices, _image, RGBDEncoder


def test_visual_frame_alignment_is_causal():
    t=np.asarray([0.0,0.1,0.2,0.3])
    q=np.asarray([0.0,0.19,0.2,0.31])
    ix=_frame_indices(t,q,"episode")
    assert ix.tolist()==[0,1,2,3]
    assert np.all(t[ix]<=q)


def test_visual_frame_alignment_requires_a_reset_frame():
    with pytest.raises(ValueError,match="missing causal depth frame"):
        _frame_indices([0.1,0.2],[0.0],"episode")


def test_depth_image_shapes():
    assert _image(np.zeros((3,64,64,1))).shape==(3,64,64)
    with pytest.raises(ValueError): _image(np.zeros((64,64)))


def test_rgbd_alignment_uses_only_causal_frames_and_checks_synchronization():
    rgb=np.asarray([0.0,.10,.20]); depth=np.asarray([.01,.11,.21])
    ri,di=_aligned_rgbd_indices(rgb,depth,[.115,.205],"ep",sync_tolerance=.051)
    assert ri.tolist()==[1,2] and di.tolist()==[1,1]
    assert np.all(rgb[ri] <= np.asarray([.115,.205]))
    assert np.all(depth[di] <= np.asarray([.115,.205]))
    with pytest.raises(ValueError,match="synchronization tolerance"):
        _aligned_rgbd_indices(rgb,depth,[.10],"ep",sync_tolerance=.02)


def test_rgbd_encoder_masks_invalid_depth_without_reconstructing_pixels():
    import torch
    model=RGBDEncoder(latent=8).eval()
    rgb=torch.zeros(2,3,16,16)
    depth=torch.full((2,16,16),float("nan")); valid=torch.zeros_like(depth)
    with torch.no_grad(): z=model(rgb,depth,valid)
    assert z.shape==(2,8) and torch.isfinite(z).all()



def test_mc_dropout_action_predictor_has_nonzero_reproducible_predictive_spread():
    import torch
    from go2_wm.visual_jepa import ActionPredictor
    model = ActionPredictor(latent=16, action_dim=3, dropout_prob=0.2).eval()
    z = torch.ones(8, 16)
    action = torch.zeros(8, 3)
    torch.manual_seed(11)
    a = torch.stack([model(z, action, mc_dropout=True) for _ in range(5)])
    torch.manual_seed(11)
    b = torch.stack([model(z, action, mc_dropout=True) for _ in range(5)])
    assert torch.equal(a, b)
    assert float(a.std(0, unbiased=False).mean()) > 0.0



def test_rgbd_episode_dataset_reads_asynchronous_causal_streams_and_invalid_mask(tmp_path):
    import h5py
    import torch
    from go2_wm.visual_jepa import VisualEpisodeDataset
    shard=tmp_path/"rgbd.h5"
    with h5py.File(shard,"w") as f:
        root=f.create_group("episodes"); g=root.create_group("ep")
        g.create_dataset("obs",data=np.zeros((2,44),np.float32))
        g.create_dataset("actions",data=np.zeros((2,3),np.float32))
        g.create_dataset("next_obs",data=np.ones((2,44),np.float32))
        g.create_dataset("rewards",data=np.zeros(2,np.float32))
        g.create_dataset("observation_timestamps",data=[.12,.22])
        g.create_dataset("next_observation_timestamps",data=[.13,.23])
        g.create_dataset("rgb",data=np.full((3,8,8,3),128,np.uint8))
        g.create_dataset("rgb_timestamps",data=[0.,.1,.2])
        d=np.ones((3,8,8),np.float32); d[1,0,0]=0.
        g.create_dataset("depth",data=d); g.create_dataset("depth_valid",data=(d>0).astype(np.uint8))
        g.create_dataset("depth_timestamps",data=[.01,.11,.21])
    ds=VisualEpisodeDataset(shard,["ep"],"rgbd",sync_tolerance=.051)
    try:
        ob,ac,nob,rew,rgb,depth,valid,nrgb,ndep,nvalid=ds[0]
        assert rgb.shape==(3,8,8) and torch.all((rgb>=0)&(rgb<=1))
        assert float(depth[0,0])==0.0 and float(valid[0,0])==0.0
        assert float(valid.mean())<1.0
        assert rgb.dtype==torch.float32
    finally: ds.close()


def test_rgbd_dataset_rejects_missing_rgb_modality(tmp_path):
    import h5py
    from go2_wm.visual_jepa import VisualEpisodeDataset
    shard=tmp_path/"missing.h5"
    with h5py.File(shard,"w") as f:
        g=f.create_group("episodes").create_group("ep")
        g.create_dataset("obs",data=np.zeros((1,44)))
        g.create_dataset("actions",data=np.zeros((1,3)))
        g.create_dataset("next_obs",data=np.zeros((1,44)))
        g.create_dataset("rewards",data=np.zeros(1))
        g.create_dataset("depth",data=np.ones((1,8,8)))
        g.create_dataset("depth_timestamps",data=[0.])
        g.create_dataset("observation_timestamps",data=[0.])
        g.create_dataset("next_observation_timestamps",data=[0.])
    with pytest.raises(ValueError,match="missing"):
        VisualEpisodeDataset(shard,["ep"],"rgbd")

