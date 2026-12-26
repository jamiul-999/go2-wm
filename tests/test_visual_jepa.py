import numpy as np
import pytest
from go2_wm.visual_jepa import _frame_indices, _image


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



def test_mc_dropout_action_predictor_has_nonzero_reproducible_predictive_spread():
    import torch
    from go2_wm.visual_jepa import ActionPredictor
    model = ActionPredictor(latent=16, action_dim=3, dropout_prob=0.2).eval()
    z = torch.ones(8, 16)
    action = torch.zeros(8, 3)
    torch.manual_seed(11)
    first = torch.stack([model(z, action, mc_dropout=True) for _ in range(5)])
    torch.manual_seed(11)
    second = torch.stack([model(z, action, mc_dropout=True) for _ in range(5)])
    assert torch.equal(first, second)
    assert float(first.std(0, unbiased=False).mean()) > 0.0
