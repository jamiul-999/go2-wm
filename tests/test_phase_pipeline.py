import numpy as np
from go2_wm.planning import make_candidates, score_candidates
from go2_wm.risk import _features

class DummyPredictor:
    obs_dim = 5
    action_dim = 3

    def predict(self, obs, action):
        state=np.asarray(obs,dtype=np.float32)
        if state.ndim==1: state=state[None,:]
        a=np.asarray(action,dtype=np.float32)
        if a.ndim==1: a=a[None,:]
        reward=-(a[:,0]**2+a[:,1]**2+a[:,2]**2)
        return np.zeros((len(a),state.shape[1]),np.float32),reward,np.full(len(a),.2,np.float32)

def test_candidate_generator_is_reproducible_and_respects_twist_bounds():
    a=make_candidates(np.array([.2,0.,0.]),n=24,horizon=6,seed=9)
    b=make_candidates(np.array([.2,0.,0.]),n=24,horizon=6,seed=9)
    assert a.shape==(24,6,3)
    assert np.array_equal(a,b)
    assert np.all(a[:,:,0]>=-.5) and np.all(a[:,:,0]<=1.)
    assert np.all(a[:,:,1:]>=-.5) and np.all(a[:,:,1:]<=.5)

def test_candidate_scoring_returns_stable_order_and_margin():
    candidates=np.zeros((3,4,3),np.float32)
    candidates[1,:,0]=.2
    candidates[2,:,0]=.4
    order,scores,info,margin=score_candidates(DummyPredictor(),np.zeros(5,np.float32),candidates)
    assert order.shape==(3,)
    assert len(scores)==3 and len(info)==3
    assert np.all(np.isfinite(scores))
    assert margin>=0
    assert all("uncertainty_proxy" in x for x in info)

def test_risk_features_do_not_depend_on_oracle_outcome_fields():
    row={"predicted_margin":.25,"best_predicted_cost":-1.,"obs":[0.1,-0.2,0.3],
         "candidate_scores":[-1.,-.8],"candidate_info":[{"uncertainty_proxy":.1},{"uncertainty_proxy":.4}],
         "oracle":{"candidate_costs":[10.,-100.],"regret":999.},"future_residual":[999.]}
    first=_features(row)
    row["oracle"]={"candidate_costs":[-999.,9000.],"regret":0.}
    row["future_residual"]=[-555.]
    second=_features(row)
    assert first.shape==(7,)
    assert np.array_equal(first,second)


def test_risk_metrics_include_ranking_and_error_rates():
    from go2_wm.risk import _metrics
    y=np.asarray([0,1,0,1],dtype=int)
    p=np.asarray([0.1,0.9,0.2,0.8],dtype=float)
    result=_metrics(y,(p>=0.5).astype(int),p)
    assert result["auroc"]==1.0
    assert result["auprc"]==1.0
    assert result["false_positive_rate"]==0.0
    assert result["false_negative_rate"]==0.0
    assert result["calibration_bins"]

from go2_wm.planning import generate_candidate_population


def test_cem_candidate_population_is_bounded_and_reports_exact_population():
    predictor = DummyPredictor()
    candidates, scores, info, order, margin, meta = generate_candidate_population(
        predictor, np.zeros(5, dtype=np.float32),
        np.asarray([0.2, 0.0, 0.0], dtype=np.float32),
        n_candidates=24, horizon=6, seed=19, generator="cem",
        elite_count=6, iterations=3,
    )
    assert candidates.shape == (24, 6, 3)
    assert scores.shape == (24,)
    assert len(info) == 24
    assert np.array_equal(np.sort(order), np.arange(24))
    assert np.all(candidates[:, :, 0] >= -0.5)
    assert np.all(candidates[:, :, 0] <= 1.0)
    assert np.all(candidates[:, :, 1:] >= -0.5)
    assert np.all(candidates[:, :, 1:] <= 0.5)
    assert np.isfinite(margin) and margin >= 0
    assert meta["generator"] == "cem"
    assert meta["iterations"] == 3
    assert meta["elite_count"] == 6


def test_uniform_candidate_population_remains_available():
    candidates, scores, info, order, margin, meta = generate_candidate_population(
        DummyPredictor(), np.zeros(5, dtype=np.float32),
        np.asarray([0.2, 0.0, 0.0], dtype=np.float32),
        n_candidates=12, horizon=4, seed=21, generator="uniform",
    )
    assert candidates.shape == (12, 4, 3)
    assert len(scores) == len(info) == len(order) == 12
    assert meta["generator"] == "uniform"

from go2_wm.planning import generate_candidate_population


def test_cem_candidate_population_is_bounded_and_reports_exact_population():
    predictor = DummyPredictor()
    candidates, scores, info, order, margin, meta = generate_candidate_population(
        predictor, np.zeros(5, dtype=np.float32),
        np.asarray([0.2, 0.0, 0.0], dtype=np.float32),
        n_candidates=24, horizon=6, seed=19, generator="cem",
        elite_count=6, iterations=3,
    )
    assert candidates.shape == (24, 6, 3)
    assert scores.shape == (24,)
    assert len(info) == 24
    assert np.array_equal(np.sort(order), np.arange(24))
    assert np.all(candidates[:, :, 0] >= -0.5)
    assert np.all(candidates[:, :, 0] <= 1.0)
    assert np.all(candidates[:, :, 1:] >= -0.5)
    assert np.all(candidates[:, :, 1:] <= 0.5)
    assert np.isfinite(margin) and margin >= 0
    assert meta["generator"] == "cem"
    assert meta["iterations"] == 3
    assert meta["elite_count"] == 6


def test_uniform_candidate_population_remains_available():
    candidates, scores, info, order, margin, meta = generate_candidate_population(
        DummyPredictor(), np.zeros(5, dtype=np.float32),
        np.asarray([0.2, 0.0, 0.0], dtype=np.float32),
        n_candidates=12, horizon=4, seed=21, generator="uniform",
    )
    assert candidates.shape == (12, 4, 3)
    assert len(scores) == len(info) == len(order) == 12
    assert meta["generator"] == "uniform"
