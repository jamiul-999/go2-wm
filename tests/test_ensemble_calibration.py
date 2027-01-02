import numpy as np
import pytest

from go2_wm.ensemble import fit_variance_scale


def test_validation_variance_scale_targets_requested_marginal_coverage():
    rng = np.random.default_rng(42)
    errors = rng.normal(size=(5000, 4)) * np.asarray([0.5, 1.0, 2.0, 0.25])
    variance = np.broadcast_to(np.asarray([0.2, 0.5, 1.5, 0.1]), errors.shape).copy()
    scale = fit_variance_scale(errors, variance, coverage_level=0.90)
    assert scale.shape == (4,)
    assert np.isfinite(scale).all()
    assert (scale > 0).all()
    standardized = np.abs(errors) / np.sqrt(variance * scale[None, :])
    quantiles = np.quantile(standardized, 0.90, axis=0)
    assert np.allclose(quantiles, 1.6448536269514722, atol=1e-6)


def test_validation_variance_scale_rejects_invalid_variance():
    with pytest.raises(ValueError):
        fit_variance_scale(np.zeros((10, 2)), np.zeros((10, 2)))
