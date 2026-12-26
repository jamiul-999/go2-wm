import pytest

from go2_wm.mjlab_adapter import _validate_domain_overrides
from go2_wm.collect_cli import profile_overrides


def test_domain_override_validation_accepts_physical_and_actuator_ranges():
    overrides = _validate_domain_overrides({
        "body_mass_log_scale_range": [-0.1, 0.1],
        "actuator_kp_scale_range": [0.9, 1.1],
        "actuator_kd_scale_range": [0.8, 1.2],
        "actuator_effort_scale_range": [0.7, 1.0],
        "base_com_ranges": {"0": [-0.01, 0.01]},
    })
    assert overrides["body_mass_log_scale_range"] == (-0.1, 0.1)
    assert overrides["actuator_kp_scale_range"] == (0.9, 1.1)
    assert overrides["actuator_effort_scale_range"] == (0.7, 1.0)


@pytest.mark.parametrize("key,value", [
    ("actuator_kp_scale_range", [0.0, 1.0]),
    ("actuator_kd_scale_range", [-1.0, 1.0]),
    ("actuator_effort_scale_range", [0.5, float("inf")]),
    ("body_mass_log_scale_range", [-0.6, 0.1]),
])
def test_domain_override_validation_rejects_invalid_ranges(key, value):
    with pytest.raises(ValueError):
        _validate_domain_overrides({key: value})


def test_collection_profiles_expose_independent_ood_dynamics_families():
    mass = profile_overrides("ood_mass_scale")
    actuator = profile_overrides("ood_actuator_shift")
    friction = profile_overrides("ood_low_friction")
    assert mass["body_mass_log_scale_range"] == [0.12, 0.12]
    assert actuator["actuator_kp_scale_range"] == [0.65, 0.65]
    assert actuator["actuator_effort_scale_range"] == [0.75, 0.75]
    assert friction["foot_friction_ranges"] == [0.15, 0.25]
    assert friction["actuator_kp_scale_range"] == [1.0, 1.0]
