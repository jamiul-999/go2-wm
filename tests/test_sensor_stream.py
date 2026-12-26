import numpy as np
import pytest

from go2_wm.sensor_stream import PlannerObservationStream


def test_noise_is_reproducible_and_limited_to_selected_groups():
    obs = np.ones(44, dtype=np.float32)
    first = PlannerObservationStream(gyro_noise_std=0.1, joint_position_noise_std=0.02)
    second = PlannerObservationStream(gyro_noise_std=0.1, joint_position_noise_std=0.02)
    out_a, time_a = first.reset(obs, 0.0, seed=7)
    out_b, time_b = second.reset(obs, 0.0, seed=7)
    assert np.array_equal(out_a, out_b)
    assert time_a == time_b == 0.0
    assert np.array_equal(out_a[3:8], obs[3:8])
    assert np.array_equal(out_a[20:], obs[20:])
    assert not np.array_equal(out_a[:3], obs[:3])
    assert not np.array_equal(out_a[8:20], obs[8:20])


def test_delay_and_dropout_return_source_timestamps():
    obs = np.arange(44, dtype=np.float32)
    stream = PlannerObservationStream(delay_steps=2, dropout_modalities=("joint_position",))
    out0, t0 = stream.reset(obs, 0.0, seed=10)
    out1, t1 = stream.push(obs + 1, 0.02)
    out2, t2 = stream.push(obs + 2, 0.04)
    out3, t3 = stream.push(obs + 3, 0.06)
    assert (t0, t1, t2, t3) == (0.0, 0.0, 0.0, 0.02)
    assert np.array_equal(out0, out1) and np.array_equal(out1, out2)
    assert np.all(out3[8:20] == 0.0)
    assert np.all(out3[:8] == obs[:8] + 1)


@pytest.mark.parametrize("kwargs", [
    {"gyro_noise_std": -1.0},
    {"joint_position_noise_std": float("inf")},
    {"delay_steps": -1},
    {"dropout_modalities": ("camera",)},
])
def test_invalid_corruption_settings_raise(kwargs):
    with pytest.raises(ValueError):
        PlannerObservationStream(**kwargs)
