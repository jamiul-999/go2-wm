import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "phase11_extract_quadslam_ros1.py"
SPEC = importlib.util.spec_from_file_location("phase11_quadslam_extractor", SCRIPT)
EXTRACTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXTRACTOR)


class Stamp:
    def to_sec(self):
        return 99.0


def test_projected_gravity_for_identity_orientation_is_down():
    g = EXTRACTOR._gravity_body([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(g, [0.0, 0.0, -1.0])


def test_embedded_low_state_timestamp_takes_precedence():
    class Message:
        time = 12.5
    value, source = EXTRACTOR._message_timestamp(Message(), Stamp())
    assert value == 12.5
    assert source == "LowState.time"


def test_bag_timestamp_is_fallback():
    class Message:
        pass
    value, source = EXTRACTOR._message_timestamp(Message(), Stamp())
    assert value == 99.0
    assert source == "ROS bag record timestamp"


def test_downsample_preserves_aligned_sensor_rows():
    t = np.arange(1000, dtype=np.float64) / 500.0
    arrays = [np.arange(1000)[:, None], np.arange(1000)[:, None] + 1]
    sampled_t, sampled = EXTRACTOR._downsample(t, arrays, 50.0)
    assert len(sampled_t) >= 98
    assert np.all(np.diff(sampled_t) <= 0.021)
    assert np.array_equal(sampled[1] - sampled[0], np.ones_like(sampled[0]))
