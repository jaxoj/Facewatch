import numpy as np

from vigil.config import ThermalConfig
from vigil.thermal.detector import BlobPersonDetector, _to_u8


def test_to_u8_uint8_unchanged():
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert _to_u8(image).dtype == np.uint8
    assert np.array_equal(_to_u8(image), image)


def test_to_u8_16bit_ramp_monotonic():
    ramp = np.arange(10000, dtype=np.uint16).reshape(100, 100)
    result = _to_u8(ramp)
    assert result[0, 0] <= result[-1, -1]


def test_blob_aspect_filter():
    cfg = ThermalConfig(
        threshold_c=20,
        sensor_max_c=40,
        use_background_sub=False,
        min_blob_px=100,
        max_blob_px=10000,
    )
    detector = BlobPersonDetector(cfg)
    wide = np.zeros((100, 200), np.uint8)
    wide[40:60, 20:180] = 255
    assert detector.detect(wide) == []
    tall = np.zeros((100, 100), np.uint8)
    tall[10:90, 40:60] = 255
    assert len(detector.detect(tall)) == 1
