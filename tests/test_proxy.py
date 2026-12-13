"""Left-right temperature difference used to check the proxy labels."""
import numpy as np

from src.proxy import lr_difference


def test_symmetric_image_has_no_difference():
    rng = np.random.default_rng(0)
    half = rng.uniform(25, 34, size=(480, 320)).astype(np.float32)
    d, a = lr_difference(np.concatenate([half, half[:, ::-1]], axis=1))
    assert abs(d) < 1e-5 and a < 1e-5


def test_warmer_left_side_is_positive():
    g = np.full((480, 640), 30.0, dtype=np.float32)
    g[:, :320] += 1.0
    g[: int(0.45 * 480)] = 20.0                    # outside the chest band: ignored
    d, a = lr_difference(g + np.linspace(0, 0.01, 640, dtype=np.float32))
    assert 0.9 < d < 1.1 and a == abs(d)


def test_info_temperature_parsing_accepts_comma_decimal():
    from src.dmr_info import _temp
    lines = ["ID: 1", "Average temp Left Breast:30,15°C", "Average temp Right Breast:31.40°C "]
    assert _temp(lines, "left") == 30.15 and _temp(lines, "right") == 31.40
