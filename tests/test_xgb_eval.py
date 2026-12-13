import numpy as np
import pytest

from src.evaluate import bootstrap_macro_f1, score
from src.xgb import keras_params, keras_transform, load_rgb

IDENTITY = {"theta": 0.0, "tx": 0.0, "ty": 0.0, "shear": 0.0, "zx": 1.0, "zy": 1.0,
            "flip_h": False, "flip_v": False, "brightness": 1.0}


def _img(h=32, w=48):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (h, w, 3)).astype(np.float32)
    x[0, 0] = 255.0                      # max is 255, so the brightness step's rescale is a no-op
    return x


def test_identity_transform_changes_nothing():
    x = _img()
    assert np.array_equal(keras_transform(x, IDENTITY), x)


def test_flips_and_brightness():
    x = _img()
    assert np.array_equal(keras_transform(x, {**IDENTITY, "flip_h": True}), x[:, ::-1])
    assert np.array_equal(keras_transform(x, {**IDENTITY, "flip_v": True}), x[::-1])
    dark = keras_transform(x, {**IDENTITY, "brightness": 0.5})
    assert abs(dark.mean() - 0.5 * x.mean()) < 1.0


def test_shift_moves_rows_by_tx():
    x = _img()
    out = keras_transform(x, {**IDENTITY, "tx": 3.0})     # output row r reads input row r + 3
    assert np.array_equal(out[:-3], x[3:])


def test_keras_params_respect_ranges():
    aug = {"rotation_deg": 40, "width_shift": 0.3, "height_shift": 0.3, "shear_deg": 0.3, "zoom": [0.7, 1.3],
           "hflip": True, "vflip": True, "brightness": [0.7, 1.3]}
    rng = np.random.default_rng(1)
    ps = [keras_params(rng, aug, 224, 224) for _ in range(500)]
    assert max(abs(p["theta"]) for p in ps) <= 40 and max(abs(p["tx"]) for p in ps) <= 0.3 * 224
    assert all(0.7 <= p["zx"] <= 1.3 and 0.7 <= p["zy"] <= 1.3 for p in ps)
    assert any(p["zx"] != p["zy"] for p in ps)                         # per-axis zoom
    assert 0.35 < np.mean([p["flip_h"] for p in ps]) < 0.65


def test_load_rgb_drops_alpha_and_resizes(tmp_path):
    from PIL import Image
    rgba = np.zeros((60, 80, 4), np.uint8)
    rgba[..., 0], rgba[..., 3] = 200, 10
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a.png")
    out = load_rgb(tmp_path / "a.png", 224)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8 and (out[..., 0] == 200).all()


def test_score_three_and_two_classes():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    proba = np.eye(3)[p] * 0.8 + 0.2 / 3
    m = score(y, p, proba, ["H", "B", "M"])
    assert m["accuracy"] == pytest.approx(4 / 6) and m["confusion"][0] == [1, 1, 0] and "auc" in m
    b = score([0, 0, 1, 1], [0, 1, 1, 1], None, ["Healthy", "Sick"])
    assert b["sensitivity"] == 1.0 and b["specificity"] == 0.5


def test_bootstrap_resamples_patients():
    y = np.array([0, 0, 1, 1, 2, 2] * 5)
    lo, hi = bootstrap_macro_f1(y, y, np.repeat(np.arange(15), 2), 3, draws=50)
    assert lo == hi == 1.0
