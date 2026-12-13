import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from PIL import Image

from src import render
from src.dmrir import choose_source


def _write_grid(path, g, fmt="space"):
    sep, dec = (" ", 2) if fmt == "space" else (";", 5)
    path.write_text("\n".join(sep.join(f"{v:.{dec}f}" for v in row) for row in g) + "\n")


def test_load_grid_rounds_both_formats_to_the_same_values(tmp_path):
    rng = np.random.default_rng(0)
    base = np.round(25 + 10 * rng.random(render.GRID_SHAPE), 2)
    g = base + rng.uniform(-0.004, 0.004, render.GRID_SHAPE)   # 5-decimal detail below 0.005
    for fmt in ["space", "semicolon"]:
        d = tmp_path / fmt / "7"
        d.mkdir(parents=True)
        _write_grid(d / "7 (1).txt", g, fmt)
    rows = [{"source": "raw", "patient_id": 7, "raw_path": "Sick/7/7 (1).txt", "path": "x.png"}]
    a = render.load_grid(rows[0], {"raw_txt_dir": tmp_path / "space"})
    b = render.load_grid(rows[0], {"raw_txt_dir": tmp_path / "semicolon"})
    assert np.array_equal(a, b)                      # precision no longer differs by file format
    assert np.allclose(a, base)
    assert np.allclose(a * 100, np.round(a * 100))


def test_load_grid_returns_none_for_fallback():
    assert render.load_grid({"source": "fallback", "path": "x.png"}, {}) is None


def test_write_scale_replaces_its_own_block(tmp_path):
    cfg = tmp_path / "base.yaml"
    cfg.write_text("paths:\n  a: 1\n")
    s = {"temp_min": 20.0, "temp_max": 36.0, "pct_lo_c": 20.4, "pct_hi_c": 35.6, "n_images": 10}
    render.write_scale(cfg, s)
    render.write_scale(cfg, {**s, "temp_max": 37.0})
    text = cfg.read_text()
    assert text.count("render:") == 1 and "temp_max: 37.0" in text and text.startswith("paths:\n  a: 1\n")


def test_fallback_inverts_jet_and_refuses_other_palettes(tmp_path):
    u = np.tile(np.linspace(0, 1, 640), (480, 1))
    jet = (colormaps["jet"](u)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(jet).save(tmp_path / "jet.png")
    out = render.fallback_unit(tmp_path / "jet.png")
    assert out.shape == render.GRID_SHAPE and np.abs(out - u).max() < 0.02   # 8-bit jet colours repeat across ~3 of 256 steps
    grey = np.stack([(u * 255).astype(np.uint8)] * 3, -1)
    Image.fromarray(grey).save(tmp_path / "grey.png")
    with pytest.raises(ValueError):
        render.fallback_unit(tmp_path / "grey.png")


def test_rendered_stem_is_unique_and_flat():
    a = render.rendered_stem("Training/Healthy/pasien_1_Healthy_3.txt.png")
    b = render.rendered_stem("Validation/Healthy/pasien_1_Healthy_3.txt.png")
    assert a != b and "/" not in a and " " not in render.rendered_stem("Testing/Sick/12 (3).png")


def test_choose_source_prefers_drive_then_dmrir():
    m = pd.DataFrame({"match_ok": [True, False, False, True],
                      "dmrir_path": ["1/a.tiff", "1/b.tiff", "", ""]})
    assert choose_source(m).source.tolist() == ["raw", "dmrir", "fallback", "raw"]
