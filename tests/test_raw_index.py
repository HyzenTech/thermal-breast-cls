import numpy as np
import pandas as pd

from src.raw_index import expected_key, parse_raw_path, read_grid


def test_parse_numbered_and_visit_folders():
    r = parse_raw_path("Sick/330 visit 2/330_ (7).txt")
    assert (r["folder_pid"], r["visit"], r["name_pid"], r["name_tag"], r["image_index"]) == (330, 2, 330, "_", 7)
    r = parse_raw_path("Sick/261/txt/261 (3).txt")
    assert (r["folder_pid"], r["name_pid"], r["image_index"], r["kind"]) == (261, 261, 3, "grid")


def test_parse_info_and_dmr_names():
    assert parse_raw_path("Sick/138/Info.txt")["kind"] == "info"
    r = parse_raw_path("Healthy/2/T0002.1.1.S.2012-10-08.00.txt")
    assert (r["name_pid"], r["name_tag"], r["kind"]) == (2, "dmr", "grid")


def test_expected_key_pasien_zero_is_21():
    row = pd.Series({"name_tag": "pasien", "patient_id": 4, "image_index": 0})
    assert expected_key(row) == (4, "", 21)
    row = pd.Series({"name_tag": "pasien", "patient_id": 4, "image_index": 5})
    assert expected_key(row) == (4, "", 5)
    row = pd.Series({"name_tag": "__", "patient_id": 337, "image_index": 3})
    assert expected_key(row) == (337, "__", 3)


def test_read_grid_both_formats(tmp_path):
    vals = np.round(np.random.default_rng(0).uniform(20, 35, (480, 640)), 2)
    space = tmp_path / "a.txt"
    space.write_text("\n".join(" ".join(f"{v:.2f}" for v in row) for row in vals))
    semi = tmp_path / "b.txt"
    semi.write_text("\n".join(";".join(f"{v:.5f}" for v in row) for row in vals))
    assert np.allclose(read_grid(space), vals, atol=1e-4)
    assert np.allclose(read_grid(semi), vals, atol=1e-4)
