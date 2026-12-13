"""Build data/manifest.csv: one row per BC3 image.

Usage: python -m src.manifest [--data-root data/BC3] [--out data/manifest.csv]
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd
from PIL import Image

from src.labels import LABEL3, LABEL3_TO_LABEL2

SPLITS = ["Training", "Validation", "Testing"]

# Observed BC3 file name forms (see docs/data_audit.md):
#   pasien_4_Healthy_3.txt.png        -> patient 4, image 3
#   312(1)txt.png  /  316 (9)txt.png  -> patient 312, image 1 / patient 316, image 9
#   330_ (18)txt.png, 337__ (10)txt.png, 381_ (12).png
#   361_visitdua (5)txt.png           -> patient 361, second visit ("visit dua")
_PASIEN = re.compile(r"^pasien_(?P<pid>\d+)_(?P<cls>[A-Za-z]+)_(?P<idx>\d+)\.txt\.png$")
_NUMBERED = re.compile(r"^(?P<pid>\d+)(?P<tag>_visitdua|_+)?\s?\((?P<idx>\d+)\)(?:txt)?\.png$")


def parse_filename(name: str) -> dict:
    """Return patient_id, visit tag and image index parsed from a BC3 file name.

    Raises ValueError for a name that matches no known pattern, so a new form
    is never silently given a wrong patient.
    """
    m = _PASIEN.match(name)
    if m:
        return {"patient_id": int(m["pid"]), "name_tag": "pasien", "image_index": int(m["idx"])}
    m = _NUMBERED.match(name)
    if m:
        tag = m["tag"] or ""
        return {"patient_id": int(m["pid"]), "name_tag": tag, "image_index": int(m["idx"])}
    raise ValueError(f"Unrecognised BC3 file name: {name!r}")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(data_root: str | Path) -> pd.DataFrame:
    data_root = Path(data_root)
    rows = []
    for split in SPLITS:
        for label3 in LABEL3:
            folder = data_root / split / label3
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing folder: {folder}")
            for path in sorted(folder.iterdir()):
                if not path.is_file():
                    continue
                with Image.open(path) as im:
                    width, height = im.size
                    mode = im.mode
                parsed = parse_filename(path.name)
                rows.append(
                    {
                        "path": path.relative_to(data_root).as_posix(),
                        "split": split,
                        "label3": label3,  # Benign/Malignant are proxy labels
                        "label2": LABEL3_TO_LABEL2[label3],
                        "width": width,
                        "height": height,
                        "mode": mode,
                        "sha256": sha256_of(path),
                        "patient_id": parsed["patient_id"],
                        "name_tag": parsed["name_tag"],
                        "image_index": parsed["image_index"],
                    }
                )
    # Anything that is not in a split/class folder would be missed above: count it.
    all_files = [p for p in data_root.rglob("*") if p.is_file()]
    if len(all_files) != len(rows):
        listed = {r["path"] for r in rows}
        extra = [p.relative_to(data_root).as_posix() for p in all_files
                 if p.relative_to(data_root).as_posix() not in listed]
        raise RuntimeError(f"{len(extra)} files outside split/class folders, e.g. {extra[:5]}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/BC3")
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()
    df = build_manifest(args.data_root)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
