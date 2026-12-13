"""Phase 2: frozen ImageNet CNN features + XGBoost, rebuilt from refs/xgboost-resnet50.ipynb.

    python -m src.xgb features      # val/test once, plus one augmented train pass per seed
    python -m src.xgb train         # XGBoost per backbone and seed, scored on val and test
    python -m src.xgb report        # results/reproduce.md from results/runs.csv

What is copied from the Keras notebook: image loading (3-channel colour, alpha dropped, bilinear
resize to 224 x 224 without antialiasing), one augmented pass over the training images with
the ImageDataGenerator settings and its order of operations, the last conv block flattened
(7 x 7 x 2048 = 100,352 numbers, channels last), and the XGBoost settings.
What cannot be copied: Keras' ImageNet weights and its caffe-style preprocessing (BGR, mean
subtraction). torchvision's weights are used with their own normalisation instead.

Benign and Malignant are proxy labels (src/labels.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy import ndimage

from src.evaluate import bootstrap_macro_f1, score
from src.labels import LABEL3, LABEL3_TO_IDX
from src.utils import REPO_ROOT, load_config, log_run, set_seed

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- images

def load_rgb(path: Path, size: int = 224) -> np.ndarray:
    """cv2.imread(IMREAD_COLOR) + cv2.resize(INTER_LINEAR): RGB uint8, alpha dropped, no antialiasing."""
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    t = torch.from_numpy(a).permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=False)
    return t[0].permute(1, 2, 0).round().clamp(0, 255).numpy().astype(np.uint8)


def keras_params(rng: np.random.Generator, aug: dict, h: int, w: int) -> dict:
    """ImageDataGenerator.get_random_transform for the notebook's settings."""
    z = aug["zoom"]
    return {
        "theta": rng.uniform(-aug["rotation_deg"], aug["rotation_deg"]),
        "tx": rng.uniform(-aug["height_shift"], aug["height_shift"]) * h,
        "ty": rng.uniform(-aug["width_shift"], aug["width_shift"]) * w,
        "shear": rng.uniform(-aug["shear_deg"], aug["shear_deg"]),
        "zx": rng.uniform(z[0], z[1]),
        "zy": rng.uniform(z[0], z[1]),
        "flip_h": bool(aug["hflip"] and rng.random() < 0.5),
        "flip_v": bool(aug["vflip"] and rng.random() < 0.5),
        "brightness": rng.uniform(*aug["brightness"]),
    }


def keras_transform(x: np.ndarray, p: dict) -> np.ndarray:
    """ImageDataGenerator.apply_transform on an H x W x 3 float image (0-255):
    affine (rotation, shift, shear, zoom; output coords -> input coords, about the centre,
    linear interpolation, nearest fill), then flips, then the brightness shift via PIL."""
    h, w = x.shape[:2]
    th, sh = np.deg2rad(p["theta"]), np.deg2rad(p["shear"])
    m = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    m = m @ np.array([[1, 0, p["tx"]], [0, 1, p["ty"]], [0, 0, 1]])
    m = m @ np.array([[1, -np.sin(sh), 0], [0, np.cos(sh), 0], [0, 0, 1]])
    m = m @ np.array([[p["zx"], 0, 0], [0, p["zy"], 0], [0, 0, 1]])
    ox, oy = h / 2 + 0.5, w / 2 + 0.5
    m = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]]) @ m @ np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1]])
    x = np.stack([ndimage.affine_transform(x[..., c], m[:2, :2], m[:2, 2], order=1, mode="nearest")
                  for c in range(x.shape[2])], axis=-1)
    if p["flip_h"]:
        x = x[:, ::-1]
    if p["flip_v"]:
        x = x[::-1]
    # apply_brightness_shift(scale=True): array_to_img rescales to 0-255 by the max, PIL enhances,
    # img_to_array gives float back
    x = x + max(-x.min(), 0)
    if x.max() != 0:
        x = x / x.max() * 255
    img = ImageEnhance.Brightness(Image.fromarray(x.astype(np.uint8))).enhance(p["brightness"])
    return np.asarray(img, dtype=np.float32)


# --------------------------------------------------------------------------- features

def backbone(name: str, weights: str, device: str) -> torch.nn.Module:
    """Convolutional part only: ResNet50 -> 2048 x 7 x 7, VGG16 -> 512 x 7 x 7 (block5_pool)."""
    import torchvision.models as tvm
    if name == "resnet50":
        net = tvm.resnet50(weights=weights)
        net = torch.nn.Sequential(*list(net.children())[:-2])      # drop avgpool and fc
    elif name == "vgg16":
        net = tvm.vgg16(weights=weights).features
    else:
        raise ValueError(name)
    return net.eval().to(device)


@torch.no_grad()
def extract(net, images: np.ndarray, device: str, batch: int = 32) -> np.ndarray:
    """images: N x 224 x 224 x 3 float (0-255) -> N x (7*7*C) float32, flattened channels last like Keras."""
    out = []
    for i in range(0, len(images), batch):
        t = torch.from_numpy(np.ascontiguousarray(images[i:i + batch])).permute(0, 3, 1, 2).float() / 255.0
        t = ((t - IMAGENET_MEAN) / IMAGENET_STD).to(device)
        f = net(t).permute(0, 2, 3, 1).flatten(1)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out)


def split_frame(cfg) -> pd.DataFrame:
    s = pd.read_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / f"{cfg['data']['split_version']}.csv")
    s["y"] = s.label3.map(LABEL3_TO_IDX)
    return s


def feature_path(cfg, name: str) -> Path:
    d = REPO_ROOT / cfg["paths"]["features_dir"] / cfg["experiment"]
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.npy"


def make_features(cfg) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    s = split_frame(cfg)
    root = REPO_ROOT / cfg["paths"]["data_root"]
    size, fcfg = cfg["data"]["image_size"], cfg["features"]
    imgs = {p: load_rgb(root / p, size) for p in s.path}
    for name in fcfg["backbones"]:
        net = backbone(name, fcfg["weights"], device)
        for part in ["Validation", "Testing"]:
            out = feature_path(cfg, f"{name}_{part}")
            if not out.exists():
                rows = s[s.split == part]
                np.save(out, extract(net, np.stack([imgs[p] for p in rows.path]).astype(np.float32), device,
                                     fcfg["batch_size"]))
        train = s[s.split == "Training"]
        for seed in cfg["seeds"]:
            out = feature_path(cfg, f"{name}_Training_seed{seed}")
            if out.exists():
                continue
            rng = np.random.default_rng(seed)
            aug = np.stack([keras_transform(imgs[p].astype(np.float32),
                                            keras_params(rng, fcfg["augment"], size, size)) for p in train.path])
            np.save(out, extract(net, aug, device, fcfg["batch_size"]))
        print(f"{name}: features saved to {feature_path(cfg, '').parent}")


# --------------------------------------------------------------------------- XGBoost

def train_and_score(cfg, name: str, seed: int) -> dict:
    import xgboost
    set_seed(seed)
    s = split_frame(cfg)
    parts = {p: s[s.split == p].reset_index(drop=True) for p in ["Training", "Validation", "Testing"]}
    # Native API with a plain DMatrix: with device=cuda the quantile sketch is built on the GPU.
    # The sklearn wrapper (and QuantileDMatrix from host arrays) sketches 100,352 features on the
    # host and ran this 9 GB machine out of memory (peak 6-9 GB vs 2.8 GB here).
    # Same model: multi:softprob with the notebook's settings.
    x = dict(cfg["xgb"])
    params = {"objective": "multi:softprob", "num_class": len(LABEL3), "eta": x.pop("learning_rate"),
              "alpha": x.pop("reg_alpha"), "lambda": x.pop("reg_lambda"), "seed": seed,
              "device": "cuda" if torch.cuda.is_available() else "cpu",
              "eval_metric": ["mlogloss", "merror"], **{k: v for k, v in x.items() if k != "n_estimators"}}
    mmap = lambda part: np.load(feature_path(cfg, part), mmap_mode="r")   # noqa: E731
    d_tr = xgboost.DMatrix(mmap(f"{name}_Training_seed{seed}"), parts["Training"].y)
    d_va = xgboost.DMatrix(mmap(f"{name}_Validation"), parts["Validation"].y)
    curve: dict = {}
    booster = xgboost.train(params, d_tr, num_boost_round=x["n_estimators"], evals=[(d_va, "validation")],
                            evals_result=curve, verbose_eval=False)
    metrics = {"train_accuracy": float((booster.predict(d_tr).argmax(1) == parts["Training"].y).mean())}
    pred_dir = REPO_ROOT / cfg["paths"]["results_dir"] / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    # test is opened once, here, after the model is fixed
    d_te = xgboost.DMatrix(mmap(f"{name}_Testing"), parts["Testing"].y)
    for part, dm in [("Validation", d_va), ("Testing", d_te)]:
        proba = booster.predict(dm)
        pred = proba.argmax(1)
        d = parts[part]
        m = score(d.y, pred, proba, LABEL3)
        if part == "Testing":
            m["macro_f1_ci95"] = bootstrap_macro_f1(d.y, pred, d.patient_id, len(LABEL3),
                                                    cfg["eval"]["bootstrap_draws"], cfg["eval"]["bootstrap_ci"], seed)
        metrics["val" if part == "Validation" else "test"] = m
        pd.DataFrame({"path": d.path, "patient_id": d.patient_id, "true": d.label3,
                      "pred": [LABEL3[i] for i in pred], **{f"p_{c}": proba[:, i] for i, c in enumerate(LABEL3)}}
                     ).to_csv(pred_dir / f"{cfg['experiment']}_{name}_xgb_seed{seed}_{part}.csv", index=False)
    metrics["curve_val_merror_last"] = float(curve["validation"]["merror"][-1])
    (pred_dir / f"{cfg['experiment']}_{name}_xgb_seed{seed}_curve.json").write_text(json.dumps(curve))
    log_run(cfg["experiment"], f"{name}+xgb", seed, cfg["data"]["split_version"], metrics,
            notes="frozen ImageNet features (torchvision), Keras-style augmentation, notebook XGBoost settings; "
                  "Benign/Malignant are proxy labels")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "train", "report"])
    ap.add_argument("--config", default="reproduce")
    ap.add_argument("--backbones", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", help="train only these seeds (one process per seed keeps memory low)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = args.backbones or cfg["features"]["backbones"]
    if args.cmd == "features":
        cfg["features"]["backbones"] = names
        make_features(cfg)
    elif args.cmd == "train":
        for name in names:
            for seed in args.seeds or cfg["seeds"]:
                m = train_and_score(cfg, name, seed)
                print(f"{name} seed {seed}: train acc {m['train_accuracy']:.3f} | val acc {m['val']['accuracy']:.3f} "
                      f"F1 {m['val']['macro_f1']:.3f} | test acc {m['test']['accuracy']:.3f} "
                      f"F1 {m['test']['macro_f1']:.3f} per-class {json.dumps({k: round(v, 2) for k, v in m['test']['f1'].items()})}")
    elif args.cmd == "report":
        from src.reproduce_report import write_report
        write_report(cfg)


if __name__ == "__main__":
    main()
