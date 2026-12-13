"""Phase 3 pieces that need no data or GPU: augmentation, input shape, thresholds, class weights, model."""
import numpy as np
import torch

from src.data import augment, to_input
from src.models import pooled_features, resnet50_classifier
from src.train import class_weights, predict_labels

AUG = {"hflip": True, "rotation_deg": 10, "translate": 0.05, "scale": [0.95, 1.05], "brightness": 0.1}


def test_augment_identity_when_switched_off():
    x = torch.rand(4, 1, 32, 32)
    off = {"hflip": False, "rotation_deg": 0, "translate": 0.0, "scale": [1.0, 1.0], "brightness": 0.0}
    assert torch.allclose(augment(x, off, torch.Generator().manual_seed(0)), x, atol=1e-5)


def test_augment_shape_range_and_seed():
    x = torch.rand(8, 1, 32, 32)
    a = augment(x, AUG, torch.Generator().manual_seed(1))
    b = augment(x, AUG, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
    assert torch.equal(a, b)                       # same seed, same draw
    assert not torch.allclose(a, x)


def test_augment_flip_only_mirrors():
    x = torch.rand(64, 1, 16, 16)
    flip = {"hflip": True, "rotation_deg": 0, "translate": 0.0, "scale": [1.0, 1.0], "brightness": 0.0}
    a = augment(x, flip, torch.Generator().manual_seed(0))
    same = torch.isclose(a, x, atol=1e-5).flatten(1).all(1)
    mirrored = torch.isclose(a, x.flip(-1), atol=1e-5).flatten(1).all(1)
    assert bool((same | mirrored).all()) and 10 < int(mirrored.sum()) < 54


def test_to_input_three_channels():
    x = torch.full((2, 1, 8, 8), 0.5)
    y = to_input(x, 0.5, 0.25)
    assert y.shape == (2, 3, 8, 8) and torch.allclose(y, torch.zeros_like(y))


def test_predict_labels_threshold_and_argmax():
    p2 = np.array([[0.6, 0.4], [0.5, 0.5], [0.2, 0.8]])
    assert predict_labels(p2, 0.5).tolist() == [0, 1, 1]
    assert predict_labels(p2, 0.9).tolist() == [0, 0, 0]
    p3 = np.array([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
    assert predict_labels(p3, 0.5).tolist() == [2, 0]


def test_class_weights_balanced():
    w = class_weights(np.array([0] * 10 + [1] * 20), 2)
    assert np.allclose(w.numpy(), [1.5, 0.75])     # n / (k * count): rarer class weighs more


def test_resnet_head_and_pooled_features():
    m = resnet50_classifier(2, weights=None).eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        assert m(x).shape == (2, 2)
    f = pooled_features(m, x)
    assert f.shape == (2, 2048) and isinstance(m.fc, torch.nn.Linear)   # head restored
