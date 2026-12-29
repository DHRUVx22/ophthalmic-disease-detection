import numpy as np
import pytest
import torch

from retina.config import CLASSES, INPUT_SIZE
from retina.gradcam import gradcam, overlay
from retina.metrics import (calibration_error, fit_temperature, screening_threshold, softmax,
                            summarise)
from retina.models import ARCHITECTURES, build_model, head_parameters
from retina.preprocess import crop_to_retina, decode_rgb, preprocess
from retina.quality import check_quality
from retina.train import augment, to_input


def test_crop_removes_border(fundus):
    h, w = crop_to_retina(fundus).shape[:2]
    assert abs(h - 441) <= 2 and abs(w - 441) <= 2


def test_preprocess_shape_and_black_image(fundus):
    assert preprocess(fundus).shape == (256, 256, 3)
    assert preprocess(np.zeros((300, 400, 3), np.uint8)).shape == (256, 256, 3)


def test_decode_rejects_junk():
    for data in (b"", b"not an image"):
        with pytest.raises(ValueError):
            decode_rgb(data)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forward_and_gradcam(arch):
    model = build_model(arch, pretrained=False).eval()
    x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    assert model(x).shape == (1, len(CLASSES))
    assert head_parameters(model)
    cam = gradcam(model, x)
    assert cam.shape == (INPUT_SIZE, INPUT_SIZE)
    assert 0 <= cam.min() and cam.max() <= 1


def test_overlay_keeps_border_black(fundus):
    out = overlay(fundus, np.ones((50, 50), np.float32))
    assert out[0, 0].sum() == 0


def test_augment_range_and_size():
    out = augment(torch.rand(4, 3, 256, 256))
    assert out.shape == (4, 3, INPUT_SIZE, INPUT_SIZE)
    assert 0 <= out.min() and out.max() <= 1


def test_to_input_same_size_for_training_and_inference():
    batch = torch.randint(0, 256, (2, 256, 256, 3), dtype=torch.uint8)
    assert to_input(batch, True).shape == to_input(batch, False).shape


def test_quality(fundus):
    assert check_quality(fundus)[0]
    assert not check_quality(np.zeros((400, 400, 3), np.uint8))[0]
    assert not check_quality(np.full((400, 400, 3), 128, np.uint8))[0]
    assert not check_quality(fundus[::4, ::4])[0]


def test_perfect_predictions_score_one():
    y = np.repeat(np.arange(4), 10)
    result = summarise(softmax(np.eye(4)[y] * 20), y, groups=np.arange(40))
    assert result["accuracy"] == result["macro_f1"] == result["macro_auc"] == 1
    assert result["screening"]["sensitivity"] == result["screening"]["specificity"] == 1


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 2000)
    guess = np.where(rng.random(2000) < 0.7, y, rng.integers(0, 4, 2000))
    logits = np.eye(4)[guess] * 10
    t = fit_temperature(logits, y)
    assert t > 1
    assert calibration_error(softmax(logits, t), y) < calibration_error(softmax(logits), y)


def test_screening_threshold_reaches_target():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 1000)
    probs = softmax(np.eye(4)[y] * 2 + rng.normal(size=(1000, 4)))
    t = screening_threshold(probs, y)
    assert (1 - probs[y != 3][:, 3] >= t).mean() >= 0.98
