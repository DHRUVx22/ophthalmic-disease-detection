import cv2
import numpy as np
import pytest
import torch

from retina.models import build_model, save_checkpoint
from retina.predict import Predictor


@pytest.fixture
def fundus():
    """A drawn stand-in for a fundus photo: orange disc, bright optic disc, a few vessels."""
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(img, (320, 240), 220, (190, 95, 40), -1)
    cv2.circle(img, (410, 235), 30, (250, 215, 150), -1)
    for end in ((200, 90), (190, 380), (300, 60), (320, 430)):
        cv2.line(img, (410, 235), end, (110, 30, 20), 4)
    return img


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("models") / "small_cnn.pt"
    save_checkpoint(path, build_model("small_cnn"), "small_cnn", temperature=1.3)
    return path


@pytest.fixture(scope="session")
def predictor(checkpoint):
    return Predictor(checkpoint, device=torch.device("cpu"))
