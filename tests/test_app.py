import io

import cv2
import pytest

from app.server import create_app
from retina.config import CLASSES


@pytest.fixture(scope="module")
def client(predictor):
    return create_app(predictor).test_client()


def png(img):
    return io.BytesIO(cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes())


def test_pages(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json["classes"] == CLASSES


def test_predict(client, fundus):
    r = client.post("/api/predict", data={"image": (png(fundus), "eye.png")})
    assert r.status_code == 200
    assert sum(r.json["probabilities"].values()) == pytest.approx(1)
    assert r.json["images"]["heatmap"].startswith("data:image/jpeg;base64,")


def test_predict_without_heatmap(client, fundus):
    r = client.post("/api/predict?heatmap=0", data={"image": (png(fundus), "eye.png")})
    assert "images" not in r.json


def test_bad_uploads(client):
    assert client.post("/api/predict").status_code == 400
    r = client.post("/api/predict", data={"image": (io.BytesIO(b"hello"), "x.jpg")})
    assert r.status_code == 400 and "error" in r.json
    big = io.BytesIO(b"0" * (21 * 1024 * 1024))
    assert client.post("/api/predict", data={"image": (big, "x.jpg")}).status_code == 413
    assert client.get("/nothing").status_code == 404


def test_predictor_is_repeatable(predictor, fundus):
    a, b = predictor(fundus)[0], predictor(fundus)[0]
    assert a["probabilities"] == pytest.approx(b["probabilities"])
