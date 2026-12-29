"""Web app and JSON API.

    python -m app.server
"""
import argparse
import base64
import json
import threading

import cv2
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from retina.config import CLASSES, LABELS, RESULTS_DIR
from retina.predict import Predictor
from retina.preprocess import decode_rgb

MAX_UPLOAD_MB = 20
MAX_PIXELS = 50_000_000

# file, caption, known diagnosis
SAMPLES = [
    ("healthy-left.jpg", "Healthy, left eye", "Healthy"),
    ("healthy-right.jpg", "Healthy, right eye", "Healthy"),
    ("background-retinopathy.jpg", "Early diabetic retinopathy", "Diabetic retinopathy"),
    ("diabetic-retinopathy.jpg", "Diabetic retinopathy", "Diabetic retinopathy"),
    ("proliferative-retinopathy.jpg", "Advanced diabetic retinopathy", "Diabetic retinopathy"),
]


def to_data_url(img):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def load_metrics(arch):
    path = RESULTS_DIR / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["models"].get(arch)


def create_app(predictor=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    predictor = predictor or Predictor()
    lock = threading.Lock()  # Grad-CAM uses hooks on the shared model

    @app.get("/")
    def index():
        return render_template("index.html", labels=LABELS, assets="static/", samples=SAMPLES,
                               metrics=load_metrics(predictor.arch), max_mb=MAX_UPLOAD_MB)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model=predictor.arch, classes=CLASSES)

    @app.post("/api/predict")
    def predict():
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="Send the photo as a form field named 'image'."), 400
        try:
            img = decode_rgb(upload.read())
        except (ValueError, cv2.error):
            return jsonify(error="This file is not a readable image. Use JPG or PNG."), 400
        if img.shape[0] * img.shape[1] > MAX_PIXELS:
            return jsonify(error="The image is too large. Use one under 50 megapixels."), 413
        want_map = request.args.get("heatmap", "1") != "0"
        with lock:
            result, maps = predictor(img, heatmap=want_map)
        if maps:
            result["images"] = {k: to_data_url(maps[k]) for k in ("input", "heatmap")}
        return jsonify(result)

    @app.errorhandler(HTTPException)
    def http_error(err):
        message = err.description
        if err.code == 413:
            message = f"The file is larger than {MAX_UPLOAD_MB} MB."
        return jsonify(error=message), err.code

    return app


def main():
    p = argparse.ArgumentParser(description="Run the web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--checkpoint")
    args = p.parse_args()
    create_app(Predictor(args.checkpoint)).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
