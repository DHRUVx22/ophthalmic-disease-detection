import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.server import SAMPLES
from retina.config import ROOT
from retina.preprocess import preprocess, read_rgb
from retina.quality import check_quality

PHOTOS = [ROOT / "app" / "static" / "samples" / s[0] for s in SAMPLES]


def run_js(img, tmp_path):
    out = tmp_path / "out.bin"
    h, w = img.shape[:2]
    script = Path(__file__).with_name("preprocess.mjs")
    done = subprocess.run(["node", script, str(w), str(h), out], input=img.tobytes(),
                          capture_output=True, check=True)
    return np.frombuffer(out.read_bytes(), np.uint8).reshape(256, 256, 3), json.loads(done.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
@pytest.mark.parametrize("width", [None, 240])  # shrinking and enlarging take different paths
@pytest.mark.parametrize("photo", PHOTOS, ids=lambda p: p.stem)
def test_javascript_matches_python(photo, width, tmp_path):
    img = read_rgb(photo)
    if width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])))
    pixels, quality = run_js(img, tmp_path)
    assert np.abs(pixels.astype(int) - preprocess(img)).mean() < 1.2
    usable, notes = check_quality(img)
    assert quality == {"usable": usable, "notes": notes}
