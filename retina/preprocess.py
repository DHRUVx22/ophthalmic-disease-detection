"""Turns a raw fundus photo into the 256x256 image the models see.

The same function runs in training and in the web app, so the two cannot drift.
"""
import cv2
import numpy as np

from .config import CACHE_SIZE


def crop_to_retina(img, threshold=12):
    """Cut away the black border around the circular field of view."""
    mask = img.max(axis=2) > threshold
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    if len(rows) < 20 or len(cols) < 20:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img):
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def apply_clahe(img, clip=2.0, grid=8):
    """CLAHE on lightness only, so the colours of lesions are left alone."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess(img, size=CACHE_SIZE, clahe=True):
    """RGB uint8 image of any size -> RGB uint8 image of size x size."""
    img = pad_to_square(crop_to_retina(img))
    # The dataset mixes 256px, 512px and ~2500px files, and the size gives the
    # source away. Bringing everything to 256 first removes most of that hint.
    img = cv2.resize(img, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    if clahe:
        img = apply_clahe(img)
    if size != CACHE_SIZE:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_rgb(data):
    """Decode an uploaded file (bytes)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise ValueError("not a readable image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
