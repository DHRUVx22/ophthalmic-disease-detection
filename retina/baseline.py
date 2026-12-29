"""Non-deep-learning baselines: hand-made features with an SVM and a random forest.

    python -m retina.baseline
"""
import json

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CLASSES, RESULTS_DIR, SEED
from .data import load_cached, load_split
from .metrics import summarise


def orientation_histograms(grey, cell=8, bins=9):
    """Gradient direction histogram for each cell, the core of HOG."""
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    strength, angle = cv2.cartToPolar(gx, gy)
    which = np.minimum((angle % np.pi) / np.pi * bins, bins - 1).astype(int)
    n = grey.shape[0] // cell
    rows, cols = np.indices(grey.shape) // cell
    hist = np.bincount((rows * n + cols).ravel() * bins + which.ravel(),
                       weights=strength.ravel(), minlength=n * n * bins).reshape(-1, bins)
    return (hist / (np.linalg.norm(hist, axis=1, keepdims=True) + 1e-6)).ravel()


def features(img):
    """Colour histograms, gradient directions and a few vessel/sharpness statistics."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hists = [cv2.calcHist([src], [c], None, [16], [0, 256]).ravel() / img[..., 0].size
             for src in (img, hsv) for c in range(3)]
    grey = cv2.resize(img[..., 1], (64, 64), interpolation=cv2.INTER_AREA)
    gradients = orientation_histograms(grey)
    green = img[..., 1]
    vessels = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    extra = [cv2.Laplacian(green, cv2.CV_64F).var(), vessels.mean(), vessels.std()]
    return np.concatenate([*hists, gradients, extra])


def main():
    df = load_split()
    x = np.stack([features(i) for i in load_cached(df)])
    y = df.label.map(CLASSES.index).to_numpy()
    # nothing is tuned here, so the validation images can be used for fitting
    fit, test = (df.split != "test").to_numpy(), (df.split == "test").to_numpy()
    models = {
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10)),
        "random_forest": RandomForestClassifier(500, random_state=SEED, n_jobs=-1),
    }
    results = {}
    for name, model in models.items():
        model.fit(x[fit], y[fit])
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(x[test])
        else:
            z = model.decision_function(x[test])
            scores = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        results[name] = summarise(scores, y[test], df.group.to_numpy()[test])
        odir = (df.source[test] == "odir").to_numpy()
        results[name]["odir_accuracy"] = float((scores.argmax(1) == y[test])[odir].mean())
        print(f"{name}: accuracy {results[name]['accuracy']:.3f}  "
              f"macro F1 {results[name]['macro_f1']:.3f}  "
              f"ODIR only {results[name]['odir_accuracy']:.3f}")
    (RESULTS_DIR / "baselines.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
