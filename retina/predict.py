"""Predict from the command line.

    python -m retina.predict photo.jpg other.jpg --heatmap out/
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import CLASSES, LABELS, MODEL_DIR, NORMAL
from .gradcam import gradcam, overlay
from .metrics import softmax
from .models import get_device, load_checkpoint
from .preprocess import preprocess, read_rgb
from .quality import check_quality
from .train import to_input

DEFAULT_MODEL = "resnet18"


class Predictor:
    def __init__(self, checkpoint=None, device=None):
        self.device = device or get_device()
        path = Path(checkpoint or MODEL_DIR / f"{DEFAULT_MODEL}.pt")
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python -m retina.weights` or train a model first.")
        self.model, meta = load_checkpoint(path, self.device)
        self.arch = meta["arch"]
        # written by retina.evaluate; the defaults cover a freshly trained checkpoint
        self.temperature = meta.get("temperature", 1.0)
        self.screen_threshold = meta.get("screen_threshold", 0.5)
        self.review_below = meta.get("review_below", 0.7)

    def __call__(self, img, heatmap=True, tta=True):
        """img: RGB uint8 array of any size."""
        usable, notes = check_quality(img)
        clean = preprocess(img)
        x = to_input(torch.from_numpy(clean[None]).to(self.device), False)
        views = [x, x.flip(3), x.flip(2), x.flip(2, 3)] if tta else [x]
        with torch.inference_mode():
            logits = self.model(torch.cat(views)).mean(0, keepdim=True).cpu().numpy()
        probs = softmax(logits, self.temperature)[0]
        top = int(probs.argmax())
        p_disease = float(1 - probs[NORMAL])
        needs_review = (not usable or float(probs[top]) < self.review_below
                        or (top == NORMAL and p_disease >= self.screen_threshold))
        result = {
            "prediction": CLASSES[top],
            "label": LABELS[CLASSES[top]],
            "confidence": float(probs[top]),
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
            "disease_probability": p_disease,
            "refer": bool(p_disease >= self.screen_threshold),
            "needs_review": bool(needs_review),
            "usable": usable,
            "quality_notes": notes,
            "model": self.arch,
        }
        if not heatmap:
            return result, None
        cam = gradcam(self.model, x, top)
        return result, {"input": clean, "heatmap": overlay(clean, cam), "cam": cam}


def main():
    p = argparse.ArgumentParser(description="Classify fundus photographs")
    p.add_argument("images", nargs="+")
    p.add_argument("--checkpoint")
    p.add_argument("--heatmap", metavar="DIR", help="save Grad-CAM overlays here")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    predictor = Predictor(args.checkpoint)
    results = []
    for path in args.images:
        result, maps = predictor(read_rgb(path), heatmap=bool(args.heatmap))
        results.append({"file": path, **result})
        if maps:
            out = Path(args.heatmap)
            out.mkdir(parents=True, exist_ok=True)
            pair = np.hstack([maps["input"], maps["heatmap"]])
            cv2.imwrite(str(out / f"{Path(path).stem}_gradcam.png"),
                        cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        if not args.json:
            flag = "  [needs review]" if result["needs_review"] else ""
            print(f"{path}: {result['label']} ({result['confidence']:.1%}){flag}")
            for note in result["quality_notes"]:
                print(f"    note: {note}")
    if args.json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
