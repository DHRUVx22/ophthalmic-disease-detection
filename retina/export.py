"""Export a checkpoint to ONNX, make an int8 version, and compare them.

    python -m retina.export --arch resnet18
"""
import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quant_pre_process, quantize_static)

from .config import CLASSES, INPUT_SIZE, MODEL_DIR, RESULTS_DIR
from .data import load_cached, load_split
from .models import ARCHITECTURES, load_checkpoint
from .train import to_input


class Calibration(CalibrationDataReader):
    def __init__(self, x):
        self.batches = iter({"image": x[i:i + 1]} for i in range(len(x)))

    def get_next(self):
        return next(self.batches, None)


def measure(path, x, y):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    session.run(None, {"image": x[:1]})
    start = time.perf_counter()
    pred = np.array([session.run(None, {"image": x[i:i + 1]})[0].argmax() for i in range(len(x))])
    ms = (time.perf_counter() - start) / len(x) * 1000
    return {"size_mb": round(path.stat().st_size / 1e6, 1),
            "accuracy": float((pred == y).mean()), "cpu_ms_per_image": round(ms, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=ARCHITECTURES, default="resnet18")
    args = p.parse_args()

    model, _ = load_checkpoint(MODEL_DIR / f"{args.arch}.pt")
    full, small = MODEL_DIR / f"{args.arch}.onnx", MODEL_DIR / f"{args.arch}_int8.onnx"
    torch.onnx.export(model, (torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE),), str(full),
                      input_names=["image"], output_names=["logits"], dynamo=True,
                      external_data=False)

    df = load_split()
    images = load_cached(df)
    rng = np.random.default_rng(0)
    train = rng.choice(np.where(df.split == "train")[0], 200, replace=False)
    prepared = MODEL_DIR / "prepared.onnx"
    quant_pre_process(str(full), str(prepared))
    quantize_static(str(prepared), str(small),
                    Calibration(to_input(torch.from_numpy(images[train]), False).numpy()),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    prepared.unlink()

    test = np.where(df.split == "test")[0]
    x = to_input(torch.from_numpy(images[test]), False).numpy()
    y = df.label.map(CLASSES.index).to_numpy()[test]
    results = {"arch": args.arch, "float32": measure(full, x, y), "int8": measure(small, x, y)}
    print(json.dumps(results, indent=1))
    (RESULTS_DIR / f"onnx_{args.arch}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
