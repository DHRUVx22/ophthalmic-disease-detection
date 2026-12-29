"""Export the model used by the browser version.

    python -m retina.export_web

Resizing, normalisation, averaging over flips, calibration and the heatmap are
part of the graph, so the page only has to supply the 256x256 preprocessed photo.
Global average pooling followed by one linear layer makes Grad-CAM equal to a
weighted sum of the last feature maps (up to scale), so no gradients are needed.
"""
import json

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quant_pre_process, quantize_static
from torch import nn
from torch.nn import functional as F

from .config import CACHE_SIZE, CLASSES, INPUT_SIZE, MEAN, MODEL_DIR, RESULTS_DIR, ROOT, STD
from .data import load_cached, load_split
from .export import Calibration
from .models import load_checkpoint


class WebModel(nn.Module):
    def __init__(self, net, temperature):
        super().__init__()
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.head, self.temperature = net.fc[1], temperature
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    def forward(self, image):
        x = image.permute(0, 3, 1, 2)
        x = F.interpolate((x - self.mean) / self.std, size=(INPUT_SIZE, INPUT_SIZE),
                          mode="bilinear", align_corners=False)
        x = torch.cat([x, x.flip(3), x.flip(2), x.flip(2, 3)])
        features = self.body(x)
        logits = self.head(features.mean((2, 3))).mean(0, keepdim=True)
        cams = F.conv2d(features[:1], self.head.weight[:, :, None, None])
        return torch.softmax(logits / self.temperature, 1), cams


def main():
    net, meta = load_checkpoint(MODEL_DIR / "resnet18.pt")
    model = WebModel(net, meta["temperature"]).eval()
    full, prepared = MODEL_DIR / "web_full.onnx", MODEL_DIR / "prepared.onnx"
    target = MODEL_DIR / "web.onnx"
    torch.onnx.export(model, (torch.zeros(1, CACHE_SIZE, CACHE_SIZE, 3),), str(full),
                      input_names=["image"], output_names=["probabilities", "cams"],
                      dynamo=True, external_data=False)
    df = load_split()
    images = load_cached(df).astype(np.float32)
    train = np.random.default_rng(0).choice(np.where(df.split == "train")[0], 100, replace=False)
    quant_pre_process(str(full), str(prepared))
    # 7-bit weights: 8-bit ones can overflow on x86 processors without VNNI
    quantize_static(str(prepared), str(target), Calibration(images[train]),
                    quant_format=QuantFormat.QDQ, per_channel=True, reduce_range=True,
                    op_types_to_quantize=["Conv", "Add", "MaxPool"],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    prepared.unlink()

    test = np.where(df.split == "test")[0]
    y = df.label.map(CLASSES.index).to_numpy()[test]
    result = {}
    for name, path in (("float32", full), ("quantised", target)):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        pred = [session.run(None, {"image": images[i:i + 1]})[0].argmax() for i in test]
        result[name] = {"size_mb": round(path.stat().st_size / 1e6, 1),
                        "accuracy": float((np.array(pred) == y).mean())}
    full.unlink()
    print(json.dumps(result, indent=1))
    (RESULTS_DIR / "onnx_web.json").write_text(json.dumps(result, indent=1))
    settings = {"model": meta["arch"], "screen_threshold": meta["screen_threshold"],
                "review_below": meta["review_below"]}
    (ROOT / "web" / "model.json").write_text(json.dumps(settings, indent=1) + "\n")


if __name__ == "__main__":
    main()
