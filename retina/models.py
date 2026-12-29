import torch
from torch import nn
from torchvision import models as tv

from .config import CLASSES, MEAN, STD


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalise(batch):
    """uint8 NHWC -> normalised float NCHW."""
    x = batch.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(MEAN, device=x.device).view(3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(3, 1, 1)
    return (x - mean) / std


class SmallCNN(nn.Module):
    """Baseline trained from scratch: five conv blocks, global pooling, one linear layer."""

    def __init__(self, n_classes):
        super().__init__()
        layers, c_in = [], 3
        for c_out in (32, 64, 128, 256, 256):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.3), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


ARCHITECTURES = ["small_cnn", "resnet18", "resnet50", "efficientnet_b0"]


def build_model(arch, pretrained=True, n_classes=len(CLASSES)):
    weights = "DEFAULT" if pretrained else None
    if arch == "small_cnn":
        return SmallCNN(n_classes)
    if arch in ("resnet18", "resnet50"):
        net = getattr(tv, arch)(weights=weights)
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, n_classes))
        return net
    if arch == "efficientnet_b0":
        net = tv.efficientnet_b0(weights=weights)
        net.classifier = nn.Sequential(nn.Dropout(0.3),
                                       nn.Linear(net.classifier[1].in_features, n_classes))
        return net
    raise ValueError(f"unknown architecture {arch!r}, choose from {ARCHITECTURES}")


def head_parameters(model):
    for name in ("fc", "classifier", "head"):
        if hasattr(model, name):
            return list(getattr(model, name).parameters())
    raise ValueError("model has no known head")


def gradcam_layer(model):
    """Last convolutional stage, the usual place to read Grad-CAM from."""
    return model.layer4 if hasattr(model, "layer4") else model.features


def save_checkpoint(path, model, arch, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "classes": CLASSES, "state_dict": state, **extra}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"{path} was trained on different classes: {ckpt['classes']}")
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval().to(device), ckpt
