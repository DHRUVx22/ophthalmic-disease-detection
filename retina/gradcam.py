"""Grad-CAM heatmaps (Selvaraju et al., 2017)."""
import cv2
import numpy as np
import torch

from .models import gradcam_layer


def gradcam(model, x, target=None):
    """x is one normalised input (1, 3, H, W). Returns an HxW map scaled to 0..1."""
    store = {}

    def keep(_module, _inputs, output):
        store["features"] = output
        output.register_hook(lambda grad: store.update(grad=grad))

    handle = gradcam_layer(model).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            target = int(logits.argmax(1)) if target is None else target
            model.zero_grad(set_to_none=True)
            logits[0, target].backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["features"]).sum(1))[0].detach().cpu().numpy()
    cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(img, cam, strength=0.45):
    """Blend a heatmap over an RGB uint8 image, leaving the black border black."""
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    out = cv2.addWeighted(img, 1 - strength, heat, strength, 0)
    out[img.max(axis=2) <= 12] = 0
    return out
