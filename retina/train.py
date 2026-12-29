"""Fine-tune one architecture.

    python -m retina.train --arch resnet50
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F

from .config import CLASSES, INPUT_SIZE, MODEL_DIR, RESULTS_DIR, SEED
from .data import load_cached, load_split, random_split
from .models import (ARCHITECTURES, build_model, get_device, head_parameters, normalise,
                     save_checkpoint)


def augment(x, size=INPUT_SIZE):
    """Random flip, rotation, zoom, shift and brightness/contrast on a whole batch."""
    n, device = len(x), x.device
    angle = (torch.rand(n, device=device) * 2 - 1) * math.pi / 9
    zoom = 1 / (0.9 + 0.3 * torch.rand(n, device=device))
    flip_x = torch.randint(0, 2, (n,), device=device) * 2 - 1
    flip_y = torch.randint(0, 2, (n,), device=device) * 2 - 1
    shift = (torch.rand(n, 2, device=device) * 2 - 1) * 0.06
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([
        torch.stack([cos * flip_x, -sin * flip_y, shift[:, 0]], 1),
        torch.stack([sin * flip_x, cos * flip_y, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, (n, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    gain = 0.85 + 0.3 * torch.rand(n, 1, 1, 1, device=device)
    bias = (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * 0.08
    return (x * gain + bias).clamp(0, 1)


def vary_camera(x):
    """Change what differs between cameras: colour balance, saturation, gamma, sharpness, framing."""
    n, device = len(x), x.device

    def between(lo, hi, channels=1):
        return lo + (hi - lo) * torch.rand(n, channels, 1, 1, device=device)

    zoom = between(0.65, 1.0).view(n, 1, 1)
    theta = torch.eye(2, 3, device=device).repeat(n, 1, 1) * zoom
    theta[:, :, 2] = (torch.rand(n, 2, device=device) * 2 - 1) * (1 - zoom[:, 0]) * 0.5
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    small = F.interpolate(x, scale_factor=0.35, mode="bilinear", align_corners=False)
    soft = F.interpolate(small, size=x.shape[2:], mode="bilinear", align_corners=False)
    x = x + between(-1.0, 0.6) * (x - soft)  # below zero blurs, above zero sharpens
    grey = x.mean(1, keepdim=True)
    x = (grey + between(0.4, 1.5) * (x - grey)) * between(0.7, 1.3, 3)
    return x.clamp(1e-4, 1) ** between(0.7, 1.4)


def to_input(batch, training, camera=False):
    """uint8 NHWC tensor on the device -> normalised network input."""
    if training:
        x = batch.permute(0, 3, 1, 2).float() / 255
        x = augment(vary_camera(x) if camera else x)
        return normalise((x * 255).permute(0, 2, 3, 1))
    return F.interpolate(normalise(batch), size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear",
                         align_corners=False, antialias=False)


@torch.inference_mode()
def predict_logits(model, images, device, batch_size=64):
    model.eval()
    out = [model(to_input(torch.from_numpy(images[i:i + batch_size]).to(device), False)).cpu()
           for i in range(0, len(images), batch_size)]
    return torch.cat(out)


def train(arch, images, labels, split, epochs=30, batch_size=32, lr=1e-4, patience=7,
          seed=SEED, device=None, camera=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device or get_device()
    model = build_model(arch).to(device)

    head = head_parameters(model)
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    # a network with no pretrained weights needs the larger step everywhere
    body_lr = lr * 10 if arch == "small_cnn" else lr
    optimiser = torch.optim.Adam([{"params": body, "lr": body_lr},
                                  {"params": head, "lr": lr * 10}], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)

    train_idx = np.where(split == "train")[0]
    val_idx = np.where(split == "val")[0]
    counts = np.bincount(labels[train_idx], minlength=len(CLASSES))
    class_weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)

    history, best, best_state, stale = [], -1.0, None, 0
    val_images = images[val_idx]
    for epoch in range(1, epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        order = rng.permutation(train_idx)
        order = order[:len(order) - (len(order) % batch_size == 1)]  # BatchNorm needs > 1
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            x = to_input(torch.from_numpy(images[idx]).to(device), True, camera)
            y = torch.from_numpy(labels[idx]).to(device)
            loss = loss_fn(model(x), y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)
        scheduler.step()

        logits = predict_logits(model, val_images, device)
        pred = logits.argmax(1).numpy()
        row = {"epoch": epoch, "train_loss": total / len(order),
               "val_loss": F.cross_entropy(logits, torch.from_numpy(labels[val_idx])).item(),
               "val_accuracy": accuracy_score(labels[val_idx], pred),
               "val_f1": f1_score(labels[val_idx], pred, average="macro")}
        history.append(row)
        print(f"{arch} {epoch:2d}/{epochs}  loss {row['train_loss']:.3f}  "
              f"val loss {row['val_loss']:.3f}  acc {row['val_accuracy']:.3f}  "
              f"f1 {row['val_f1']:.3f}  {time.time() - start:.0f}s", flush=True)
        if row["val_f1"] > best:
            best, stale = row["val_f1"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                print("early stop")
                break
    model.load_state_dict(best_state)
    return model, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=ARCHITECTURES, default="resnet50")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--leaky-split", action="store_true",
                   help="use a plain random split, to show how much leakage inflates scores")
    p.add_argument("--vary-camera", action="store_true",
                   help="also randomise colour, sharpness and framing")
    args = p.parse_args()

    df = load_split()
    images = load_cached(df)
    labels = df.label.map(CLASSES.index).to_numpy()
    split = random_split(labels) if args.leaky_split else df.split.to_numpy()
    model, history = train(args.arch, images, labels, split, args.epochs, args.batch_size,
                           args.lr, args.patience, args.seed, camera=args.vary_camera)

    name = args.arch + ("_leaky" if args.leaky_split else "") + ("_camera" if args.vary_camera else "")
    save_checkpoint(MODEL_DIR / f"{name}.pt", model, args.arch)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"history_{name}.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
