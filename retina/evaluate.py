"""Evaluate the trained checkpoints on the held-out test set.

    python -m retina.evaluate

Writes results/metrics.json and the figures, and stores the calibration
temperature and the referral thresholds (chosen on validation data) in each
checkpoint.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from .config import CLASSES, LABELS, MODEL_DIR, RESULTS_DIR
from .data import load_cached, load_split, random_split
from .gradcam import gradcam, overlay
from .metrics import (calibration_error, coverage_curve, fit_temperature, screening,
                      screening_threshold, softmax, summarise)
from .models import ARCHITECTURES, get_device, load_checkpoint
from .train import predict_logits, to_input

NAMES = [LABELS[c] for c in CLASSES]
COLOURS = ["#2a78d6", "#d1495b", "#c98500", "#1b8a5a"]
REVIEW_COVERAGE = 0.9


def tta_logits(model, images, device):
    """Mean logits over the four flips."""
    views = [images, images[:, :, ::-1], images[:, ::-1], images[:, ::-1, ::-1]]
    return torch.stack([predict_logits(model, v.copy(), device) for v in views]).mean(0).numpy()


def source_rule(df, train, test):
    """Accuracy from knowing only where a file came from, never looking at the image."""
    guess = df[train].groupby("source").label.agg(lambda s: s.mode()[0])
    return float((df[test].source.map(guess) == df[test].label).mean())


def plot_confusion(cm, path):
    cm = np.array(cm)
    share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "#222")
    ticks = [n.replace(" ", "\n") for n in NAMES]
    ax.set_xticks(range(len(cm)), ticks)
    ax.set_yticks(range(len(cm)), ticks)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix, test set")
    save(fig, path)


def plot_roc(probs, y, path):
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(y == i, probs[:, i])
        ax.plot(fpr, tpr, color=COLOURS[i], lw=2, label=name)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC, one class against the rest")
    ax.legend(frameon=False, loc="lower right")
    save(fig, path)


def plot_history(path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for colour, arch in zip(COLOURS, ARCHITECTURES):
        file = RESULTS_DIR / f"history_{arch}.json"
        if not file.exists():
            continue
        h = pd.DataFrame(json.loads(file.read_text()))
        axes[0].plot(h.epoch, h.train_loss, color=colour, lw=2, label=arch)
        axes[1].plot(h.epoch, h.val_f1, color=colour, lw=2, label=arch)
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training loss")
    axes[1].set(xlabel="Epoch", ylabel="Macro F1", title="Validation macro F1")
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, path)


def plot_gradcam(model, images, y, probs, device, path):
    """Two confident correct cases and one mistake for each class."""
    pred = probs.argmax(1)
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(13, 9))
    for i, name in enumerate(NAMES):
        right = np.where((y == i) & (pred == i))[0]
        right = right[np.argsort(-probs[right, i])]
        wrong = np.where((y == i) & (pred != i))[0]
        picks = [*right[[len(right) // 4, len(right) // 2]], *wrong[:1]]
        for ax in axes[i]:
            ax.axis("off")
        for k, idx in enumerate(picks):
            x = to_input(torch.from_numpy(images[idx:idx + 1]).to(device), False)
            axes[i, 2 * k].imshow(images[idx])
            axes[i, 2 * k + 1].imshow(overlay(images[idx], gradcam(model, x, int(pred[idx]))))
            axes[i, 2 * k].set_title(f"{name}", fontsize=9)
            axes[i, 2 * k + 1].set_title(f"predicted {NAMES[pred[idx]].lower()}", fontsize=9,
                                         color="#222" if pred[idx] == i else "#b3261e")
    save(fig, path)


def plot_mean_cam(model, images, y, probs, device, path, per_class=60):
    """Average heatmap per class over correct test images. Contains no photographs."""
    pred = probs.argmax(1)
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(12, 3.4))
    for i, ax in enumerate(axes):
        picks = np.where((y == i) & (pred == i))[0][:per_class]
        cams = [gradcam(model, to_input(torch.from_numpy(images[k:k + 1]).to(device), False), i)
                for k in picks]
        ax.imshow(np.mean(cams, axis=0), cmap="magma", vmin=0, vmax=0.8)
        ax.set_title(f"{NAMES[i]} (n={len(picks)})", fontsize=10)
        ax.axis("off")
    save(fig, path)


def save(fig, path):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = load_split()
    images = load_cached(df)
    y = df.label.map(CLASSES.index).to_numpy()
    groups = df.group.to_numpy()
    val, test = (df.split == "val").to_numpy(), (df.split == "test").to_numpy()
    device = get_device()
    out, kept = {"models": {}}, {}

    for arch in ARCHITECTURES:
        path = MODEL_DIR / f"{arch}.pt"
        if not path.exists():
            continue
        model, ckpt = load_checkpoint(path, device)
        val_logits, logits = (tta_logits(model, images[m], device) for m in (val, test))
        plain = predict_logits(model, images[test], device).numpy()

        temperature = fit_temperature(val_logits, y[val])
        val_probs, probs = softmax(val_logits, temperature), softmax(logits, temperature)
        threshold = screening_threshold(val_probs, y[val])
        review = float(np.quantile(val_probs.max(1), 1 - REVIEW_COVERAGE))
        ckpt.update(temperature=temperature, screen_threshold=threshold, review_below=review)
        torch.save(ckpt, path)

        res = summarise(probs, y[test], groups[test])
        res["val_macro_f1"] = summarise(val_probs, y[val])["macro_f1"]
        res["accuracy_without_tta"] = float((plain.argmax(1) == y[test]).mean())
        res["temperature"] = temperature
        res["ece_before_calibration"] = calibration_error(softmax(logits), y[test])
        res["screening_tuned"] = screening(probs, y[test], threshold)
        res["review_below"] = review
        sure = probs.max(1) >= review
        res["confident_share"] = float(sure.mean())
        res["confident_accuracy"] = float((probs.argmax(1) == y[test])[sure].mean())
        res["coverage"] = coverage_curve(probs, y[test])
        hit = probs.argmax(1) == y[test]
        res["accuracy_by_source"] = {
            s: {"n": int((df.source[test] == s).sum()),
                "accuracy": float(hit[(df.source[test] == s).to_numpy()].mean())}
            for s in sorted(df.source.unique())}
        res["parameters_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
        out["models"][arch] = res
        kept[arch] = (model, probs)
        print(f"{arch:16s} val F1 {res['val_macro_f1']:.3f}  test acc {res['accuracy']:.3f}  "
              f"F1 {res['macro_f1']:.3f}  AUC {res['macro_auc']:.3f}")

    out["source_only_accuracy"] = source_rule(df, (df.split == "train").to_numpy(), test)

    leaky = MODEL_DIR / "resnet50_leaky.pt"
    if leaky.exists():
        model, _ = load_checkpoint(leaky, device)
        split = random_split(y)
        mask = split == "test"
        hit = tta_logits(model, images[mask], device).argmax(1) == y[mask]
        seen = np.isin(groups[mask], groups[split == "train"])
        out["leaky_split"] = {
            "accuracy": float(hit.mean()), "n": int(mask.sum()),
            "test_images_related_to_training": float(seen.mean()),
            "accuracy_on_related": float(hit[seen].mean()),
            "accuracy_on_unrelated": float(hit[~seen].mean())}
        print("random split:", out["leaky_split"])

    if kept:
        # the test set plays no part in choosing the model
        best = max(kept, key=lambda a: out["models"][a]["val_macro_f1"])
        out["best_on_validation"] = best
        model, probs = kept[best]
        plot_confusion(out["models"][best]["confusion_matrix"], RESULTS_DIR / "confusion_matrix.png")
        plot_roc(probs, y[test], RESULTS_DIR / "roc.png")
        plot_history(RESULTS_DIR / "training.png")
        plot_mean_cam(model, images[test], y[test], probs, device, RESULTS_DIR / "mean_heatmaps.png")
        # shows dataset photos, which are not ours to republish, so git ignores this one
        plot_gradcam(model, images[test], y[test], probs, device, RESULTS_DIR / "gradcam.png")
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
