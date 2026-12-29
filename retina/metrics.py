import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from .config import CLASSES, NORMAL


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def fit_temperature(logits, y):
    """Single temperature that minimises validation log loss (Guo et al., 2017)."""
    grid = np.linspace(0.3, 4, 371)
    losses = [-np.log(softmax(logits, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


def calibration_error(probs, y, bins=10):
    """Expected calibration error of the top prediction."""
    conf, hit = probs.max(1), probs.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[which == b].mean() - hit[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def bootstrap_interval(y, pred, groups, score=accuracy_score, n=1000, seed=0):
    """95% interval that resamples whole groups, since images in a group are not independent."""
    rng = np.random.default_rng(seed)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    scores = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        scores.append(score(y[idx], pred[idx]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def summarise(probs, y, groups=None):
    pred = probs.argmax(1)
    ids = np.arange(len(CLASSES))
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=ids, average=None,
                                                              zero_division=0)
    cm = confusion_matrix(y, pred, labels=ids)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()),
        "macro_f1": float(f1.mean()),
        "macro_auc": float(roc_auc_score(y, probs, multi_class="ovr", labels=ids)),
        "ece": calibration_error(probs, y),
        "confusion_matrix": cm.tolist(),
        "per_class": {},
    }
    if groups is not None:
        out["accuracy_ci95"] = bootstrap_interval(y, pred, groups)
        out["macro_f1_ci95"] = bootstrap_interval(
            y, pred, groups, lambda a, b: f1_score(a, b, average="macro", zero_division=0))
    for i, name in enumerate(CLASSES):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        out["per_class"][name] = {
            "precision": float(prec[i]), "sensitivity": float(rec[i]),
            "specificity": float(tn / (tn + cm[:, i].sum() - cm[i, i])),
            "f1": float(f1[i]), "auc": float(roc_auc_score(y == i, probs[:, i])),
            "n": int(support[i])}
    out["screening"] = screening(probs, y, 0.5)
    return out


def screening(probs, y, threshold):
    """Any disease against normal, flagging when P(disease) >= threshold."""
    flagged, diseased = 1 - probs[:, NORMAL] >= threshold, y != NORMAL
    return {"threshold": float(threshold),
            "sensitivity": float(flagged[diseased].mean()),
            "specificity": float((~flagged[~diseased]).mean()),
            "auc": float(roc_auc_score(diseased, 1 - probs[:, NORMAL]))}


def screening_threshold(probs, y, sensitivity=0.98):
    """Highest threshold that still flags the wanted share of diseased eyes."""
    scores = np.sort(1 - probs[y != NORMAL][:, NORMAL])
    return float(scores[int(np.floor((1 - sensitivity) * len(scores)))])


def coverage_curve(probs, y):
    """Accuracy on the images kept when the least confident ones go to a person."""
    rows = []
    for t in np.arange(0.25, 1.0, 0.05):
        keep = probs.max(1) >= t
        if keep.any():
            rows.append({"threshold": round(float(t), 2), "coverage": float(keep.mean()),
                         "accuracy": float((probs.argmax(1) == y)[keep].mean())})
    return rows
