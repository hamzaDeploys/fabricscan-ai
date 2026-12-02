"""Metrics without TensorFlow: confusion matrix, per-class precision/recall/F1, accuracy by review length."""

from __future__ import annotations

import numpy as np

from .config import CLASS_NAMES

LENGTH_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("short (< 40 words)", 0, 40),
    ("medium (40-79 words)", 40, 80),
    ("long (80+ words)", 80, 10_000),
)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int = len(CLASS_NAMES)) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean([c["f1"] for c in per_class(confusion(y_true, y_pred)).values()]))


def per_class(cm: np.ndarray) -> dict[str, dict]:
    out = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        p = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        r = tp / cm[i].sum() if cm[i].sum() else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[name] = {"precision": float(p), "recall": float(r), "f1": float(f1), "support": int(cm[i].sum())}
    return out


def summarize(y_true: np.ndarray, y_pred: np.ndarray, word_counts: np.ndarray) -> dict:
    cm = confusion(y_true, y_pred)
    classes = per_class(cm)
    by_length = []
    for name, lo, hi in LENGTH_BUCKETS:
        m = (word_counts >= lo) & (word_counts < hi)
        by_length.append({
            "bucket": name,
            "n": int(m.sum()),
            "accuracy": float((y_true[m] == y_pred[m]).mean()) if m.any() else None,
            "macro_f1": macro_f1(y_true[m], y_pred[m]) if m.any() else None,
        })
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean([c["f1"] for c in classes.values()])),
        "per_class": classes,
        "confusion_matrix": cm.tolist(),
        "by_length": by_length,
    }
