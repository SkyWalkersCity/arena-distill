"""Metrics, probability helpers and temperature calibration (numpy only)."""
from __future__ import annotations

import numpy as np

EPS = 1e-15


def softmax(logits: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_loss(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(labels)), labels])))


def accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    return float((np.asarray(probs).argmax(axis=1) == labels).mean())


def summarize(probs: np.ndarray, labels: np.ndarray) -> dict:
    return {"log_loss": log_loss(probs, labels), "accuracy": accuracy(probs, labels), "n": int(len(labels))}


def fit_temperature(logits: np.ndarray, labels: np.ndarray, lo: float = 0.3, hi: float = 4.0, steps: int = 120) -> float:
    """Single scalar T minimising log loss of softmax(logits / T) (grid + one local refinement)."""
    grid = np.linspace(lo, hi, steps)
    losses = [log_loss(softmax(logits, temperature=t), labels) for t in grid]
    j = int(np.argmin(losses))
    fine = np.linspace(grid[max(j - 1, 0)], grid[min(j + 1, steps - 1)], 60)
    fl = [log_loss(softmax(logits, temperature=t), labels) for t in fine]
    return float(fine[int(np.argmin(fl))])


def swap_back(probs_swapped: np.ndarray) -> np.ndarray:
    """Map probabilities predicted for the (B, A) ordering back to the (A, B) class order."""
    return probs_swapped[:, [1, 0, 2]]


def tta_average(probs: np.ndarray, probs_swapped: np.ndarray) -> np.ndarray:
    return 0.5 * (probs + swap_back(probs_swapped))
