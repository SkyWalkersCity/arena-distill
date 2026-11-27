"""Cheap reference models so every LLM number has context. Features use only text lengths and markdown cues."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .data import join_turns, labels_from_frame, parse_turns
from .metrics import log_loss, accuracy


def _stats(text: str) -> list:
    words = text.split()
    return [len(text), len(words), text.count("\n"), text.count("```"), text.count("**"),
            sum(c.isdigit() for c in text), text.count("?"), text.count("sorry") + text.count("cannot")]


def features(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for a, b in zip(df["response_a"], df["response_b"]):
        sa, sb = _stats(join_turns(parse_turns(a))), _stats(join_turns(parse_turns(b)))
        diff = [x - y for x, y in zip(sa, sb)]
        rel = [(x - y) / (x + y + 1.0) for x, y in zip(sa, sb)]
        rows.append(diff + rel + [np.log1p(sa[0]) - np.log1p(sb[0])])
    return np.asarray(rows, dtype=np.float64)


def run(df: pd.DataFrame, folds: np.ndarray) -> dict:
    """Fit on all training folds, score on the holdout (rows with fold == -1); fall back to fold 0."""
    hold = folds == -1 if (folds == -1).any() else folds == 0
    tr, te = ~hold & (folds >= 0), hold
    y = labels_from_frame(df)
    prior = np.bincount(y[tr], minlength=3) / tr.sum()
    X = features(df)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000, C=1.0).fit((X[tr] - mu) / sd, y[tr])
    p_lr = lr.predict_proba((X[te] - mu) / sd)
    p_prior = np.tile(prior, (te.sum(), 1))
    return {"n_eval": int(te.sum()),
            "prior": {"log_loss": log_loss(p_prior, y[te]), "accuracy": accuracy(p_prior, y[te])},
            "length_style_logreg": {"log_loss": log_loss(p_lr, y[te]), "accuracy": accuracy(p_lr, y[te])}}
