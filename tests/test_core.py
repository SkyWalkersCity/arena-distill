import numpy as np
import pytest
import torch

from arena_distill import data, metrics
from arena_distill.distill import distill_loss
from conftest import make_raw_frame


def test_parse_and_labels():
    assert data.parse_turns('["a", null]') == ["a", ""]
    assert data.parse_turns(None) == [""]
    assert data.parse_turns("plain") == ["plain"]
    df = make_raw_frame(30)
    y = data.labels_from_frame(df)
    assert set(np.unique(y)) <= {0, 1, 2}


def test_folds_are_grouped_and_holdout_disjoint():
    df = make_raw_frame(200)
    folds = data.make_folds(df, n_folds=4, seed=1, holdout_frac=0.2)
    assert set(np.unique(folds)) == {-1, 0, 1, 2, 3}
    for _, g in df.assign(f=folds).groupby("prompt"):
        assert g["f"].nunique() == 1  # a prompt never straddles folds / holdout
    assert 0.1 < (folds == -1).mean() < 0.3


def test_encode_respects_budget_and_keeps_structure(tokenizer):
    long = "lorem ipsum " * 2000
    for max_len in (64, 256):
        ids = data.encode_example(tokenizer, "hello there " * 300, long, "short", max_len)
        assert len(ids) <= max_len
    ids = data.encode_example(tokenizer, "q", "a", "b", 128)
    assert ids[-1] == tokenizer.eos_token_id


def test_short_response_donates_budget(tokenizer):
    a_long = "alpha " * 500
    ids_short_b = data.encode_example(tokenizer, "q", a_long, "b", 200)
    ids_long_b = data.encode_example(tokenizer, "q", a_long, "beta " * 500, 200)
    assert len(ids_short_b) > 150 and len(ids_long_b) <= 200


def test_swap_permutes_label_and_teacher(tokenizer):
    df = make_raw_frame(10)
    t = np.random.RandomState(0).randn(10, 3).astype(np.float32)
    rows = data.rows_from_frame(df, t)
    plain = data.PreferenceDataset(rows, tokenizer, 96)
    swp = data.PreferenceDataset(rows, tokenizer, 96, swap=True)
    for i in range(10):
        a, b = plain[i], swp[i]
        assert b["label"] == data.SWAP_PERM[a["label"]]
        assert np.allclose(b["teacher"], a["teacher"][[1, 0, 2]])


def test_collate_pads_right(tokenizer):
    batch = [{"input_ids": [1, 2, 3], "label": 0}, {"input_ids": [4], "label": 2}]
    out = data.collate(batch, pad_id=9)
    assert out["input_ids"].tolist() == [[1, 2, 3], [4, 9, 9]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_metrics_and_tta():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y = np.array([0, 1])
    assert metrics.accuracy(p, y) == 1.0
    assert metrics.log_loss(p, y) == pytest.approx(-(np.log(0.7) + np.log(0.8)) / 2)
    # A perfectly swap-consistent model: swapped input yields swapped probabilities, TTA is a no-op.
    ps = p[:, [1, 0, 2]]
    assert np.allclose(metrics.tta_average(p, ps), p)


def test_temperature_recovers_scale():
    rng = np.random.RandomState(0)
    true_p = metrics.softmax(rng.randn(4000, 3))
    y = np.array([rng.choice(3, p=r) for r in true_p])
    logits = np.log(true_p) * 3.0  # overconfident by 3x
    assert metrics.fit_temperature(logits, y) == pytest.approx(3.0, abs=0.5)


def test_distill_loss_properties():
    s = torch.randn(8, 3, requires_grad=True)
    t = s.detach().clone()
    y = torch.randint(0, 3, (8,))
    pure_kl = distill_loss(s, t, y, alpha=1.0)
    assert pure_kl.item() == pytest.approx(0.0, abs=1e-6)  # student == teacher
    pure_ce = distill_loss(s, torch.randn(8, 3), y, alpha=0.0)
    assert pure_ce.item() == pytest.approx(torch.nn.functional.cross_entropy(s, y).item(), rel=1e-5)
    unlabeled = distill_loss(s, torch.randn(8, 3), torch.full((8,), -1), alpha=0.5)
    unlabeled.backward()
    assert torch.isfinite(s.grad).all()
