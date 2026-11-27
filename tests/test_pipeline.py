"""End-to-end: teacher OOF -> distilled student per fold -> LoRA averaging -> TTA prediction, on a tiny random model."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from arena_distill import cli, engine
from arena_distill.model import build_model, load_tokenizer
from conftest import make_raw_frame

COMMON = ["--max_len", "96", "--dtype", "fp32", "--n_folds", "2", "--holdout_frac", "0.2", "--no_grad_ckpt",
          "--batch_size", "4", "--grad_accum", "1", "--lora_r", "4", "--max_steps", "4", "--eval_every", "2"]
PRED = ["--max_len", "96", "--dtype", "fp32", "--n_folds", "2", "--holdout_frac", "0.2", "--no_grad_ckpt",
        "--batch_size", "4", "--lora_r", "4"]


def test_full_pipeline(tmp_path, tiny_model_dir):
    csv = tmp_path / "train.csv"
    make_raw_frame(160).to_csv(csv, index=False)
    base = ["--data", str(csv), "--model_name", tiny_model_dir]
    tdir, sdir = tmp_path / "teacher", tmp_path / "student"

    for k in (0, 1):
        cli.main(["teacher", *base, "--out", str(tdir), "--fold", str(k), *COMMON])
    oof = cli.load_oof(str(tdir), 160)
    folds = cli.make_folds(pd.read_csv(csv), 2, 42, 0.2)
    assert not np.isnan(oof[folds >= 0]).any() and np.isnan(oof[folds == -1]).all()  # holdout never scored by teacher

    for k in (0, 1):
        cli.main(["student", *base, "--out", str(sdir), "--teacher_dir", str(tdir), "--fold", str(k), *COMMON])
        m = json.load(open(sdir / f"student_fold{k}.json"))
        assert m["config"]["distilled"] is True and m["parameters"]["trainable"] < m["parameters"]["total"]
        assert np.isfinite(m["swap_tta"]["log_loss"])

    merged = tmp_path / "merged.pt"
    cli.main(["merge", "--student_dir", str(sdir), "--out", str(merged)])
    s0, s1, mg = (torch.load(p) for p in (sdir / "student_fold0.pt", sdir / "student_fold1.pt", merged))
    k = next(iter(mg))
    assert torch.allclose(mg[k], (s0[k].float() + s1[k].float()) / 2, atol=1e-6)

    sub = cli.main(["predict", *base, "--data", str(csv), "--out", str(tmp_path / "hold.csv"), "--state", str(merged),
                    "--holdout_only", *PRED])
    assert np.allclose(sub[["winner_model_a", "winner_model_b", "winner_tie"]].sum(axis=1), 1.0, atol=1e-6)
    assert (tmp_path / "hold_metrics.json").exists()

    test_csv = tmp_path / "test.csv"
    make_raw_frame(9, seed=3, labels=False).to_csv(test_csv, index=False)
    sub = cli.main(["predict", *base, "--data", str(test_csv), "--out", str(tmp_path / "sub.csv"),
                    "--state", str(merged), *PRED])
    assert list(sub.columns) == ["id", "winner_model_a", "winner_model_b", "winner_tie"] and len(sub) == 9


def test_student_requires_teacher_coverage(tmp_path, tiny_model_dir):
    csv = tmp_path / "train.csv"
    make_raw_frame(60).to_csv(csv, index=False)
    (tmp_path / "t").mkdir()
    with pytest.raises(FileNotFoundError):
        cli.main(["student", "--data", str(csv), "--model_name", tiny_model_dir, "--out", str(tmp_path / "s"),
                  "--teacher_dir", str(tmp_path / "t"), "--fold", "0", *COMMON])


def test_average_states_rejects_mismatch():
    with pytest.raises(ValueError):
        engine.average_states([{"a": torch.zeros(1)}, {"b": torch.zeros(1)}])


def test_same_seed_gives_same_lora_init(tiny_model_dir):
    kw = dict(lora_r=4, dtype="fp32", grad_ckpt=False, seed=7)
    m1, m2 = build_model(tiny_model_dir, **kw), build_model(tiny_model_dir, **kw)
    a1 = {n: p for n, p in m1.named_parameters() if "lora_A" in n}
    a2 = {n: p for n, p in m2.named_parameters() if "lora_A" in n}
    assert a1 and all(torch.equal(a1[n], a2[n]) for n in a1)
