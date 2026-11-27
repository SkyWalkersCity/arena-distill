"""Command line entry point:  python -m arena_distill.cli <stage> ...

Stages (run in this order):
  baseline   cheap length/style models, for context
  teacher    train the big model on folds != k, write out-of-fold logits for fold k
  student    distill the pooled teacher logits into a small model on folds != k
  merge      average the per-fold student adapters into one set of weights
  predict    swap-TTA inference (+ optional temperature) on a labelled holdout or an unlabelled test file
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

from . import engine
from .data import LABEL_COLS, PreferenceDataset, labels_from_frame, make_folds, rows_from_frame
from .metrics import fit_temperature, softmax, summarize
from .model import PRESETS, build_model, count_parameters, load_tokenizer


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", required=True, help="CSV in the arena-human-preference format")
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default="tiny", choices=sorted(PRESETS))
    p.add_argument("--model_name", default=None, help="override the preset's checkpoint")
    p.add_argument("--max_len", type=int, default=None)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--holdout_frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--max_rows", type=int, default=0, help="subsample rows (debug / quick runs)")


def _train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None)
    p.add_argument("--lora_r", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=0)
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.add_argument("--max_train_rows", type=int, default=0)


def _load(args):
    df = pd.read_csv(args.data)
    if args.max_rows:
        df = df.sample(n=min(args.max_rows, len(df)), random_state=args.seed).reset_index(drop=True)
    folds = make_folds(df, args.n_folds, args.seed, args.holdout_frac)
    return df, folds


def _setup(args):
    preset = PRESETS[args.preset]
    name = args.model_name or preset.model_name
    cfg = {
        "lr": getattr(args, "lr", None) or preset.lr,
        "batch_size": getattr(args, "batch_size", None) or preset.batch_size,
        "grad_accum": getattr(args, "grad_accum", None) or preset.grad_accum,
        "lora_r": getattr(args, "lora_r", None) or preset.lora_r,
        "max_len": args.max_len or preset.max_len,
    }
    tok = load_tokenizer(name)
    return preset, name, cfg, tok


def _build(args, name, preset, cfg):
    return build_model(name, lora_r=cfg["lora_r"], lora_alpha=cfg["lora_r"] * 2, dtype=args.dtype,
                       quant4=preset.quant4, grad_ckpt=not getattr(args, "no_grad_ckpt", False), seed=args.seed)


def _fit_fold(args, teacher=None):
    """Train on every non-holdout row outside fold `args.fold`, validate on that fold.

    With `teacher` (N x 3 logits aligned to the CSV), rows lacking teacher logits are dropped rather than
    silently falling back to hard labels, and the KL term is active.
    """
    df, folds = _load(args)
    preset, name, cfg, tok = _setup(args)
    mask = (folds >= 0) & (folds != args.fold)
    if teacher is not None:
        mask &= ~np.isnan(teacher).any(axis=1)
    tr = np.where(mask)[0]
    if not len(tr):
        raise SystemExit("no training rows (check --fold, --n_folds and the teacher logits)")
    if args.max_train_rows:
        tr = np.random.RandomState(args.seed).permutation(tr)[:args.max_train_rows]
    va = np.where(folds == args.fold)[0]
    train_rows = rows_from_frame(df.iloc[tr], None if teacher is None else teacher[tr])
    val_rows = rows_from_frame(df.iloc[va])
    model = _build(args, name, preset, cfg)
    pad = tok.pad_token_id
    train_ds = PreferenceDataset(train_rows, tok, cfg["max_len"], random_swap=True, seed=args.seed)
    val_ds = PreferenceDataset(val_rows, tok, cfg["max_len"])
    alpha, temp = getattr(args, "alpha", 0.7), getattr(args, "temp", 2.0)
    res = engine.fit(model, train_ds, val_ds, pad, lr=cfg["lr"], epochs=args.epochs, batch_size=cfg["batch_size"],
                     grad_accum=cfg["grad_accum"], eval_every=args.eval_every, max_steps=args.max_steps,
                     distill_alpha=alpha, distill_temp=temp, seed=args.seed)
    engine.load_trainable(model, res["best_state"])
    # Honest out-of-fold prediction for this fold, scored with the same swap-TTA the final system uses.
    pred = engine.predict_with_tta(model, val_rows, tok, pad, cfg["max_len"], batch_size=max(cfg["batch_size"], 4))
    labels = labels_from_frame(df.iloc[va])
    metrics = {"plain": summarize(softmax(pred["logits"]), labels), "swap_tta": summarize(pred["probs_tta"], labels),
               "best_val_log_loss": res["best_val_loss"], "history": res["history"],
               "parameters": count_parameters(model),
               "config": {**cfg, "preset": args.preset, "fold": args.fold, "distilled": teacher is not None,
                          "alpha": alpha if teacher is not None else None,
                          "temperature": temp if teacher is not None else None, "n_train": int(len(tr))}}
    return model, res, pred, va, metrics


def cmd_baseline(args):
    from .baselines import run
    df, folds = _load(args)
    res = run(df, folds)
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "baselines.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


def cmd_teacher(args):
    os.makedirs(args.out, exist_ok=True)
    _, res, pred, va, metrics = _fit_fold(args)
    # Teacher logits are a symmetric average over both orderings: a cleaner soft target for the student.
    sym = 0.5 * (pred["logits"] + pred["logits_swapped"][:, [1, 0, 2]])
    np.savez(os.path.join(args.out, f"oof_fold{args.fold}.npz"), idx=va, logits=sym)
    json.dump(metrics, open(os.path.join(args.out, f"teacher_fold{args.fold}.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


def cmd_student(args):
    os.makedirs(args.out, exist_ok=True)
    df, _ = _load(args)
    teacher = load_oof(args.teacher_dir, len(df))
    model, res, pred, va, metrics = _fit_fold(args, teacher)
    torch.save(res["best_state"], os.path.join(args.out, f"student_fold{args.fold}.pt"))
    np.savez(os.path.join(args.out, f"val_fold{args.fold}.npz"), idx=va, **pred)
    json.dump(metrics, open(os.path.join(args.out, f"student_fold{args.fold}.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))


def load_oof(teacher_dir: str, n_rows: int) -> np.ndarray:
    files = sorted(glob.glob(os.path.join(teacher_dir, "oof_fold*.npz")))
    if not files:
        raise FileNotFoundError(f"no oof_fold*.npz in {teacher_dir}")
    out = np.full((n_rows, 3), np.nan, dtype=np.float32)
    for f in files:
        z = np.load(f)
        out[z["idx"]] = z["logits"]
    return out


def cmd_merge(args):
    paths = sorted(glob.glob(os.path.join(args.student_dir, "student_fold*.pt")))
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 student folds to merge, found {len(paths)}")
    merged = engine.average_states([torch.load(p, map_location="cpu") for p in paths])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(merged, args.out)
    print(f"merged {len(paths)} fold adapters -> {args.out}")


def cmd_predict(args):
    df = pd.read_csv(args.data)
    if args.max_rows:
        df = df.head(args.max_rows).reset_index(drop=True)
    has_labels = all(c in df.columns for c in LABEL_COLS)
    if has_labels and args.holdout_only:
        folds = make_folds(df, args.n_folds, args.seed, args.holdout_frac)
        df = df[folds == -1].reset_index(drop=True)
    preset, name, cfg, tok = _setup(args)
    model = _build(args, name, preset, cfg)
    engine.load_trainable(model, torch.load(args.state, map_location="cpu"))
    rows = rows_from_frame(df, has_labels=has_labels)
    pred = engine.predict_with_tta(model, rows, tok, tok.pad_token_id, cfg["max_len"], batch_size=args.batch_size)
    probs = pred["probs_tta"]
    result = {}
    if has_labels:
        y = labels_from_frame(df)
        sym = 0.5 * (pred["logits"] + pred["logits_swapped"][:, [1, 0, 2]])
        T = args.temperature if args.temperature else fit_temperature(sym, y)
        from .metrics import softmax as sm
        probs_cal = sm(sym, temperature=T)
        result = {"plain": summarize(softmax(pred["logits"]), y), "swap_tta": summarize(probs, y),
                  "swap_tta_calibrated": summarize(probs_cal, y), "temperature": T,
                  "note": "temperature is fit on the same rows it is scored on; treat the calibrated number as optimistic"}
        probs = probs_cal
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sub = pd.DataFrame({"id": df["id"], "winner_model_a": probs[:, 0], "winner_model_b": probs[:, 1],
                        "winner_tie": probs[:, 2]})
    sub.to_csv(args.out, index=False)
    if result:
        json.dump(result, open(os.path.splitext(args.out)[0] + "_metrics.json", "w"), indent=2)
        print(json.dumps(result, indent=2))
    return sub


def main(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(prog="arena_distill")
    sp = ap.add_subparsers(dest="cmd", required=True)

    b = sp.add_parser("baseline"); _add_common(b); b.set_defaults(fn=cmd_baseline)
    t = sp.add_parser("teacher"); _add_common(t); _train_args(t); t.set_defaults(fn=cmd_teacher)
    s = sp.add_parser("student"); _add_common(s); _train_args(s)
    s.add_argument("--teacher_dir", required=True)
    s.add_argument("--alpha", type=float, default=0.7, help="weight of the KL term vs hard-label CE")
    s.add_argument("--temp", type=float, default=2.0)
    s.set_defaults(fn=cmd_student)
    m = sp.add_parser("merge"); m.add_argument("--student_dir", required=True); m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_merge)
    p = sp.add_parser("predict"); _add_common(p)
    p.add_argument("--state", required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lora_r", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--holdout_only", action="store_true")
    p.add_argument("--no_grad_ckpt", action="store_true")
    p.set_defaults(fn=cmd_predict)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
