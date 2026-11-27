"""Data loading, prompt construction, fold splitting and swap augmentation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_COLS = ["winner_model_a", "winner_model_b", "winner_tie"]
# Class order everywhere in this package: 0 = A wins, 1 = B wins, 2 = tie.
SWAP_PERM = [1, 0, 2]


def parse_turns(value) -> List[str]:
    """Columns hold JSON-encoded lists of turns; tolerate nulls and plain strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return [""]
    if isinstance(value, list):
        return [str(v) if v is not None else "" for v in value]
    try:
        out = json.loads(value)
    except (TypeError, ValueError):
        return [str(value)]
    if isinstance(out, list):
        return [str(v) if v is not None else "" for v in out]
    return [str(out)]


def join_turns(turns: Sequence[str]) -> str:
    return "\n".join(t.strip() for t in turns)


def labels_from_frame(df: pd.DataFrame) -> np.ndarray:
    return df[LABEL_COLS].to_numpy().argmax(axis=1).astype(np.int64)


def prompt_group(prompt_col: pd.Series) -> np.ndarray:
    """Stable integer group id per distinct prompt so identical prompts never straddle folds."""
    def h(s):
        return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:12], 16)
    return prompt_col.map(h).to_numpy()


def make_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42, holdout_frac: float = 0.0) -> np.ndarray:
    """Prompt-grouped fold assignment: 0..n_folds-1 for training rows, -1 for the final holdout.

    The holdout is carved out first (by whole prompts) and is never seen by any teacher or student,
    so metrics on it are an honest estimate for the merged model.
    """
    groups = prompt_group(df["prompt"])
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    n_hold = int(round(len(uniq) * holdout_frac))
    fold_of_group = {g: -1 for g in uniq[:n_hold]}
    for i, g in enumerate(uniq[n_hold:]):
        fold_of_group[g] = i % n_folds
    return np.array([fold_of_group[g] for g in groups], dtype=np.int64)


def _truncate(ids: List[int], budget: int, keep_tail: int = 0) -> List[int]:
    if len(ids) <= budget:
        return ids
    if keep_tail and budget > keep_tail * 2:
        return ids[: budget - keep_tail] + ids[-keep_tail:]
    return ids[:budget]


def encode_example(tokenizer, prompt: str, resp_a: str, resp_b: str, max_len: int,
                   prompt_frac: float = 0.2) -> List[int]:
    """Concatenate [prompt | response A | response B] under a token budget.

    The prompt gets at most `prompt_frac` of the budget; whatever the shorter response leaves unused
    is handed to the longer one, and long texts keep their head and a small tail.
    """
    tag_p = tokenizer("<prompt>: ", add_special_tokens=False)["input_ids"]
    tag_a = tokenizer("\n\n<response_a>: ", add_special_tokens=False)["input_ids"]
    tag_b = tokenizer("\n\n<response_b>: ", add_special_tokens=False)["input_ids"]
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    overhead = len(tag_p) + len(tag_a) + len(tag_b) + len(eos)
    budget = max(max_len - overhead, 3)

    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a = tokenizer(resp_a, add_special_tokens=False)["input_ids"]
    b = tokenizer(resp_b, add_special_tokens=False)["input_ids"]

    p_budget = min(len(p), max(int(budget * prompt_frac), 1))
    rest = budget - p_budget
    half = rest // 2
    a_budget = min(len(a), half)
    b_budget = min(len(b), rest - a_budget)
    a_budget = min(len(a), rest - b_budget)  # re-donate leftover from a short B to A

    p = _truncate(p, p_budget, keep_tail=min(16, p_budget // 4))
    a = _truncate(a, a_budget, keep_tail=min(24, a_budget // 4))
    b = _truncate(b, b_budget, keep_tail=min(24, b_budget // 4))
    return tag_p + p + tag_a + a + tag_b + b + eos


@dataclass
class Row:
    prompt: str
    resp_a: str
    resp_b: str
    label: int
    teacher: Optional[np.ndarray] = None


def rows_from_frame(df: pd.DataFrame, teacher_logits: Optional[np.ndarray] = None,
                    has_labels: bool = True) -> List[Row]:
    labels = labels_from_frame(df) if has_labels else np.full(len(df), -1, dtype=np.int64)
    rows = []
    for i, (p, a, b) in enumerate(zip(df["prompt"], df["response_a"], df["response_b"])):
        rows.append(Row(join_turns(parse_turns(p)), join_turns(parse_turns(a)), join_turns(parse_turns(b)),
                        int(labels[i]), None if teacher_logits is None else teacher_logits[i].astype(np.float32)))
    return rows


class PreferenceDataset(Dataset):
    """Tokenises lazily. `swap=True` exchanges the two responses and permutes the label/teacher accordingly;
    `random_swap` flips each example with probability 0.5 on the fly (train-time augmentation)."""

    def __init__(self, rows: List[Row], tokenizer, max_len: int, swap: bool = False,
                 random_swap: bool = False, seed: int = 0):
        self.rows, self.tok, self.max_len = rows, tokenizer, max_len
        self.swap, self.random_swap = swap, random_swap
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        do_swap = self.swap or (self.random_swap and self.rng.rand() < 0.5)
        a, b, y, t = r.resp_a, r.resp_b, r.label, r.teacher
        if do_swap:
            a, b = b, a
            y = SWAP_PERM[y] if y >= 0 else y
            t = None if t is None else t[SWAP_PERM]
        item = {"input_ids": self.encode(r.prompt, a, b), "label": y}
        if t is not None:
            item["teacher"] = t
        return item

    def encode(self, prompt, a, b):
        return encode_example(self.tok, prompt, a, b, self.max_len)

    def lengths(self) -> np.ndarray:
        return np.array([len(self[i]["input_ids"]) for i in range(len(self))])


def collate(batch, pad_id: int):
    n = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        ids[i, :L] = torch.tensor(x["input_ids"])  # right padding; the classifier finds the last real token
        mask[i, :L] = 1
    out = {"input_ids": ids, "attention_mask": mask,
           "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long)}
    if "teacher" in batch[0]:
        out["teacher"] = torch.tensor(np.stack([x["teacher"] for x in batch]))
    return out
