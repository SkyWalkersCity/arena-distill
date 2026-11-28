"""Training loop, batched inference, and LoRA weight averaging."""
from __future__ import annotations

import math
import time
from functools import partial
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PreferenceDataset, collate
from .distill import distill_loss
from .metrics import log_loss, softmax, summarize
from .model import trainable_state


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype:
    """bf16 where the GPU supports it natively (Ampere+), else fp16 (T4/P100, paired with a GradScaler)."""
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


@torch.no_grad()
def predict_logits(model, dataset: PreferenceDataset, pad_id: int, batch_size: int = 8,
                   device: Optional[torch.device] = None) -> np.ndarray:
    """Logits in dataset order. Batches are length-sorted so padding waste stays small."""
    device = device or pick_device()
    model.to(device)
    model.eval()
    order = np.argsort(dataset.lengths())
    out = np.zeros((len(dataset), 3), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        batch = collate([dataset[int(i)] for i in idx], pad_id)
        use_amp = device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=use_amp):
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
        out[idx] = logits.float().cpu().numpy()
    return out


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))


def fit(model, train_ds: PreferenceDataset, val_ds: Optional[PreferenceDataset], pad_id: int, *,
        lr: float = 1e-4, epochs: float = 1.0, batch_size: int = 4, grad_accum: int = 4,
        warmup_ratio: float = 0.05, weight_decay: float = 0.0, max_grad_norm: float = 1.0,
        distill_alpha: float = 0.7, distill_temp: float = 2.0, eval_every: int = 0,
        max_steps: int = 0, log_every: int = 20, seed: int = 42, device: Optional[torch.device] = None) -> Dict:
    """Trains LoRA + head. If the dataset rows carry teacher logits, uses CE + KL distillation.

    Returns {"history": [...], "best_state": {...}, "best_val_loss": float}. The best checkpoint (by
    validation log loss) is kept in memory; without a val set the final weights are returned.
    """
    device = device or pick_device()
    torch.manual_seed(seed)
    model.to(device)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=partial(collate, pad_id=pad_id),
                        generator=torch.Generator().manual_seed(seed))
    steps_per_epoch = max(len(loader) // grad_accum, 1)
    total_steps = max_steps if max_steps > 0 else max(int(steps_per_epoch * epochs), 1)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    warmup = max(int(total_steps * warmup_ratio), 1)

    history: List[dict] = []
    best_loss, best_state = float("inf"), None
    use_amp = device.type == "cuda"
    adt = amp_dtype(device)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and adt == torch.float16)
    step, micro, last_micro, running, t0 = 0, 0, 0, 0.0, time.time()
    model.train()
    done = False
    while not done:
        for batch in loader:
            ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=adt, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
            if "teacher" in batch:
                loss = distill_loss(logits, batch["teacher"].to(device), labels, distill_alpha, distill_temp)
            else:
                loss = torch.nn.functional.cross_entropy(logits.float(), labels)
            scaler.scale(loss / grad_accum).backward()
            running += loss.item()
            micro += 1
            if micro % grad_accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr * cosine_with_warmup(step, total_steps, warmup)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0 or step == total_steps:
                history.append({"step": step, "train_loss": running / max(micro - last_micro, 1),
                                "elapsed_s": round(time.time() - t0, 1)})
                running, last_micro = 0.0, micro
            do_eval = val_ds is not None and ((eval_every and step % eval_every == 0) or step == total_steps)
            if do_eval:
                lg = predict_logits(model, val_ds, pad_id, batch_size=max(batch_size, 4), device=device)
                vl = log_loss(softmax(lg), np.array([r.label for r in val_ds.rows]))
                history.append({"step": step, "val_log_loss": vl})
                if vl < best_loss:
                    best_loss, best_state = vl, trainable_state(model)
                model.train()
            if step >= total_steps:
                done = True
                break
    if best_state is None:
        best_state = trainable_state(model)
    return {"history": history, "best_state": best_state, "best_val_loss": best_loss}


def average_states(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Element-wise mean of LoRA/head tensors from several fold models (all share one init seed)."""
    keys = states[0].keys()
    for s in states[1:]:
        if s.keys() != keys:
            raise ValueError("state dicts have different parameter names; cannot average")
    return {k: torch.stack([s[k].float() for s in states]).mean(0) for k in keys}


def load_trainable(model, state: Dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    missing = [k for k in state if k not in named]
    if missing:
        raise KeyError(f"{len(missing)} saved tensors not found in model, e.g. {missing[:2]}")
    with torch.no_grad():
        for k, v in state.items():
            named[k].copy_(v.to(named[k].dtype))


def predict_with_tta(model, rows, tokenizer, pad_id: int, max_len: int, batch_size: int = 8,
                     device: Optional[torch.device] = None) -> Dict[str, np.ndarray]:
    """Logits for the original and the response-swapped ordering, plus the swap-averaged probabilities."""
    from .metrics import tta_average
    plain = PreferenceDataset(rows, tokenizer, max_len, swap=False)
    swapped = PreferenceDataset(rows, tokenizer, max_len, swap=True)
    lg = predict_logits(model, plain, pad_id, batch_size, device)
    lg_s = predict_logits(model, swapped, pad_id, batch_size, device)
    return {"logits": lg, "logits_swapped": lg_s, "probs_tta": tta_average(softmax(lg), softmax(lg_s))}
