"""Knowledge-distillation objective."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor,
                 alpha: float = 0.7, temperature: float = 2.0) -> torch.Tensor:
    """alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE(student, hard label).

    Rows whose label is -1 (unlabeled / pseudo-labelled) only receive the KL term.
    """
    s = student_logits.float()
    t = teacher_logits.float()
    kl = F.kl_div(F.log_softmax(s / temperature, dim=-1), F.softmax(t / temperature, dim=-1),
                  reduction="batchmean") * (temperature ** 2)
    labeled = labels >= 0
    if labeled.any():
        ce = F.cross_entropy(s[labeled], labels[labeled])
        return alpha * kl + (1.0 - alpha) * ce
    return kl
