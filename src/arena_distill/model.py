"""Model construction: decoder LLM + 3-way classification head + LoRA."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class Preset:
    model_name: str
    lora_r: int
    lora_alpha: int
    lr: float
    max_len: int
    batch_size: int
    grad_accum: int
    quant4: bool = False
    notes: str = ""


# Teacher/student pairs. The student is smaller so distilled fold models stay cheap enough to average.
PRESETS = {
    "tiny": Preset("Qwen/Qwen2.5-0.5B-Instruct", 8, 16, 2e-4, 512, 4, 4, notes="CPU/laptop sanity runs"),
    "qwen1.5b": Preset("Qwen/Qwen2.5-1.5B-Instruct", 16, 32, 1e-4, 1024, 2, 8),
    "qwen3b": Preset("Qwen/Qwen2.5-3B-Instruct", 16, 32, 1e-4, 1024, 2, 8),
    "qwen7b-4bit": Preset("Qwen/Qwen2.5-7B-Instruct", 16, 32, 5e-5, 1024, 1, 16, quant4=True),
    "gemma2-9b-4bit": Preset("google/gemma-2-9b-it", 16, 32, 5e-5, 1024, 1, 16, quant4=True),
}


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def build_model(name: str, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05,
                dtype: str = "bf16", quant4: bool = False, grad_ckpt: bool = True, seed: int = 42,
                target_modules: Optional[List[str]] = None, num_labels: int = 3):
    """Returns a PEFT model whose trainable params are the LoRA matrices + the classification head.

    The adapter initialisation is seeded: fold models that share a seed share the same LoRA-A starting
    point, which is what makes averaging their weights afterwards well-behaved.
    """
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    kwargs = dict(num_labels=num_labels, torch_dtype=torch_dtype)
    if quant4:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True)
    base = AutoModelForSequenceClassification.from_pretrained(name, **kwargs)
    tok_pad = base.config.pad_token_id
    if tok_pad is None:
        tok = AutoTokenizer.from_pretrained(name)
        base.config.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base.config.use_cache = False
    if quant4:
        from peft import prepare_model_for_kbit_training
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=grad_ckpt)
    elif grad_ckpt:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                     target_modules=target_modules or TARGETS, bias="none")
    torch.manual_seed(seed)
    model = get_peft_model(base, cfg)
    # A freshly initialised head on a large hidden state starts with huge logits (log loss >> ln 3).
    # Start near-uniform so training begins at the class-prior loss instead of unlearning noise.
    for n, p in model.named_parameters():
        if "score" in n and p.requires_grad:
            torch.nn.init.normal_(p, mean=0.0, std=1e-3)
    # Keep the small trainable tensors (LoRA + score head) in fp32 for stable optimisation.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def count_parameters(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": int(trainable), "total": int(total)}


def trainable_state(model) -> dict:
    """Only the trainable tensors (LoRA A/B and the score head), on CPU."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
