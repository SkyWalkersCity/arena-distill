import os

# Two OpenMP runtimes (torch + scikit-learn) can segfault in some conda installs; test-process only.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import random

import pandas as pd
import pytest


@pytest.fixture(scope="session")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception as exc:
        pytest.skip(f"tokenizer unavailable: {exc}")


def make_raw_frame(n=80, seed=0, labels=True):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        la, lb = rng.randint(3, 60), rng.randint(3, 60)
        w = 0 if la > lb + 5 else 1 if lb > la + 5 else 2
        r = {"id": i, "model_a": "m1", "model_b": "m2", "prompt": json.dumps([f"question number {i % 25}"]),
             "response_a": json.dumps(["word " * la]), "response_b": json.dumps(["word " * lb])}
        if labels:
            r.update(winner_model_a=int(w == 0), winner_model_b=int(w == 1), winner_tie=int(w == 2))
        rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture()
def tiny_model_dir(tmp_path, tokenizer):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    cfg = transformers.Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                   max_position_embeddings=512, num_labels=3)
    model = transformers.Qwen2ForSequenceClassification(cfg)
    path = tmp_path / "tiny"
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)
