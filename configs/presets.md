# Suggested settings

| Stage | Preset | Hardware | Notes |
|---|---|---|---|
| teacher | `qwen7b-4bit` or `gemma2-9b-4bit` | 1x 24-40 GB GPU | 1 epoch per fold, lr 5e-5, max_len 1024 |
| student | `qwen1.5b` or `qwen3b` | 1x 16 GB GPU | `--alpha 0.7 --temp 2.0`, same `--seed` for every fold |
| sanity | `tiny` | laptop CPU | use `--max_rows 400 --max_steps 5` |

Measured results come from a scaled-down Kaggle T4 run (`qwen1.5b` teacher, `tiny` student, 3 folds, 9k rows, max_len 512); see the README. Larger presets were not run.
