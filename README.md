# arena-distill

Fold-wise knowledge distillation and LoRA weight averaging for **pairwise human-preference prediction**: given a prompt and two model responses, predict whether a human prefers A, prefers B, or calls it a tie (3-class, scored by log loss).

The pipeline trains a large *teacher* with out-of-fold predictions, distills those soft labels into a small *student* once per fold, averages the student LoRA adapters into a single model, and predicts with response-swap test-time augmentation.

## Why this design

| Problem | What the pipeline does |
|---|---|
| Hard labels are noisy (humans disagree, ties are ambiguous) | The student matches the teacher's soft distribution (KL, temperature 2) blended with the hard-label loss. |
| A large teacher is too slow for the final system | Only the small student is used at inference. |
| Training one model on one split wastes data | Five students, each validated on its own prompt-grouped fold, are merged by averaging LoRA/head weights. All folds share one adapter initialisation seed, which is what keeps averaging well-behaved. |
| Position bias (A vs B) | Training randomly swaps the responses and permutes labels; inference averages the original and swapped orderings. |
| Teacher leakage into its own targets | Teacher logits for a row come only from a teacher that never trained on that row's fold. A final holdout (whole prompts) is never touched by any teacher or student. |
| Long conversations | Token-budgeted prompt construction: the prompt gets a capped share, the shorter response donates unused budget to the longer one, and truncation keeps head and tail. |

```
        folds 0..K-1 (prompt-grouped)                 holdout (never used for training)
              |
   teacher (fold k held out) --> OOF soft logits (symmetrised over A/B order)
              |
   student k  <-- CE + KL(teacher) on folds != k, early-stopped on fold k
              |
   average K student adapters --> merged.pt --> swap-TTA --> (temperature) --> probabilities
```

## Layout

```
src/arena_distill/
  data.py       parsing, prompt-grouped folds + holdout, token-budget encoding, swap augmentation
  model.py      decoder LLM + 3-way head + LoRA, presets (tiny / 1.5B / 3B / 7B-4bit / gemma2-9B-4bit)
  distill.py    CE + temperature-scaled KL objective
  engine.py     training loop, length-sorted inference, adapter averaging, swap TTA
  metrics.py    log loss, accuracy, temperature calibration
  baselines.py  prior and length/style logistic regression
  cli.py        stages: baseline | teacher | student | merge | predict
tests/          13 tests incl. an end-to-end teacher -> student -> merge -> predict run
scripts/run_pipeline.sh, notebooks/kaggle_run.ipynb
```

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                   # CPU only, a few seconds

# quick CPU sanity run on a small sample
python -m arena_distill.cli teacher --data train.csv --preset tiny --fold 0 --n_folds 2 \
       --max_rows 400 --max_steps 5 --out outputs/smoke

# full pipeline (GPU)
scripts/run_pipeline.sh train.csv outputs qwen7b-4bit qwen1.5b 5
```

Input CSV format: `id, prompt, response_a, response_b, winner_model_a, winner_model_b, winner_tie` with prompt/response columns holding JSON lists of turns (the `lmarena-ai/arena-human-preference-55k` format).

## Measured results

All numbers below are real, from a scaled-down run on a free Kaggle T4 (raw files in `results/kaggle_t4/`):
9,000 rows sampled from the 55k set, 3 prompt-grouped folds, 10% of prompts held out, max length 512 tokens,
fp16, seed 42. Teacher = Qwen2.5-1.5B-Instruct, student = Qwen2.5-0.5B-Instruct, one epoch per fold.

**Final holdout** (merged student, 899 rows from prompts no model trained on):

| Model | Log loss | Accuracy |
|---|---|---|
| Class prior | 1.0979 | 0.343 |
| Length / style logistic regression | 1.0576 | 0.442 |
| Merged distilled student (no TTA) | **1.0392** | 0.484 |
| Merged distilled student + swap-TTA | 1.0408 | 0.486 |
| + temperature (T = 0.55, fit on these same rows, optimistic) | 1.0268 | 0.484 |

The baselines were scored on 893 rows of the same split, the student on 899, so the comparison is close but not row-for-row identical.

**Per-fold out-of-fold results** (swap-TTA, each model on its own held-out fold, about 2,700 rows):

| Fold | Teacher 1.5B | Student 0.5B (distilled) |
|---|---|---|
| 0 | 1.0643 | 1.0379 |
| 1 | 1.0440 | 1.0448 |
| 2 | 1.0414 | 1.0434 |
| mean | 1.0499 | 1.0420 |

What this does and does not show: the distilled, averaged student beats both baselines by a small margin
(about 0.02 log loss over the logistic regression) and averaged slightly better than its own teacher,
but the folds differ by a few hundredths and the holdout has only 899 rows, so the gaps are within noise
of each other. Swap-TTA did not help on the holdout (1.0408 vs 1.0392). This is a small-scale run, not a
competition-grade result, and no leaderboard claim is made.

## Known limitations

- Averaging LoRA A and B matrices separately is only an approximation to averaging the weight updates; it relies on the shared initialisation seed and may underperform a plain ensemble of predictions. Both are cheap to compare on the holdout.
- The temperature fit in `predict` is scored on the rows it is fit on, so that number is optimistic. Fit it on out-of-fold logits for an unbiased estimate.
- The reported run is small (9,000 rows, 512 tokens, 1.5B teacher). Larger teachers, more data and longer context are untested here.
- The merged-adapter result was not compared against a plain ensemble of the three student predictions.
- 4-bit presets require `bitsandbytes` and a CUDA GPU.

## Notes

Parts of this code were written with AI assistance (Claude) and reviewed and run by the author. The fine-tuned result above is from a scaled-down Kaggle T4 run and makes no leaderboard claim.
