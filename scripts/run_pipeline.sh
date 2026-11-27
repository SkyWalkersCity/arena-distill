#!/usr/bin/env bash
# Full pipeline. Usage: scripts/run_pipeline.sh data/train.csv outputs TEACHER_PRESET STUDENT_PRESET [N_FOLDS]
set -euo pipefail
DATA=${1:?train csv}; OUT=${2:-outputs}; TEACHER=${3:-qwen7b-4bit}; STUDENT=${4:-qwen1.5b}; K=${5:-5}
COMMON="--data $DATA --n_folds $K --holdout_frac 0.1 --seed 42 --dtype ${DTYPE:-bf16} ${EXTRA:-}"

python -m arena_distill.cli baseline $COMMON --out "$OUT/baselines"
for f in $(seq 0 $((K-1))); do
  python -m arena_distill.cli teacher $COMMON --preset "$TEACHER" ${TEACHER_PATH:+--model_name $TEACHER_PATH} --fold "$f" --out "$OUT/teacher"
done
for f in $(seq 0 $((K-1))); do
  python -m arena_distill.cli student $COMMON --preset "$STUDENT" ${STUDENT_PATH:+--model_name $STUDENT_PATH} --fold "$f" --teacher_dir "$OUT/teacher" --out "$OUT/student"
done
python -m arena_distill.cli merge --student_dir "$OUT/student" --out "$OUT/merged.pt"
python -m arena_distill.cli predict $COMMON --preset "$STUDENT" ${STUDENT_PATH:+--model_name $STUDENT_PATH} --state "$OUT/merged.pt" --holdout_only --out "$OUT/holdout_predictions.csv"
