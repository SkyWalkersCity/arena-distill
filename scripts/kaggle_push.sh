#!/usr/bin/env bash
# Needs ~/.kaggle/kaggle.json. Usage: scripts/kaggle_push.sh /path/to/train.csv KAGGLE_USERNAME
set -euo pipefail
CSV=${1:?train.csv}; USER=${2:?kaggle username}; W=$(mktemp -d)
mkdir -p $W/data $W/kernel
cp "$CSV" $W/data/train.csv
cat > $W/data/dataset-metadata.json <<J
{"title":"arena-pref-55k","id":"$USER/arena-pref-55k","licenses":[{"name":"Apache 2.0"}]}
J
tar --exclude=.git --exclude=outputs -czf $W/data/arena_distill_src.tgz -C "$(dirname "$0")/.." .
kaggle datasets create -p $W/data || kaggle datasets version -p $W/data -m update
cat > $W/kernel/run.py <<'J'
import subprocess, os
os.makedirs('/kaggle/working/arena-distill', exist_ok=True)
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh('tar xzf /kaggle/input/arena-pref-55k/arena_distill_src.tgz -C /kaggle/working/arena-distill')
sh('pip -q install peft==0.13.2 transformers==4.46.3 accelerate==1.1.1 && pip -q install -e /kaggle/working/arena-distill')
sh('cd /kaggle/working/arena-distill && DTYPE=fp16 EXTRA="--max_rows 9000 --max_len 512" scripts/run_pipeline.sh /kaggle/input/arena-pref-55k/train.csv /kaggle/working/outputs qwen1.5b tiny 3')
J
cat > $W/kernel/kernel-metadata.json <<J
{"id":"$USER/arena-distill-run","title":"arena-distill-run","code_file":"run.py","language":"python","kernel_type":"script","is_private":true,"enable_gpu":true,"enable_internet":true,"dataset_sources":["$USER/arena-pref-55k"]}
J
kaggle kernels push -p $W/kernel
echo "pushed; fetch with: kaggle kernels output $USER/arena-distill-run -p results/kaggle"
