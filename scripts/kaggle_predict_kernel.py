import subprocess, os, glob
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh('find /kaggle/input -maxdepth 4 | head -30')
def g(name):
    c = glob.glob(f'/kaggle/input/**/{name}', recursive=True); assert c, name; return c[0]
os.makedirs('/kaggle/working/arena-distill', exist_ok=True)
sh(f'tar xzf {g("arena_distill_src.tgz")} -C /kaggle/working/arena-distill')
sh('ls /kaggle/working/arena-distill/src; pip uninstall -y torchao || true')
s = os.path.dirname([p for p in glob.glob('/kaggle/input/**/config.json', recursive=True) if '0.5b-instruct' in p][0])
env = 'PYTHONPATH=/kaggle/working/arena-distill/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1'
common = f'--data {g("train.csv")} --n_folds 3 --holdout_frac 0.1 --seed 42 --dtype fp16 --max_rows 9000 --max_len 512'
os.makedirs('/kaggle/working/outputs', exist_ok=True)
sh(f'cd /kaggle/working/arena-distill && {env} python -m arena_distill.cli predict {common} --preset tiny --model_name {s} --state {g("merged.pt")} --holdout_only --no_grad_ckpt --out /kaggle/working/outputs/holdout_predictions.csv')
