import subprocess, os, glob
os.makedirs('/kaggle/working/arena-distill', exist_ok=True)
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh('tar xzf /kaggle/input/arena-pref-55k/arena_distill_src.tgz -C /kaggle/working/arena-distill 2>/dev/null || true')
sh('pip uninstall -y torchao || true')
def find(tag):
    c = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True) if tag in p]
    assert c, tag
    return c[0]
t, s = find('1.5b-instruct'), find('0.5b-instruct')
env = f'PYTHONPATH=/kaggle/working/arena-distill/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DTYPE=fp16 EXTRA="--max_rows 9000 --max_len 512" TEACHER_PATH={t} STUDENT_PATH={s}'
sh(f'cd /kaggle/working/arena-distill && {env} bash scripts/run_pipeline.sh /kaggle/input/arena-pref-55k/train.csv /kaggle/working/outputs qwen1.5b tiny 3')
