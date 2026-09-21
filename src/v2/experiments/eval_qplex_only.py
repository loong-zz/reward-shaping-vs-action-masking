"""评估 QPLEX 三种子（greedy + ε-greedy）。"""
import sys
from pathlib import Path
SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from v2.experiments.batch_eval_sota import run_one

base = Path("..")
exps = [
    ("train_v2_qplex_s42", "QPLEX"),
    ("train_v2_qplex_s43", "QPLEX"),
    ("train_v2_qplex_s44", "QPLEX"),
]
for dirname, algo in exps:
    ckpt_dir = base / dirname
    print(f"=== {dirname} ({algo}) greedy ===")
    run_one(ckpt_dir, algo, greedy=True)
    print(f"=== {dirname} ({algo}) eps-greedy ===")
    run_one(ckpt_dir, algo, greedy=False)
print("QPLEX eval all done")
