r"""
E1: α 系统扫描训练脚本（Reward Shaping Failure 验证）

目标：系统扫描 fairness_alpha α∈[0, 5]，验证"不存在中间 α 同时满足
     信号有效与不干扰学习"的命题（C3）。

设计：
  - α 值（10 点，覆盖 4 个数量级）：
        [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
  - fairness_mode: per_step（I1 风格，每步注入 α·λ·Fairness(s)）
  - EGT 模式: dynamic（论文 §6.5 在 dynamic-EGT 配置上做 α 扫描）
  - FDM: 启用（保持与 v36 一致）
  - 种子: 42, 43, 44（3 种子）
  - 总训练数: 10 α × 3 seeds = 30 runs
  - 单 run 约 4-5 小时（700 episodes × 1200 steps），30 runs 约 120-150 小时（5-7 天）

目录命名: train_v2_e1_a{α}_s{seed}
  例: train_v2_e1_a0.5_s42

用法（PowerShell）:
  cd e:\studio\workspace\egt-marl-emergency-response
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e1_alpha_sweep.py --start 0 --end 30
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e1_alpha_sweep.py --start 0 --end 10   # 仅 α=0.0 × 3 seeds
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e1_alpha_sweep.py --start 0 --end 1    # 仅第 0 个 run（快速测试）
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# ===== 实验配置 =====
ALPHA_VALUES = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
SEEDS = [42, 43, 44]
FAIRNESS_MODE = "per_step"  # I1 风格：每步注入
EGT_MODE = "dynamic"        # 在 dynamic-EGT 上做 α 扫描
FUNCTIONAL_MASK = 1         # 保持 FDM 启用（与 v36 一致）

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON = r"D:\Program Files\Python\Python313\python.exe"
TRAIN_SCRIPT = str(Path(__file__).resolve().parent / "train.py")


def build_run_list():
    """构建 (alpha, seed) 组合列表，按 α 升序、seed 升序排列。"""
    runs = []
    for alpha in ALPHA_VALUES:
        for seed in SEEDS:
            runs.append((alpha, seed))
    return runs


def alpha_dir_name(alpha: float) -> str:
    """α=0.0 -> a0.0, α=0.5 -> a0.5, α=1.0 -> a1.0"""
    return f"a{alpha}"


def run_single(alpha: float, seed: int) -> int:
    """启动单次训练，返回 subprocess 返回码。"""
    save_dir = PROJECT_ROOT / f"train_v2_e1_{alpha_dir_name(alpha)}_s{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        PYTHON, TRAIN_SCRIPT,
        "--save_dir", str(save_dir),
        "--seed", str(seed),
        "--egt_mode", EGT_MODE,
        "--fairness_alpha", str(alpha),
        "--fairness_mode", FAIRNESS_MODE,
        "--functional_mask", str(FUNCTIONAL_MASK),
    ]
    print(f"\n{'='*70}")
    print(f"[E1] α={alpha}, seed={seed}, mode={FAIRNESS_MODE}, egt={EGT_MODE}")
    print(f"     save_dir={save_dir}")
    print(f"     cmd={' '.join(cmd)}")
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    # 同步运行（批量脚本顺序执行，避免 GPU 资源冲突）
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    print(f"\n[E1] α={alpha}, seed={seed} done in {elapsed/3600:.2f}h, rc={result.returncode}", flush=True)
    return result.returncode


def main():
    p = argparse.ArgumentParser(description="E1: α 系统扫描批量训练")
    p.add_argument("--start", type=int, default=0, help="起始 run 索引（含），用于断点续跑")
    p.add_argument("--end", type=int, default=None, help="结束 run 索引（不含），默认全部")
    p.add_argument("--dry_run", action="store_true", help="只打印计划不执行")
    args = p.parse_args()

    runs = build_run_list()
    total = len(runs)
    end = args.end if args.end is not None else total
    runs_slice = runs[args.start:end]

    print(f"E1 α 扫描批量训练")
    print(f"  α values: {ALPHA_VALUES}")
    print(f"  seeds: {SEEDS}")
    print(f"  fairness_mode: {FAIRNESS_MODE}")
    print(f"  egt_mode: {EGT_MODE}")
    print(f"  functional_mask: {FUNCTIONAL_MASK}")
    print(f"  total runs: {total}, executing: {len(runs_slice)} (index {args.start}:{end})")
    print()

    if args.dry_run:
        for i, (alpha, seed) in enumerate(runs_slice):
            print(f"  [{args.start+i}] α={alpha}, seed={seed}, dir=train_v2_e1_{alpha_dir_name(alpha)}_s{seed}")
        return

    failures = []
    for i, (alpha, seed) in enumerate(runs_slice):
        idx = args.start + i
        print(f"\n>>> Progress: run {idx}/{end} (failures so far: {len(failures)})", flush=True)
        rc = run_single(alpha, seed)
        if rc != 0:
            failures.append((alpha, seed, rc))
            print(f"WARNING: run α={alpha} seed={seed} failed (rc={rc}), continuing...", flush=True)

    print(f"\n{'='*70}")
    print(f"E1 批量训练完成: {len(runs_slice)-len(failures)}/{len(runs_slice)} succeeded")
    if failures:
        print(f"Failures:")
        for alpha, seed, rc in failures:
            print(f"  α={alpha}, seed={seed}, rc={rc}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
