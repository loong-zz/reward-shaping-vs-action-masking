r"""
E2: FDM Controlled Ablation 训练脚本

目标：在相同训练配置下，仅切换 FDM on/off，隔离 FDM 对性能的贡献。
     修复审计发现的"v22 vs v36 非 controlled ablation"问题。

设计：
  - FDM: on / off（2 组）
  - EGT 模式: dynamic / fixed / off（3 组）
  - 种子: 42, 43, 44（3 种子）
  - fairness_alpha: 0.0（不注入 reward shaping，纯 FDM 消融）
  - 总训练数: 2 FDM × 3 EGT × 3 seeds = 18 runs
  - 单 run 约 4-5 小时，18 runs 约 70-90 小时（3-4 天）

注意：FDM off 时回退到角色掩码（marl_layer.py:582-583），不是完全无掩码。
      这是 desired baseline——比较"功能分化掩码"vs"基础角色掩码"。

目录命名: train_v2_e2_fdm{on/off}_{egt_mode}_s{seed}
  例: train_v2_e2_fdmon_fixed_s42

用法（PowerShell）:
  cd e:\studio\workspace\egt-marl-emergency-response
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e2_fdm_ablation.py
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e2_fdm_ablation.py --start 0 --end 6   # 仅 fdmon × 3 egt × 3 seeds
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e2_fdm_ablation.py --start 0 --end 1   # 仅第 0 个 run（快速测试）
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

# ===== 实验配置 =====
FDM_STATES = [1, 0]  # 1=on, 0=off；先跑 on 作为基线参照，再跑 off
EGT_MODES = ["dynamic", "fixed", "off"]
SEEDS = [42, 43, 44]
FAIRNESS_ALPHA = 0.0  # E2 不注入 reward shaping，纯 FDM 消融
FAIRNESS_MODE = "none"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON = r"D:\Program Files\Python\Python313\python.exe"
TRAIN_SCRIPT = str(Path(__file__).resolve().parent / "train.py")


def build_run_list():
    """构建 (fdm, egt_mode, seed) 组合列表。"""
    runs = []
    for fdm in FDM_STATES:
        for egt in EGT_MODES:
            for seed in SEEDS:
                runs.append((fdm, egt, seed))
    return runs


def run_single(fdm: int, egt_mode: str, seed: int) -> int:
    """启动单次训练，返回 subprocess 返回码。"""
    fdm_label = "fdmon" if fdm == 1 else "fdmoff"
    save_dir = PROJECT_ROOT / f"train_v2_e2_{fdm_label}_{egt_mode}_s{seed}"
    save_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        PYTHON, TRAIN_SCRIPT,
        "--save_dir", str(save_dir),
        "--seed", str(seed),
        "--egt_mode", egt_mode,
        "--fairness_alpha", str(FAIRNESS_ALPHA),
        "--fairness_mode", FAIRNESS_MODE,
        "--functional_mask", str(fdm),
    ]
    print(f"\n{'='*70}")
    print(f"[E2] FDM={'on' if fdm==1 else 'off'}, egt={egt_mode}, seed={seed}")
    print(f"     save_dir={save_dir}")
    print(f"     cmd={' '.join(cmd)}")
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    print(f"\n[E2] FDM={fdm}, egt={egt_mode}, seed={seed} done in {elapsed/3600:.2f}h, rc={result.returncode}", flush=True)
    return result.returncode


def main():
    p = argparse.ArgumentParser(description="E2: FDM Controlled Ablation 批量训练")
    p.add_argument("--start", type=int, default=0, help="起始 run 索引（含）")
    p.add_argument("--end", type=int, default=None, help="结束 run 索引（不含），默认全部")
    p.add_argument("--dry_run", action="store_true", help="只打印计划不执行")
    args = p.parse_args()

    runs = build_run_list()
    total = len(runs)
    end = args.end if args.end is not None else total
    runs_slice = runs[args.start:end]

    print(f"E2 FDM Controlled Ablation 批量训练")
    print(f"  FDM states: {['on' if f==1 else 'off' for f in FDM_STATES]}")
    print(f"  EGT modes: {EGT_MODES}")
    print(f"  seeds: {SEEDS}")
    print(f"  fairness_alpha: {FAIRNESS_ALPHA} (none, 纯 FDM 消融)")
    print(f"  total runs: {total}, executing: {len(runs_slice)} (index {args.start}:{end})")
    print()

    if args.dry_run:
        for i, (fdm, egt, seed) in enumerate(runs_slice):
            fdm_label = "on" if fdm == 1 else "off"
            print(f"  [{args.start+i}] FDM={fdm_label}, egt={egt}, seed={seed}, dir=train_v2_e2_fdm{fdm_label}_{egt}_s{seed}")
        return

    failures = []
    for i, (fdm, egt, seed) in enumerate(runs_slice):
        idx = args.start + i
        print(f"\n>>> Progress: run {idx}/{end} (failures so far: {len(failures)})", flush=True)
        rc = run_single(fdm, egt, seed)
        if rc != 0:
            failures.append((fdm, egt, seed, rc))
            print(f"WARNING: run FDM={fdm} egt={egt} seed={seed} failed (rc={rc}), continuing...", flush=True)

    print(f"\n{'='*70}")
    print(f"E2 批量训练完成: {len(runs_slice)-len(failures)}/{len(runs_slice)} succeeded")
    if failures:
        print(f"Failures:")
        for fdm, egt, seed, rc in failures:
            print(f"  FDM={fdm}, egt={egt}, seed={seed}, rc={rc}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
