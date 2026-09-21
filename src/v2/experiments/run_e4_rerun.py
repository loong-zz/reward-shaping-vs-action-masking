r"""
E4: Bug 修复后重跑（Noisy DQN 修复 + RNG 种子绑定 + SHARE 奖励修补消融）

背景：
  审稿发现两个代码 bug：
    1. NoisyLinear.forward() 在 eval() 模式下跳过噪声（compute_td_loss 未调 train()）
    2. 探索 RNG 固定 seed=42，不同训练种子共享同一 ε-greedy 序列
  修复后需重跑关键格子验证 H1/H2 结论是否动摇。

设计：
  A. H2 核心重跑：FDM on/off × EGT fixed × seeds 42-46 = 10 runs
  B. E1 关键格子重跑：α ∈ {0, 4, 5} × seeds 42-46 = 15 runs
  C. SHARE 修补消融：FDM off × EGT fixed × seeds 42-44 × fix_share_reward = 3 runs
  总计 28 runs

优先级排序：
  1. H2 FDM on/off（核心统计结论）× 5 seeds = 10 runs
  2. E1 α=4（不稳定区最关键）× 5 seeds = 5 runs
  3. SHARE 修补消融 × 3 seeds = 3 runs
  4. E1 α=0 基线 × 5 seeds = 5 runs
  5. E1 α=5 恢复点 × 5 seeds = 5 runs

用法（PowerShell）:
  cd e:\studio\workspace\egt-marl-emergency-response
  python src\v2\experiments\run_e4_rerun.py --dry_run
  python src\v2\experiments\run_e4_rerun.py
  python src\v2\experiments\run_e4_rerun.py --start 0 --end 10
"""

import argparse
import subprocess
import time
from pathlib import Path

NUM_EPISODES = 100
NUM_AGENTS = 15
NUM_CASUALTIES = 50
MAX_STEPS = 1200
EVAL_SEED = 1000
EPS_GREEDY = 0.05

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON = r"D:\Program Files\Python\Python313\python.exe"
TRAIN_SCRIPT = str(Path(__file__).resolve().parent / "train.py")
EVAL_SCRIPT = str(Path(__file__).resolve().parent / "evaluate.py")

ALL_SEEDS = [42, 43, 44, 45, 46]
SHARE_SEEDS = [42, 43, 44]


def build_run_list():
    runs = []

    # --- 优先级 1: H2 核心 FDM on/off × EGT fixed × 5 seeds ---
    for seed in ALL_SEEDS:
        for fdm_label, fdm in [("fdmon", "1"), ("fdmoff", "0")]:
            d = PROJECT_ROOT / f"train_v2_rerun_e2_{fdm_label}_fixed_s{seed}"
            args = ["--egt_mode", "fixed", "--fairness_alpha", "0.0",
                    "--fairness_mode", "none", "--functional_mask", fdm]
            runs.append((d, args, fdm == "1", False, f"H2 {fdm_label} fixed s={seed}"))

    # --- 优先级 2: E1 α=4 × 5 seeds ---
    for seed in ALL_SEEDS:
        d = PROJECT_ROOT / f"train_v2_rerun_e1_a4.0_s{seed}"
        args = ["--egt_mode", "dynamic", "--fairness_alpha", "4.0",
                "--fairness_mode", "per_step", "--functional_mask", "1"]
        runs.append((d, args, True, False, f"E1 α=4.0 s={seed}"))

    # --- 优先级 3: SHARE 修补消融 FDM off × EGT fixed × 3 seeds ---
    for seed in SHARE_SEEDS:
        d = PROJECT_ROOT / f"train_v2_rerun_e2_fdmonlyshareoff_fixed_s{seed}"
        args = ["--egt_mode", "fixed", "--fairness_alpha", "0.0",
                "--fairness_mode", "none", "--functional_mask", "0",
                "--fix_share_reward"]
        runs.append((d, args, False, True, f"SHARE-fix FDM-off fixed s={seed}"))

    # --- 优先级 4: E1 α=0 基线 × 5 seeds ---
    for seed in ALL_SEEDS:
        d = PROJECT_ROOT / f"train_v2_rerun_e1_a0.0_s{seed}"
        args = ["--egt_mode", "dynamic", "--fairness_alpha", "0.0",
                "--fairness_mode", "per_step", "--functional_mask", "1"]
        runs.append((d, args, True, False, f"E1 α=0.0 s={seed}"))

    # --- 优先级 5: E1 α=5 恢复点 × 5 seeds ---
    for seed in ALL_SEEDS:
        d = PROJECT_ROOT / f"train_v2_rerun_e1_a5.0_s{seed}"
        args = ["--egt_mode", "dynamic", "--fairness_alpha", "5.0",
                "--fairness_mode", "per_step", "--functional_mask", "1"]
        runs.append((d, args, True, False, f"E1 α=5.0 s={seed}"))

    return runs


def run_training(save_dir, train_args, label):
    save_dir.mkdir(parents=True, exist_ok=True)
    seed = int(str(save_dir).rsplit("_s", 1)[1])
    cmd = [PYTHON, TRAIN_SCRIPT,
           "--save_dir", str(save_dir),
           "--seed", str(seed)] + train_args
    print(f"\n{'='*70}")
    print(f"[RERUN-TRAIN] {label}")
    print(f"              save_dir={save_dir.name}")
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    print(f"\n[RERUN-TRAIN] {label} done in {elapsed/3600:.2f}h, rc={result.returncode}", flush=True)
    return result.returncode


def run_evaluation(save_dir, functional_mask, label):
    ckpt = save_dir / "best.pt"
    if not ckpt.exists():
        print(f"  [RERUN-EVAL] {label}: best.pt not found, skip", flush=True)
        return False, False

    ok = {}
    for mode_name, extra_args in [
        ("greedy", []),
        ("eps_greedy", ["--no_greedy", "--eps", str(EPS_GREEDY)]),
    ]:
        out_file = save_dir / f"eval_{mode_name}.json"
        if out_file.exists():
            print(f"  [RERUN-EVAL] {label} {mode_name}: exists, skip", flush=True)
            ok[mode_name] = True
            continue

        cmd = [PYTHON, EVAL_SCRIPT,
               "--checkpoint", str(ckpt),
               "--num_episodes", str(NUM_EPISODES),
               "--num_agents", str(NUM_AGENTS),
               "--num_casualties", str(NUM_CASUALTIES),
               "--max_steps", str(MAX_STEPS),
               "--seed", str(EVAL_SEED)] + extra_args
        if functional_mask:
            cmd.append("--functional_mask")

        t0 = time.time()
        print(f"  [RERUN-EVAL] {label} {mode_name}: running...", flush=True)
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT),
                                capture_output=True, text=True)
        ok[mode_name] = result.returncode == 0
        status = "done" if ok[mode_name] else f"FAILED rc={result.returncode}"
        print(f"  [RERUN-EVAL] {label} {mode_name}: {status} in {(time.time()-t0):.0f}s", flush=True)
        if not ok[mode_name] and result.stderr:
            for line in result.stderr.strip().split("\n")[-5:]:
                print(f"    {line}", flush=True)

    return ok.get("greedy", False), ok.get("eps_greedy", False)


def main():
    p = argparse.ArgumentParser(description="E4: Bug 修复后重跑（28 runs）")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--skip_existing", action="store_true", default=True)
    args = p.parse_args()

    runs = build_run_list()
    total = len(runs)
    end = args.end if args.end is not None else total
    runs_slice = runs[args.start:end]

    print(f"E4 Bug 修复后重跑")
    print(f"  total: {total} runs, executing: {len(runs_slice)} (index {args.start}:{end})\n")

    if args.dry_run:
        for i, (d, a, fdm, fix_share, label) in enumerate(runs_slice):
            done = "done" if (d / "eval_greedy.json").exists() else "    "
            print(f"  [{args.start+i}] [{done}] {label}  dir={d.name}")
        return

    failures = []
    t_start = time.time()
    for i, (save_dir, train_args, fdm, fix_share, label) in enumerate(runs_slice):
        idx = args.start + i
        elapsed = (time.time() - t_start) / 3600
        print(f"\n>>> Progress: run {idx}/{end} (elapsed: {elapsed:.1f}h, "
              f"failures: {len(failures)})", flush=True)

        if args.skip_existing and (save_dir / "eval_greedy.json").exists():
            print(f"  SKIP {label}: eval_greedy.json exists", flush=True)
            continue

        rc = run_training(save_dir, train_args, label)
        if rc != 0:
            failures.append((label, "train", rc))
            print(f"WARNING: train {label} failed, continuing...", flush=True)
            continue

        g_ok, e_ok = run_evaluation(save_dir, fdm, label)
        if not (g_ok and e_ok):
            failures.append((label, "eval", 0))

    print(f"\n{'='*70}")
    print(f"E4 重跑完成: {len(runs_slice)-len(failures)}/{len(runs_slice)} succeeded")
    if failures:
        print("Failures:")
        for label, stage, rc in failures:
            print(f"  {label} ({stage}, rc={rc})")


if __name__ == "__main__":
    main()
