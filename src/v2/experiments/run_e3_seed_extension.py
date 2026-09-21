r"""
E3: 扩种子训练（seed extension，验证统计结论）

目标：为论文 v2 的两个关键结论补充新种子（45/46），将 n=3 扩到 n=5：
  1. H1 不稳定区假设（α=4 种子依赖坍缩、α=5 恢复、α=0 基线）
  2. H2 核心检验（FDM on/off × EGT fixed 配对比较，p=0.0038 的那个格子）

设计：
  - E1 部分: α ∈ {0.0, 4.0, 5.0} × seeds {45, 46} = 6 runs
      （fairness_mode=per_step, egt=dynamic, FDM on，与 E1 完全一致）
  - E2 部分: FDM ∈ {on, off} × EGT=fixed × seeds {45, 46} = 4 runs
      （fairness_alpha=0, mode=none，与 E2 完全一致）
  - 每个 run 训练完成后立即评估（greedy + ε-greedy, 100 ep）
  - 优先级排序：α=4（最关键）→ H2 配对 → α=0 基线 → α=5 恢复
  - 单 run 训练约 4-5h + 评估约 0.5h，总计 10 runs 约 45-55h

目录命名（与 E1/E2 完全一致，仅 seed 扩展）:
  train_v2_e1_a{α}_s{45,46}, train_v2_e2_fdm{on/off}_fixed_s{45,46}

断点续跑：已存在 eval_greedy.json 的 run 自动跳过（--skip_existing 默认开启）。

用法（PowerShell）:
  cd e:\studio\workspace\egt-marl-emergency-response
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e3_seed_extension.py
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_e3_seed_extension.py --dry_run
"""

import argparse
import subprocess
import time
from pathlib import Path

# ===== 评估配置（与 run_eval_e1_e2.py 一致） =====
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

NEW_SEEDS = [45, 46]


def build_run_list():
    """构建 run 列表，按优先级排序。

    每项: (save_dir, train_args, functional_mask, label)
    train_args 为 train.py 的额外 CLI 参数。
    """
    runs = []

    # --- 优先级 1: E1 α=4（不稳定区假设，最关键） ---
    for seed in NEW_SEEDS:
        d = PROJECT_ROOT / f"train_v2_e1_a4.0_s{seed}"
        args = ["--egt_mode", "dynamic", "--fairness_alpha", "4.0",
                "--fairness_mode", "per_step", "--functional_mask", "1"]
        runs.append((d, args, True, f"E1 α=4.0 s={seed}"))

    # --- 优先级 2: H2 核心格子 FDM on/off × EGT fixed（配对保持相邻） ---
    for seed in NEW_SEEDS:
        for fdm_label, fdm in [("fdmon", "1"), ("fdmoff", "0")]:
            d = PROJECT_ROOT / f"train_v2_e2_{fdm_label}_fixed_s{seed}"
            args = ["--egt_mode", "fixed", "--fairness_alpha", "0.0",
                    "--fairness_mode", "none", "--functional_mask", fdm]
            runs.append((d, args, fdm == "1", f"E2 {fdm_label} fixed s={seed}"))

    # --- 优先级 3: E1 α=0 基线 ---
    for seed in NEW_SEEDS:
        d = PROJECT_ROOT / f"train_v2_e1_a0.0_s{seed}"
        args = ["--egt_mode", "dynamic", "--fairness_alpha", "0.0",
                "--fairness_mode", "per_step", "--functional_mask", "1"]
        runs.append((d, args, True, f"E1 α=0.0 s={seed}"))

    # --- 优先级 4: E1 α=5 恢复点 ---
    for seed in NEW_SEEDS:
        d = PROJECT_ROOT / f"train_v2_e1_a5.0_s{seed}"
        args = ["--egt_mode", "dynamic", "--fairness_alpha", "5.0",
                "--fairness_mode", "per_step", "--functional_mask", "1"]
        runs.append((d, args, True, f"E1 α=5.0 s={seed}"))

    return runs


def run_training(save_dir: Path, train_args: list[str], label: str) -> int:
    """启动单次训练，返回 subprocess 返回码。"""
    save_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, TRAIN_SCRIPT,
           "--save_dir", str(save_dir),
           "--seed", str(save_dir.name.rsplit("_s", 1)[1])] + train_args
    print(f"\n{'='*70}")
    print(f"[E3-TRAIN] {label}")
    print(f"           save_dir={save_dir}")
    print(f"           cmd={' '.join(cmd)}")
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - t0
    print(f"\n[E3-TRAIN] {label} done in {elapsed/3600:.2f}h, rc={result.returncode}", flush=True)
    return result.returncode


def run_evaluation(save_dir: Path, functional_mask: bool, label: str) -> tuple[bool, bool]:
    """评估单个模型 (greedy + ε-greedy)，返回 (greedy_ok, eps_ok)。"""
    ckpt = save_dir / "best.pt"
    if not ckpt.exists():
        print(f"  [E3-EVAL] {label}: best.pt not found, skip eval", flush=True)
        return False, False

    ok = {}
    for mode_name, extra_args in [
        ("greedy", []),
        ("eps_greedy", ["--no_greedy", "--eps", str(EPS_GREEDY)]),
    ]:
        out_file = save_dir / f"eval_{mode_name}.json"
        if out_file.exists():
            print(f"  [E3-EVAL] {label} {mode_name}: exists, skip", flush=True)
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
        print(f"  [E3-EVAL] {label} {mode_name}: running...", flush=True)
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT),
                                capture_output=True, text=True)
        ok[mode_name] = result.returncode == 0
        status = "done" if ok[mode_name] else f"FAILED rc={result.returncode}"
        print(f"  [E3-EVAL] {label} {mode_name}: {status} in {(time.time()-t0):.0f}s", flush=True)
        if not ok[mode_name] and result.stderr:
            for line in result.stderr.strip().split("\n")[-5:]:
                print(f"    {line}", flush=True)

    return ok.get("greedy", False), ok.get("eps_greedy", False)


def main():
    p = argparse.ArgumentParser(description="E3: 扩种子训练（α∈{0,4,5} + H2 核心 × seeds 45/46）")
    p.add_argument("--start", type=int, default=0, help="起始 run 索引（含）")
    p.add_argument("--end", type=int, default=None, help="结束 run 索引（不含），默认全部")
    p.add_argument("--dry_run", action="store_true", help="只打印计划不执行")
    p.add_argument("--skip_existing", action="store_true", default=True,
                   help="跳过已完成评估的 run（默认开启）")
    args = p.parse_args()

    runs = build_run_list()
    total = len(runs)
    end = args.end if args.end is not None else total
    runs_slice = runs[args.start:end]

    print(f"E3 扩种子训练（seeds 45/46）")
    print(f"  total runs: {total}, executing: {len(runs_slice)} (index {args.start}:{end})")
    print(f"  每个顺序: train (~4-5h) -> eval greedy + eps (100 ep)\n")

    if args.dry_run:
        for i, (d, a, fdm, label) in enumerate(runs_slice):
            done = "✓ 已完成" if (d / "eval_greedy.json").exists() else " "
            print(f"  [{args.start+i}] {done} {label}  dir={d.name}")
        return

    failures = []
    t_start = time.time()
    for i, (save_dir, train_args, fdm, label) in enumerate(runs_slice):
        idx = args.start + i
        elapsed = (time.time() - t_start) / 3600
        print(f"\n>>> Progress: run {idx}/{end} (elapsed: {elapsed:.1f}h, "
              f"failures: {len(failures)})", flush=True)

        if args.skip_existing and (save_dir / "eval_greedy.json").exists():
            print(f"  SKIP {label}: eval_greedy.json already exists", flush=True)
            continue

        rc = run_training(save_dir, train_args, label)
        if rc != 0:
            failures.append((label, "train", rc))
            print(f"WARNING: train {label} failed (rc={rc}), continuing...", flush=True)
            continue

        g_ok, e_ok = run_evaluation(save_dir, fdm, label)
        if not (g_ok and e_ok):
            failures.append((label, "eval", 0))

    print(f"\n{'='*70}")
    print(f"E3 扩种子训练完成: {len(runs_slice)-len(failures)}/{len(runs_slice)} succeeded")
    if failures:
        print("Failures:")
        for label, stage, rc in failures:
            print(f"  {label}: {stage} rc={rc}")
    print(f"总耗时: {(time.time()-t_start)/3600:.1f}h")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
