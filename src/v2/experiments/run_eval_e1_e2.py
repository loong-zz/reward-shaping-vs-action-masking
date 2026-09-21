r"""
批量评估 E1 (α 扫描) 和 E2 (FDM ablation) 的全部 48 个模型。

每个模型评估两次：
  - greedy (纯贪心，eps=0)
  - ε-greedy (eps=0.05)

总计: 48 模型 × 2 模式 = 96 次评估，每次 100 ep × 1200 steps。

评估配置:
  - num_episodes: 100
  - num_agents: 15 (final_phase)
  - num_casualties: 50
  - max_steps: 1200
  - seed: 1000 (固定评估种子)

输出:
  - E1: train_v2_e1_a{α}_s{seed}/eval_greedy.json, eval_eps_greedy.json
  - E2: train_v2_e2_fdm{on/off}_{egt}_s{seed}/eval_greedy.json, eval_eps_greedy.json

用法（PowerShell）:
  cd e:\studio\workspace\egt-marl-emergency-response
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_eval_e1_e2.py
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_eval_e1_e2.py --start 0 --end 48   # 评估前 24 个模型
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_eval_e1_e2.py --dry_run            # 预览计划
  & "D:\Program Files\Python\Python313\python.exe" src\v2\experiments\run_eval_e1_e2.py --skip_existing     # 跳过已完成的评估
"""

import argparse
import subprocess
import json
import time
from pathlib import Path

# ===== 评估配置 =====
NUM_EPISODES = 100
NUM_AGENTS = 15
NUM_CASUALTIES = 50
MAX_STEPS = 1200
EVAL_SEED = 1000
EPS_GREEDY = 0.05

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PYTHON = r"D:\Program Files\Python\Python313\python.exe"
EVAL_SCRIPT = str(Path(__file__).resolve().parent / "evaluate.py")


def build_eval_list():
    """构建评估任务列表: [(model_dir, functional_mask, label), ...]"""
    tasks = []
    seeds = [42, 43, 44]

    # E1: α 扫描 (30 模型, 全部 FDM on)
    alpha_values = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    for alpha in alpha_values:
        for seed in seeds:
            d = PROJECT_ROOT / f"train_v2_e1_a{alpha}_s{seed}"
            tasks.append((d, True, f"E1 α={alpha} s={seed}"))

    # E2: FDM ablation (18 模型)
    fdm_states = [("fdmon", True), ("fdmoff", False)]
    egt_modes = ["dynamic", "fixed", "off"]
    for fdm_label, fdm_on in fdm_states:
        for egt in egt_modes:
            for seed in seeds:
                d = PROJECT_ROOT / f"train_v2_e2_{fdm_label}_{egt}_s{seed}"
                tasks.append((d, fdm_on, f"E2 FDM={fdm_label} egt={egt} s={seed}"))

    return tasks


def run_single_eval(model_dir, functional_mask, label, skip_existing=False):
    """评估单个模型 (greedy + ε-greedy)，返回 (greedy_ok, eps_ok)。"""
    ckpt = model_dir / "best.pt"
    if not ckpt.exists():
        print(f"  SKIP: {ckpt} not found", flush=True)
        return False, False

    results = {}
    for mode_name, extra_args in [
        ("greedy", []),                                    # greedy: 默认 greedy=True, eps=0
        ("eps_greedy", ["--no_greedy", "--eps", str(EPS_GREEDY)]),  # ε-greedy
    ]:
        out_file = model_dir / f"eval_{mode_name}.json"
        if skip_existing and out_file.exists():
            print(f"  [{label}] {mode_name}: already exists, skip", flush=True)
            results[mode_name] = True
            continue

        cmd = [
            PYTHON, EVAL_SCRIPT,
            "--checkpoint", str(ckpt),
            "--num_episodes", str(NUM_EPISODES),
            "--num_agents", str(NUM_AGENTS),
            "--num_casualties", str(NUM_CASUALTIES),
            "--max_steps", str(MAX_STEPS),
            "--seed", str(EVAL_SEED),
        ]
        cmd.extend(extra_args)  # 添加 greedy/ε-greedy 特有参数
        if functional_mask:
            cmd.append("--functional_mask")

        t0 = time.time()
        print(f"  [{label}] {mode_name}: running...", flush=True)
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT),
                                capture_output=True, text=True)
        elapsed = time.time() - t0

        ok = result.returncode == 0
        if ok:
            print(f"  [{label}] {mode_name}: done in {elapsed:.0f}s", flush=True)
        else:
            print(f"  [{label}] {mode_name}: FAILED (rc={result.returncode}) in {elapsed:.0f}s", flush=True)
            # 打印最后几行 stderr
            if result.stderr:
                lines = result.stderr.strip().split("\n")
                for line in lines[-5:]:
                    print(f"    {line}", flush=True)
        results[mode_name] = ok

    return results.get("greedy", False), results.get("eps_greedy", False)


def main():
    p = argparse.ArgumentParser(description="批量评估 E1+E2 模型")
    p.add_argument("--start", type=int, default=0, help="起始模型索引")
    p.add_argument("--end", type=int, default=None, help="结束模型索引")
    p.add_argument("--dry_run", action="store_true", help="只打印计划不执行")
    p.add_argument("--skip_existing", action="store_true", help="跳过已完成的评估")
    p.add_argument("--greedy_only", action="store_true", help="只评估 greedy（跳过 ε-greedy）")
    args = p.parse_args()

    tasks = build_eval_list()
    total = len(tasks)
    end = args.end if args.end is not None else total
    tasks_slice = tasks[args.start:end]

    print(f"批量评估 E1+E2")
    print(f"  total models: {total}, evaluating: {len(tasks_slice)} (index {args.start}:{end})")
    print(f"  each model: greedy + ε-greedy(eps={EPS_GREEDY})")
    print(f"  episodes: {NUM_EPISODES}, agents: {NUM_AGENTS}, casualties: {NUM_CASUALTIES}")
    print()

    if args.dry_run:
        for i, (d, fdm, label) in enumerate(tasks_slice):
            ckpt = d / "best.pt"
            exists = "✓" if ckpt.exists() else "✗"
            print(f"  [{args.start+i}] {exists} {label}  dir={d.name}  FDM={fdm}")
        return

    failures = []
    t_start = time.time()
    for i, (model_dir, fdm, label) in enumerate(tasks_slice):
        idx = args.start + i
        elapsed_total = time.time() - t_start
        print(f"\n>>> [{idx}/{end}] {label} (elapsed: {elapsed_total/3600:.1f}h, failures: {len(failures)})", flush=True)

        g_ok, e_ok = run_single_eval(model_dir, fdm, label, skip_existing=args.skip_existing)
        if not g_ok or not e_ok:
            failures.append((label, g_ok, e_ok))

    print(f"\n{'='*70}")
    print(f"批量评估完成: {len(tasks_slice)-len(failures)}/{len(tasks_slice)} models fully succeeded")
    if failures:
        print(f"Failures:")
        for label, g, e in failures:
            print(f"  {label}: greedy={'ok' if g else 'FAIL'}, eps={'ok' if e else 'FAIL'}")
    print(f"总耗时: {(time.time()-t_start)/3600:.1f}h")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
