"""
batch_eval_v36.py —— 批量评估 v36 所有实验组（greedy + ε-greedy）。

用途：
    阶段一任务 1.1-1.5, 1.10-1.13 的合并执行。
    对所有 v36 实验组（dynamic/fixed/off × s42/s43/s44）跑 greedy + ε-greedy 评估，
    结果保存到对应目录的 eval_greedy.json 和 eval_eps_greedy.json。

用法：
    python -m experiments.batch_eval_v36
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.experiments.evaluate import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("batch_eval")

# 实验组配置：(目录名, greedy?, eps_greedy?)
# greedy=True 表示需要跑 greedy 评估
# eps_greedy=True 表示需要跑 ε-greedy 评估
EXPERIMENTS = [
    # v36 dynamic EGT
    ("train_v2_v36_s42",       True,  True),   # greedy 已有但重跑确认, eps 缺
    ("train_v2_v36_s43",       True,  True),   # greedy 已有但重跑确认, eps 缺
    ("train_v2_v36_s44",       False, False),  # 都已有，跳过
    # v36 fixed EGT
    ("train_v2_v36_fixed_s42", False, True),   # greedy 已有, eps 缺
    ("train_v2_v36_fixed_s43", True,  True),   # 都缺
    ("train_v2_v36_fixed_s44", True,  True),   # 都缺
    # v36 off EGT
    ("train_v2_v36_off_s42",   False, False),  # 都已有，跳过
    ("train_v2_v36_off_s43",   True,  True),   # 都缺
    ("train_v2_v36_off_s44",   True,  True),   # 都缺
]

EVAL_CONFIG = {
    "num_episodes": 100,
    "num_agents": 15,
    "num_casualties": 50,
    "max_steps": 1200,
    "seed": 1000,
    "functional_mask": True,
}


def run_one(ckpt_dir: Path, greedy: bool) -> dict:
    """跑一次评估，返回结果 dict。"""
    ckpt = ckpt_dir / "best.pt"
    if not ckpt.exists():
        logger.error(f"checkpoint not found: {ckpt}")
        return {"error": "checkpoint not found", "path": str(ckpt)}

    t0 = time.time()
    if greedy:
        result = evaluate(
            checkpoint_path=ckpt,
            greedy=True,
            eval_eps=0.0,
            no_noise=True,
            **EVAL_CONFIG,
        )
        out_name = "eval_greedy.json"
    else:
        result = evaluate(
            checkpoint_path=ckpt,
            greedy=False,
            eval_eps=0.05,
            no_noise=True,
            **EVAL_CONFIG,
        )
        out_name = "eval_eps_greedy.json"

    out_path = ckpt_dir / out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    rr = result.get("rr_mean", "?")
    logger.info(f"  [{out_name}] RR={rr} elapsed={elapsed:.0f}s -> {out_path}")
    return result


def main():
    base = Path("..")
    total = 0
    done = 0
    summary = []

    # 统计待跑数量
    for dirname, need_greedy, need_eps in EXPERIMENTS:
        if need_greedy:
            total += 1
        if need_eps:
            total += 1

    logger.info(f"Batch eval started. Total {total} evaluations to run.")

    for dirname, need_greedy, need_eps in EXPERIMENTS:
        ckpt_dir = base / dirname
        if not ckpt_dir.exists():
            logger.error(f"directory not found: {ckpt_dir}, skip")
            continue

        logger.info(f"=== {dirname} ===")

        if need_greedy:
            done += 1
            logger.info(f"[{done}/{total}] {dirname} greedy eval...")
            res = run_one(ckpt_dir, greedy=True)
            if "error" not in res:
                summary.append({
                    "exp": dirname,
                    "mode": "greedy",
                    "rr_mean": res["rr_mean"],
                    "rr_std": res["rr_std"],
                    "dr_mean": res["dr_mean"],
                })

        if need_eps:
            done += 1
            logger.info(f"[{done}/{total}] {dirname} eps-greedy eval...")
            res = run_one(ckpt_dir, greedy=False)
            if "error" not in res:
                summary.append({
                    "exp": dirname,
                    "mode": "eps_greedy",
                    "rr_mean": res["rr_mean"],
                    "rr_std": res["rr_std"],
                    "dr_mean": res["dr_mean"],
                })

    # 输出汇总
    summary_path = base / "analysis_action_dist" / "batch_eval_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"summary saved -> {summary_path}")

    # 打印汇总表
    logger.info("=" * 70)
    logger.info(f"{'Experiment':<30} {'Mode':<12} {'RR_mean':<10} {'RR_std':<10} {'DR':<10}")
    logger.info("-" * 70)
    for s in summary:
        logger.info(
            f"{s['exp']:<30} {s['mode']:<12} "
            f"{s['rr_mean']:<10.4f} {s['rr_std']:<10.4f} {s['dr_mean']:<10.4f}"
        )
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
