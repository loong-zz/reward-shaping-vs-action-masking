"""
batch_eval_sota.py —— 批量评估 SOTA MARL 基线（WQMIX/QPLEX）三种子。

用法：
    python -m experiments.batch_eval_sota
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
logger = logging.getLogger("batch_sota")

# SOTA 基线实验组
EXPERIMENTS = [
    # WQMIX 三种子
    ("train_v2_wqmix_s42", "WQMIX"),
    ("train_v2_wqmix_s43", "WQMIX"),
    ("train_v2_wqmix_s44", "WQMIX"),
    # QPLEX 三种子
    ("train_v2_qplex_s42", "QPLEX"),
    ("train_v2_qplex_s43", "QPLEX"),
    ("train_v2_qplex_s44", "QPLEX"),
]

EVAL_CONFIG = {
    "num_episodes": 100,
    "num_agents": 15,
    "num_casualties": 50,
    "max_steps": 1200,
    "seed": 1000,
    "functional_mask": True,
}


def run_one(ckpt_dir: Path, algo: str, greedy: bool) -> dict:
    ckpt = ckpt_dir / "best.pt"
    if not ckpt.exists():
        return {"error": "no checkpoint", "path": str(ckpt)}

    t0 = time.time()
    if greedy:
        result = evaluate(checkpoint_path=ckpt, greedy=True, eval_eps=0.0, no_noise=True, **EVAL_CONFIG)
        out_name = "eval_greedy.json"
    else:
        result = evaluate(checkpoint_path=ckpt, greedy=False, eval_eps=0.05, no_noise=True, **EVAL_CONFIG)
        out_name = "eval_eps_greedy.json"

    out_path = ckpt_dir / out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    logger.info(f"  [{algo}] [{out_name}] RR={result.get('rr_mean','?')} elapsed={elapsed:.0f}s")
    return result


def main():
    base = Path("..")
    summary = []
    total = len(EXPERIMENTS) * 2
    done = 0
    logger.info(f"Batch SOTA eval started. Total {total} evaluations.")

    for dirname, algo in EXPERIMENTS:
        ckpt_dir = base / dirname
        if not ckpt_dir.exists():
            logger.error(f"{dirname}: directory not found, skip")
            continue

        logger.info(f"=== {dirname} ({algo}) ===")
        done += 1
        logger.info(f"[{done}/{total}] {dirname} greedy...")
        res = run_one(ckpt_dir, algo, greedy=True)
        if "error" not in res:
            summary.append({"exp": dirname, "algo": algo, "mode": "greedy",
                            "rr_mean": res["rr_mean"], "rr_std": res["rr_std"], "dr_mean": res["dr_mean"]})

        done += 1
        logger.info(f"[{done}/{total}] {dirname} eps-greedy...")
        res = run_one(ckpt_dir, algo, greedy=False)
        if "error" not in res:
            summary.append({"exp": dirname, "algo": algo, "mode": "eps_greedy",
                            "rr_mean": res["rr_mean"], "rr_std": res["rr_std"], "dr_mean": res["dr_mean"]})

    summary_path = base / "analysis_action_dist" / "batch_sota_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"summary saved -> {summary_path}")

    logger.info("=" * 70)
    logger.info(f"{'Experiment':<28} {'Algo':<8} {'Mode':<12} {'RR':<8} {'std':<8} {'DR':<8}")
    logger.info("-" * 70)
    for s in summary:
        logger.info(f"{s['exp']:<28} {s['algo']:<8} {s['mode']:<12} "
                    f"{s['rr_mean']:<8.4f} {s['rr_std']:<8.4f} {s['dr_mean']:<8.4f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
