"""
batch_action_dist.py —— 批量统计 v22 和 v36 各种子的动作分布。

用途：
    阶段一任务 1.9：对比 v22（无功能分化掩码）和 v36（有功能分化掩码）
    在 20 ep 评估中的 task_id 分布，验证功能分化是否生效。

用法：
    python -m experiments.batch_action_dist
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

from v2.experiments.analyze_action_dist import analyze

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("batch_action_dist")

# 实验组配置：(checkpoint 相对路径, tag, functional_mask)
# v22: 旧基线，无功能分化掩码（functional_mask=False）
# v36: 新算法，启用功能分化掩码（functional_mask=True）
EXPERIMENTS = [
    # v22 旧基线（单种子即可，无三种子训练）
    ("train_v2_v22/best.pt", "v22_s42", False),
    # v36 dynamic 三种子
    ("train_v2_v36_s42/best.pt", "v36_dyn_s42", True),
    ("train_v2_v36_s43/best.pt", "v36_dyn_s43", True),
    ("train_v2_v36_s44/best.pt", "v36_dyn_s44", True),
    # v36 fixed 三种子（最佳组）
    ("train_v2_v36_fixed_s42/best.pt", "v36_fix_s42", True),
    ("train_v2_v36_fixed_s43/best.pt", "v36_fix_s43", True),
    ("train_v2_v36_fixed_s44/best.pt", "v36_fix_s44", True),
]


def main():
    base = Path("..")
    out_dir = base / "analysis_action_dist"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    total = len(EXPERIMENTS)
    logger.info(f"Batch action dist started. Total {total} experiments.")

    for i, (ckpt_rel, tag, fmask) in enumerate(EXPERIMENTS, 1):
        ckpt = base / ckpt_rel
        if not ckpt.exists():
            logger.error(f"[{i}/{total}] {tag}: checkpoint not found {ckpt}, skip")
            continue

        logger.info(f"[{i}/{total}] {tag} (functional_mask={fmask}) analyzing...")
        t0 = time.time()
        try:
            res = analyze(
                checkpoint_path=ckpt,
                tag=tag,
                num_episodes=20,
                num_agents=15,
                num_casualties=50,
                max_steps=1200,
                seed=1000,
                functional_mask=fmask,
                no_noise=True,
                out_dir=out_dir,
            )
            elapsed = time.time() - t0
            # 提取全局分布
            global_dist = res.get("global_dist", {})
            dist_str = " ".join(
                f"{t}={global_dist.get(t, {}).get('pct', 0):.2%}"
                for t in ["TREAT", "FIND", "SHARE", "REFILL"]
            )
            logger.info(f"  {tag} done ({elapsed:.0f}s): {dist_str}")
            summary.append({
                "tag": tag,
                "functional_mask": fmask,
                "elapsed_sec": round(elapsed, 1),
                "global_dist": global_dist,
                "by_agent_type": res.get("by_agent_type", {}),
            })
        except Exception as e:
            logger.error(f"  {tag} FAILED: {e}", exc_info=True)
            summary.append({"tag": tag, "error": str(e)})

    # 输出汇总
    summary_path = out_dir / "batch_action_dist_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"summary saved -> {summary_path}")

    # 打印对比表
    logger.info("=" * 80)
    logger.info(f"{'Tag':<18} {'Mask':<6} {'TREAT':<10} {'FIND':<10} {'SHARE':<10} {'REFILL':<10}")
    logger.info("-" * 80)
    for s in summary:
        if "error" in s:
            logger.info(f"{s['tag']:<18} ERROR: {s['error']}")
            continue
        gd = s.get("global_dist", {})
        treat = gd.get("TREAT", {}).get("pct", 0)
        find = gd.get("FIND", {}).get("pct", 0)
        share = gd.get("SHARE", {}).get("pct", 0)
        refill = gd.get("REFILL", {}).get("pct", 0)
        mask = "Y" if s["functional_mask"] else "N"
        logger.info(
            f"{s['tag']:<18} {mask:<6} {treat:<10.2%} {find:<10.2%} {share:<10.2%} {refill:<10.2%}"
        )
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
