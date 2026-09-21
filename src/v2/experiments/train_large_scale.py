"""
train_large_scale.py —— 大规模场景训练（50 agents / 200 casualties）。

用途：
    阶段一任务 1.13：验证算法可扩展性。
    使用 fixed EGT 模式 + 功能分化掩码，三阶段课程（20→35→50 agents）。

用法：
    python -m experiments.train_large_scale
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.utils.config import TrainingConfig
from v2.experiments.train import train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("train_large")


def main():
    cfg = TrainingConfig(
        seed=42,
        num_episodes=700,
        max_steps_per_episode=1200,
        learning_rate=0.001,
        gamma=0.99,
        batch_size=32,
        buffer_size=50000,
        hidden_dim=64,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=10000,
        grad_clip=10.0,
        target_update_interval=100,
        ema_alpha=0.1,
        lambda_anchor=0.5,
        lambda_anchor_blend=0.0,
        num_agents=50,
        num_casualties=200,
        num_depots=6,
        map_size=(60, 60),
        disaster_severity="medium",
        malicious_ratio=0.0,
        save_dir="./train_v2_v36_fixed_large_s42",
        log_every=10,
        eval_every=100,
        curriculum=[
            {"end_episode": 200, "num_agents": 20, "num_casualties": 80,
             "lr_mult": 3.0, "eps_start": 0.9, "eps_end": 0.5, "lambda_anchor": 0.95},
            {"end_episode": 500, "num_agents": 35, "num_casualties": 140,
             "lr_mult": 1.5, "eps_start": 0.5, "eps_end": 0.2, "lambda_anchor": 0.85},
            {"end_episode": 700, "num_agents": 50, "num_casualties": 200,
             "lr_mult": 1.0, "eps_start": 0.2, "eps_end": 0.05, "lambda_anchor": 0.75},
        ],
    )

    save_dir = Path("..") / "train_v2_v36_fixed_large_s42"
    logger.info("=" * 60)
    logger.info("Large-scale training (50 agents / 200 casualties)")
    logger.info(f"  curriculum: 20→35→50 agents, 80→140→200 casualties")
    logger.info(f"  save_dir={save_dir}")
    logger.info("=" * 60)

    train(cfg, save_dir, egt_mode="fixed")


if __name__ == "__main__":
    main()
