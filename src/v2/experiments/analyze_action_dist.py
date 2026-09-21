"""
analyze_action_dist.py —— 统计模型在不同 episode 下的动作分布。

用途：
    论文实验 P1-1.14：对比 v22（无功能分化掩码）和 v36（有功能分化掩码）
    在 20 ep 评估中的 task_id 分布，验证功能分化是否生效。

输出：
    1. JSON：每个 task 的占比（按 agent_type 分组）
    2. CSV：每个 episode 的 task 分布
    3. PNG：柱状图对比

用法：
    python -m experiments.analyze_action_dist \\
        --checkpoint ..\\train_v2_v36_s42\\best.pt \\
        --tag v36_s42 --num_episodes 20 --functional_mask \\
        --num_agents 15 --num_casualties 50
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.utils.env_spec import (
    ACTION_DIM, DEFAULT_OBS_SPEC, TASK_NAMES, NUM_TASKS,
    AGENT_TYPES, CAN_TREAT,
)

STATE_DIM = 12

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("action_dist")


def load_model(checkpoint_path: Path, num_agents: int, functional_mask: bool):
    """加载 checkpoint 并构建 MARLLayer。"""
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    marl_state = blob["marl_state"]
    cfg_dict = marl_state.get("config", {})
    marl_cfg = MARLConfig(
        hidden_dim=cfg_dict.get("hidden_dim", 64),
        learning_rate=cfg_dict.get("learning_rate", 1e-3),
        gamma=cfg_dict.get("gamma", 0.99),
        eps_start=0.0,
        eps_end=0.0,
        noisy_std_init=cfg_dict.get("noisy_std_init", 0.5),
        role_bias_scale=cfg_dict.get("role_bias_scale", 1.0),
        fixed_role_assignment=cfg_dict.get("fixed_role_assignment", True),
        use_action_mask=False if False else cfg_dict.get("use_action_mask", True),
        noisy_std_decay=cfg_dict.get("noisy_std_decay", 0.9995),
        noisy_std_min=cfg_dict.get("noisy_std_min", 0.1),
        use_dynamic_mask=cfg_dict.get("use_dynamic_mask", True),
        dynamic_refill_threshold=cfg_dict.get("dynamic_refill_threshold", 0.2),
        use_functional_mask=functional_mask or cfg_dict.get("use_functional_mask", False),
        use_role_heads=cfg_dict.get("use_role_heads", False),
        num_roles=cfg_dict.get("num_roles", 3),
    )
    marl = MARLLayer(
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        num_agents=num_agents,
        config=marl_cfg,
        state_dim=STATE_DIM,
    )
    marl.load_state_dict(marl_state)
    return marl


def get_agent_types_from_env(env) -> List[str]:
    """从 DisasterSim 实例直接读取真实 agent 类型（顺序与 agent id 一致）。"""
    return [env.agents[aid].agent_type for aid in range(len(env.agents))]


def analyze(
    checkpoint_path: Path,
    tag: str,
    num_episodes: int = 20,
    num_agents: int = 15,
    num_casualties: int = 50,
    max_steps: int = 1200,
    seed: int = 1000,
    functional_mask: bool = False,
    no_noise: bool = True,
    out_dir: Path = Path("..") / "analysis_action_dist",
):
    """跑 num_episodes 集评估，统计 task_id 分布。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    marl = load_model(checkpoint_path, num_agents, functional_mask)
    logger.info(f"agent_types will be read per-episode from env (shuffled each reset)")

    # 全局 task 计数
    global_task_counts = np.zeros(NUM_TASKS, dtype=np.int64)
    # 按 agent_type 分组
    type_task_counts: Dict[str, np.ndarray] = {
        t: np.zeros(NUM_TASKS, dtype=np.int64) for t in AGENT_TYPES
    }
    # 每 episode 记录
    per_episode_records = []

    for ep in range(num_episodes):
        env = DisasterSim(
            seed=seed + ep,
            num_agents=num_agents,
            num_casualties=num_casualties,
            max_steps=max_steps,
        )
        obs_dict, _ = env.reset()
        agent_types = get_agent_types_from_env(env)
        ep_task_counts = np.zeros(NUM_TASKS, dtype=np.int64)
        ep_type_counts = {t: np.zeros(NUM_TASKS, dtype=np.int64) for t in AGENT_TYPES}
        ep_steps = 0

        for step in range(max_steps):
            actions = marl.select_actions(obs_dict, greedy=True, use_noise=not no_noise)
            next_obs_dict, _, terminated, truncated, _ = env.step(actions)
            ep_steps += 1

            # 统计每个 agent 的 task_id
            for aid, action_idx in actions.items():
                task_id = int(action_idx) % NUM_TASKS
                ep_task_counts[task_id] += 1
                global_task_counts[task_id] += 1
                atype = agent_types[aid] if aid < len(agent_types) else "PERSONNEL"
                ep_type_counts[atype][task_id] += 1
                type_task_counts[atype][task_id] += 1

            obs_dict = next_obs_dict
            if terminated or truncated:
                break

        total_actions = int(ep_task_counts.sum())
        ep_dist = {
            "episode": ep,
            "steps": ep_steps,
            "total_actions": total_actions,
        }
        for tid, tname in enumerate(TASK_NAMES):
            ep_dist[f"{tname}_count"] = int(ep_task_counts[tid])
            ep_dist[f"{tname}_pct"] = round(
                ep_task_counts[tid] / max(1, total_actions), 4
            )
        for atype in AGENT_TYPES:
            sub_total = int(ep_type_counts[atype].sum())
            for tid, tname in enumerate(TASK_NAMES):
                ep_dist[f"{atype}_{tname}_pct"] = round(
                    ep_type_counts[atype][tid] / max(1, sub_total), 4
                )
        per_episode_records.append(ep_dist)

        if (ep + 1) % 5 == 0 or ep == num_episodes - 1:
            logger.info(
                f"[{ep+1}/{num_episodes}] steps={ep_steps} dist="
                + ", ".join(
                    f"{TASK_NAMES[tid]}={ep_task_counts[tid]/max(1,total_actions):.2%}"
                    for tid in range(NUM_TASKS)
                )
            )

    # 全局汇总
    total = int(global_task_counts.sum())
    summary = {
        "tag": tag,
        "checkpoint": str(checkpoint_path),
        "num_episodes": num_episodes,
        "num_agents": num_agents,
        "functional_mask": functional_mask,
        "total_actions": total,
        "global_dist": {
            TASK_NAMES[tid]: {
                "count": int(global_task_counts[tid]),
                "pct": round(global_task_counts[tid] / max(1, total), 4),
            }
            for tid in range(NUM_TASKS)
        },
        "by_agent_type": {
            atype: {
                TASK_NAMES[tid]: {
                    "count": int(type_task_counts[atype][tid]),
                    "pct": round(
                        type_task_counts[atype][tid]
                        / max(1, int(type_task_counts[atype].sum())),
                        4,
                    ),
                }
                for tid in range(NUM_TASKS)
            }
            for atype in AGENT_TYPES
            if int(type_task_counts[atype].sum()) > 0
        },
    }

    # 输出 JSON
    json_path = out_dir / f"{tag}_action_dist.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"summary saved -> {json_path}")

    # 输出 CSV（每 episode 一行）
    csv_path = out_dir / f"{tag}_action_dist.csv"
    if per_episode_records:
        fieldnames = list(per_episode_records[0].keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_episode_records)
        logger.info(f"csv saved -> {csv_path}")

    # 控制台打印
    logger.info("=" * 60)
    logger.info(f"Action Distribution Summary (tag={tag}, n={num_episodes})")
    logger.info(f"Total actions: {total}")
    for tid, tname in enumerate(TASK_NAMES):
        c = int(global_task_counts[tid])
        p = c / max(1, total)
        logger.info(f"  {tname:20s}: {c:6d} ({p:.2%})")
    logger.info("-" * 60)
    for atype in AGENT_TYPES:
        sub_total = int(type_task_counts[atype].sum())
        if sub_total == 0:
            continue
        logger.info(f"  [{atype}] (total={sub_total})")
        for tid, tname in enumerate(TASK_NAMES):
            c = int(type_task_counts[atype][tid])
            p = c / max(1, sub_total)
            logger.info(f"    {tname:20s}: {c:6d} ({p:.2%})")
    logger.info("=" * 60)

    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--tag", type=str, required=True, help="实验标签，如 v36_s42")
    p.add_argument("--num_episodes", type=int, default=20)
    p.add_argument("--num_agents", type=int, default=15)
    p.add_argument("--num_casualties", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--functional_mask", action="store_true")
    p.add_argument("--no_noise", action="store_true", default=True)
    p.add_argument("--out_dir", type=str, default="../analysis_action_dist")
    args = p.parse_args()

    analyze(
        checkpoint_path=Path(args.checkpoint),
        tag=args.tag,
        num_episodes=args.num_episodes,
        num_agents=args.num_agents,
        num_casualties=args.num_casualties,
        max_steps=args.max_steps,
        seed=args.seed,
        functional_mask=args.functional_mask,
        no_noise=args.no_noise,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
