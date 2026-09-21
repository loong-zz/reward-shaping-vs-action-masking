"""
diagnose.py —— 诊断 RR 低的原因：找不到伤员 / 来不及救治 / 资源不够

用法：
    python -m experiments.diagnose_v2 --checkpoint ../train_v2_p1_per/best.pt --num_episodes 5
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC, NUM_TASKS

STATE_DIM = 12
TASK_NAMES = ["FIND", "TREAT", "SHARE", "REFILL"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("diagnose_v2")


def diagnose(checkpoint_path: Path, num_episodes: int = 5, seed: int = 1000,
             num_agents: int = 10, num_casualties: int = 50,
             max_steps: int = 1200, greedy: bool = True):
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    marl_state = blob["marl_state"]
    ep_saved = blob.get("episode", "?")
    rr_saved = blob.get("rescue_rate", "?")
    logger.info(f"loaded checkpoint @ ep={ep_saved}, saved RR={rr_saved}")

    cfg_dict = marl_state.get("config", {})
    marl_cfg = MARLConfig(
        hidden_dim=cfg_dict.get("hidden_dim", 64),
        learning_rate=cfg_dict.get("learning_rate", 1e-3),
        gamma=cfg_dict.get("gamma", 0.99),
        eps_start=0.0, eps_end=0.0,
        noisy_std_init=cfg_dict.get("noisy_std_init", 0.5),
        role_bias_scale=cfg_dict.get("role_bias_scale", 1.0),
        fixed_role_assignment=cfg_dict.get("fixed_role_assignment", True),
        use_action_mask=cfg_dict.get("use_action_mask", True),
        # P2: 噪声衰减参数（诊断时保持一致）
        noisy_std_decay=cfg_dict.get("noisy_std_decay", 0.9995),
        noisy_std_min=cfg_dict.get("noisy_std_min", 0.1),
        # P3: 动态掩码
        use_dynamic_mask=cfg_dict.get("use_dynamic_mask", True),
        dynamic_refill_threshold=cfg_dict.get("dynamic_refill_threshold", 0.2),
    )
    marl = MARLLayer(
        obs_dim=DEFAULT_OBS_SPEC.dim, action_dim=ACTION_DIM,
        num_agents=num_agents, config=marl_cfg, state_dim=STATE_DIM,
    )
    marl.load_state_dict(marl_state)

    egt_state = blob.get("egt_state", {})
    egt = EGTLayer(EGTConfig())
    if egt_state:
        egt.p = np.array(egt_state.get("p", [1/3, 1/3, 1/3]), dtype=np.float32)

    # 累计统计
    all_rescued = []
    all_dead = []
    all_undiscovered = []        # 未发现且未死
    all_found_not_treated = []   # 已发现但未救治且未死（= 来不及/没资源）
    all_action_counts = Counter()
    all_agent_resources = []

    for i in range(num_episodes):
        env = DisasterSim(
            seed=seed + i, num_agents=num_agents,
            num_casualties=num_casualties, max_steps=max_steps,
        )
        env.egt_signal_fn = egt.get_signal
        env.egt_lambda_fn = egt.get_lambda

        obs_dict, info = env.reset()
        egt.reset()
        ep_action_counts = Counter()

        for step in range(max_steps):
            actions = marl.select_actions(obs_dict, greedy=greedy)
            # 统计动作
            for aid, act in actions.items():
                task_id = act % NUM_TASKS
                ep_action_counts[TASK_NAMES[task_id]] += 1
            next_obs_dict, reward_dict, terminated, truncated, info = env.step(actions)
            egt.update(agent_rewards=reward_dict)
            obs_dict = next_obs_dict
            if terminated or truncated:
                break

        # 统计伤员状态
        rescued = 0
        dead = 0
        undiscovered = 0       # 未发现且未死
        found_not_treated = 0  # 已发现但未救治且未死
        for c in env.casualties.values():
            if c.treated:
                rescued += 1
            elif c.dead:
                dead += 1
            elif c.discovered:
                found_not_treated += 1
            else:
                undiscovered += 1

        # 统计 agent 资源
        agent_res = {}
        for aid, agent in env.agents.items():
            agent_res[aid] = agent.resources_total()

        all_rescued.append(rescued)
        all_dead.append(dead)
        all_undiscovered.append(undiscovered)
        all_found_not_treated.append(found_not_treated)
        all_action_counts += ep_action_counts
        all_agent_resources.append(np.mean(list(agent_res.values())))

        logger.info(
            f"[{i+1}/{num_episodes}] "
            f"rescued={rescued} dead={dead} "
            f"undiscovered={undiscovered} found_not_treated={found_not_treated} "
            f"steps={env.step_count} "
            f"avg_agent_res={np.mean(list(agent_res.values())):.1f}"
        )
        logger.info(f"  action_dist: {dict(ep_action_counts)}")

    # 汇总
    n = num_casualties
    logger.info("=" * 70)
    logger.info(f"Diagnosis Summary (n={num_episodes}, greedy={greedy})")
    logger.info(f"  Avg Rescued:          {np.mean(all_rescued):.1f} / {n}  ({np.mean(all_rescued)/n:.1%})")
    logger.info(f"  Avg Dead:             {np.mean(all_dead):.1f} / {n}  ({np.mean(all_dead)/n:.1%})")
    logger.info(f"  Avg Undiscovered:     {np.mean(all_undiscovered):.1f} / {n}  ({np.mean(all_undiscovered)/n:.1%})  <- FIND 不够")
    logger.info(f"  Avg FoundNotTreated:  {np.mean(all_found_not_treated):.1f} / {n}  ({np.mean(all_found_not_treated)/n:.1%})  <- 来不及/没资源")
    logger.info(f"  Avg Agent Resources:  {np.mean(all_agent_resources):.1f}")
    total_actions = sum(all_action_counts.values())
    logger.info(f"  Action Distribution ({total_actions} total):")
    for task in TASK_NAMES:
        cnt = all_action_counts.get(task, 0)
        logger.info(f"    {task:8s}: {cnt:6d} ({cnt/max(1,total_actions):.1%})")
    logger.info("=" * 70)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num_episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--num_agents", type=int, default=10)
    p.add_argument("--num_casualties", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=1200)
    p.add_argument("--no_greedy", action="store_true")
    args = p.parse_args()

    diagnose(
        checkpoint_path=Path(args.checkpoint),
        num_episodes=args.num_episodes,
        seed=args.seed,
        num_agents=args.num_agents,
        num_casualties=args.num_casualties,
        max_steps=args.max_steps,
        greedy=not args.no_greedy,
    )


if __name__ == "__main__":
    main()
