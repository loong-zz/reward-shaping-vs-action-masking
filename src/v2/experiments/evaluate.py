"""
evaluate.py —— 评估 v2 模型的独立评估脚本。

用法：
    python -m experiments.evaluate_v2 --checkpoint train_v2_qmix_fix1/best.pt --num_episodes 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.algorithms.wqmix_layer import WQMIXLayer, WQMIXConfig
from v2.algorithms.qplex_layer import QPLEXLayer, QPLEXConfig
from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC
from v2.utils.config import TrainingConfig
from v2.utils.episode_utils import reset_episode

STATE_DIM = 12

#: 算法注册表（与 sota_train.py 一致）
ALGO_REGISTRY = {
    "qmix": (MARLLayer, MARLConfig),
    "wqmix": (WQMIXLayer, WQMIXConfig),
    "qplex": (QPLEXLayer, QPLEXConfig),
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate_v2")


def evaluate(checkpoint_path: Path, num_episodes: int = 20, seed: int = 1000,
         eval_rng_seed: int = 42,
         num_agents: int = 15, num_casualties: int = 50,
         max_steps: int = 1200, greedy: bool = True, no_mask: bool = False,
         eval_eps: float = 0.0, functional_mask: bool = False, no_noise: bool = False,
         map_size: tuple = (30, 30), disaster_severity: str = "medium",
         num_depots: int = 3, lambda_anchor: float = 0.75,
         fix_share_reward: bool = False):
    """加载 checkpoint 并运行 num_episodes 集评估。

    默认环境参数与训练阶段 3（主训练阶段）一致：
    map_size=(30,30), 15 agents, 50 casualties, 1200 steps, severity=medium,
    num_depots=3, EGT λ_anchor=0.75（每集 reset 后 p 均匀、λ=anchor）。
    """
    # 1. 加载 checkpoint
    blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    marl_state = blob["marl_state"]
    ep_saved = blob.get("episode", "?")
    rr_saved = blob.get("rescue_rate", "?")
    run_seed = (blob.get("run_meta") or {}).get("seed")
    logger.info(f"loaded checkpoint @ ep={ep_saved}, saved RR={rr_saved}")

    # 2. 创建 MARL 层（完整加载 config，包括 Noisy DQN / 角色分配 / P2 P3 参数）
    # 根据 checkpoint 的 algo 字段选择对应的 Layer/Config（修复 QPLEX 加载失败）
    algo = blob.get("algo", "qmix")
    if algo not in ALGO_REGISTRY:
        logger.warning(f"unknown algo='{algo}', fallback to 'qmix'")
        algo = "qmix"
    LayerCls, ConfigCls = ALGO_REGISTRY[algo]

    cfg_dict = marl_state.get("config", {})
    marl_cfg = ConfigCls(
        hidden_dim=cfg_dict.get("hidden_dim", 64),
        learning_rate=cfg_dict.get("learning_rate", 1e-3),
        gamma=cfg_dict.get("gamma", 0.99),
        eps_start=0.0,
        eps_end=0.0,
        noisy_std_init=cfg_dict.get("noisy_std_init", 0.5),
        role_bias_scale=cfg_dict.get("role_bias_scale", 1.0),
        fixed_role_assignment=cfg_dict.get("fixed_role_assignment", True),
        use_action_mask=False if no_mask else cfg_dict.get("use_action_mask", True),
        # P2: 噪声衰减（评估时不再衰减，但保留参数以保持 config 一致性）
        noisy_std_decay=cfg_dict.get("noisy_std_decay", 0.9995),
        noisy_std_min=cfg_dict.get("noisy_std_min", 0.1),
        # P3: 动态掩码（评估时也启用，保持训练-评估一致）
        use_dynamic_mask=cfg_dict.get("use_dynamic_mask", True),
        dynamic_refill_threshold=cfg_dict.get("dynamic_refill_threshold", 0.2),
        # 方向 C: 功能分化掩码（评估时与训练保持一致，命令行参数可覆盖）
        use_functional_mask=functional_mask or cfg_dict.get("use_functional_mask", False),
        mask_mode="fdm" if functional_mask else cfg_dict.get("mask_mode", ""),
        # G2: 角色独立 Q-head
        use_role_heads=cfg_dict.get("use_role_heads", False),
        num_roles=cfg_dict.get("num_roles", 3),
    )
    marl = LayerCls(
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        num_agents=num_agents,
        config=marl_cfg,
        state_dim=STATE_DIM,
        seed=eval_rng_seed,
    )
    marl.load_state_dict(marl_state)
    logger.info(f"model loaded (algo={algo}): obs_dim={DEFAULT_OBS_SPEC.dim}, action_dim={ACTION_DIM}, "
                f"num_agents={num_agents}, state_dim={STATE_DIM}")

    # 3. EGT 层：与训练一致，每集 reset → p=[1/3,1/3,1/3], λ=λ_anchor
    egt = EGTLayer(EGTConfig(lambda_anchor=lambda_anchor))

    # 4. 运行评估
    rr_list = []
    dr_list = []
    rew_list = []
    steps_list = []
    shares_list = []
    unnecessary_shares_list = []
    share_reward_list = []
    # 按 task_id 统计动作次数（动作布局 action_idx = comm * NUM_TASKS + task）
    task_counts = np.zeros(4, dtype=np.int64)
    total_action_count = 0

    for i in range(num_episodes):
        env = DisasterSim(
            seed=seed + i,
            map_size=map_size,
            num_agents=num_agents,
            num_casualties=num_casualties,
            num_depots=num_depots,
            max_steps=max_steps,
            disaster_severity=disaster_severity,
            fix_share_reward=fix_share_reward,
        )
        env.egt_signal_fn = egt.get_signal
        env.egt_lambda_fn = egt.get_lambda

        # 修复：先 reset EGT，再 reset 环境，保证 episode 的首个观测也使用
        # uniform p 与 lambda_anchor，而不是上一集演化后的 p/λ。
        obs_dict, info = reset_episode(env, egt)
        ep_rew = 0.0
        ep_steps = 0

        for step in range(max_steps):
            # eval_eps > 0 时用 ε-greedy（greedy=False, eps=eval_eps）
            # eval_eps = 0 时用纯 greedy
            # 方向 C2: no_noise=True 时关闭 Noisy DQN 噪声重采样
            if eval_eps > 0:
                actions = marl.select_actions(obs_dict, greedy=False, eps=eval_eps, use_noise=not no_noise)
            else:
                actions = marl.select_actions(obs_dict, greedy=greedy, use_noise=not no_noise)
            for a in actions.values():
                task_counts[int(a) % 4] += 1
                total_action_count += 1
            next_obs_dict, reward_dict, terminated, truncated, info = env.step(actions)
            ep_steps += 1
            per_agent_rew = np.mean([reward_dict.get(a, 0.0) for a in range(num_agents)])
            ep_rew += per_agent_rew
            obs_dict = next_obs_dict
            if terminated or truncated:
                break

        rescued = env.statistics["total_rescued"]
        deaths = env.statistics["total_deaths"]
        rr = rescued / max(1, num_casualties)
        dr = deaths / max(1, num_casualties)

        # I4: EGT 每 episode 更新一次（与训练保持一致）
        ep_gini = env._compute_area_gini()
        egt.update_episode(rescue_rate=rr, gini=ep_gini)
        rr_list.append(rr)
        dr_list.append(dr)
        rew_list.append(ep_rew)
        steps_list.append(ep_steps)
        shares_list.append(int(env.statistics.get("total_shares", 0)))
        unnecessary_shares_list.append(int(env.statistics.get("total_unnecessary_shares", 0)))
        share_reward_list.append(float(env.statistics.get("total_share_reward", 0.0)))

        if (i + 1) % 5 == 0 or i == num_episodes - 1:
            logger.info(
                f"[{i+1}/{num_episodes}] RR={rr:.2%} DR={dr:.2%} "
                f"steps={ep_steps} rew={ep_rew:.1f}"
            )

    # 5. 汇总
    rr_mean = float(np.mean(rr_list))
    rr_std = float(np.std(rr_list))
    dr_mean = float(np.mean(dr_list))
    rew_mean = float(np.mean(rew_list))
    steps_mean = float(np.mean(steps_list))
    shares_mean = float(np.mean(shares_list))
    unnecessary_shares_mean = float(np.mean(unnecessary_shares_list))
    share_reward_mean = float(np.mean(share_reward_list))
    # 每步奖励定义为 平均 episode 累计奖励 / 平均 episode 步数（与表中
    # rew_mean、steps_mean 两列可直接相互核对），而不是逐集比值的平均。
    reward_per_step_mean = float(rew_mean / steps_mean) if steps_mean > 0 else 0.0
    action_fractions = {
        "find": float(task_counts[0] / max(1, total_action_count)),
        "treat": float(task_counts[1] / max(1, total_action_count)),
        "share": float(task_counts[2] / max(1, total_action_count)),
        "refill": float(task_counts[3] / max(1, total_action_count)),
    }

    logger.info("=" * 60)
    logger.info(f"Evaluation Summary (n={num_episodes})")
    logger.info(f"  Rescue Rate:  {rr_mean:.2%} ± {rr_std:.2%}")
    logger.info(f"  Death Rate:   {dr_mean:.2%}")
    logger.info(f"  Avg Reward:   {rew_mean:.1f}")
    logger.info(f"  Avg Steps:    {steps_mean:.0f}")
    logger.info(f"  Best RR:      {max(rr_list):.2%}")
    logger.info(f"  Worst RR:     {min(rr_list):.2%}")
    logger.info("=" * 60)

    result = {
        "checkpoint": str(checkpoint_path),
        "num_episodes": num_episodes,
        "seed": seed,
        "eval_rng_seed": eval_rng_seed,
        "run_seed": run_seed,
        "eval_episode_seeds": [seed, seed + num_episodes - 1],
        "num_agents": num_agents,
        "num_casualties": num_casualties,
        "max_steps": max_steps,
        "map_size": list(map_size),
        "disaster_severity": disaster_severity,
        "num_depots": num_depots,
        "lambda_anchor": lambda_anchor,
        "fix_share_reward": fix_share_reward,
        "use_action_mask": bool(marl_cfg.use_action_mask),
        "use_functional_mask": bool(marl_cfg.use_functional_mask),
        "mask_mode": getattr(marl_cfg, "mask_mode", None),
        "use_dynamic_mask": bool(marl_cfg.use_dynamic_mask),
        "algo": algo,
        "checkpoint_episode": ep_saved,
        "eval_eps": eval_eps,
        "greedy": greedy,
        "rr_mean": round(rr_mean, 4),
        "rr_std": round(rr_std, 4),
        "dr_mean": round(dr_mean, 4),
        "rew_mean": round(rew_mean, 2),
        "steps_mean": round(steps_mean, 1),
        "reward_per_step_mean": round(reward_per_step_mean, 4),
        "shares_mean": round(shares_mean, 2),
        "unnecessary_shares_mean": round(unnecessary_shares_mean, 2),
        "share_reward_mean": round(share_reward_mean, 2),
        "action_fractions": {k: round(v, 4) for k, v in action_fractions.items()},
        "best_rr": round(max(rr_list), 4),
        "worst_rr": round(min(rr_list), 4),
    }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True, help="checkpoint path")
    p.add_argument("--num_episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--eval_rng_seed", "--model_seed", dest="eval_rng_seed", type=int, default=42,
                   help="ε-greedy 评估动作采样 RNG 的种子（--model_seed 为兼容别名）")
    p.add_argument("--num_agents", type=int, default=15)
    p.add_argument("--num_casualties", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=1200)
    p.add_argument("--map_size", type=int, nargs=2, default=[30, 30])
    p.add_argument("--disaster_severity", type=str, default="medium")
    p.add_argument("--num_depots", type=int, default=3)
    p.add_argument("--lambda_anchor", type=float, default=0.75)
    p.add_argument("--fix_share_reward", action="store_true")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--no_greedy", action="store_true", help="使用 ε-greedy 而非 greedy")
    p.add_argument("--no_mask", action="store_true", help="关闭动作掩码评估")
    p.add_argument("--eps", type=float, default=0.0, help="评估时 ε-greedy 的 eps（0=纯 greedy）")
    p.add_argument("--functional_mask", action="store_true", help="方向 C: 启用功能分化掩码")
    p.add_argument("--no_noise", action="store_true", help="方向 C2: 关闭 Noisy DQN 噪声重采样")
    args = p.parse_args()

    result = evaluate(
        checkpoint_path=Path(args.checkpoint),
        num_episodes=args.num_episodes,
        seed=args.seed,
        eval_rng_seed=args.eval_rng_seed,
        num_agents=args.num_agents,
        num_casualties=args.num_casualties,
        max_steps=args.max_steps,
        greedy=not args.no_greedy,
        no_mask=args.no_mask,
        eval_eps=args.eps,
        functional_mask=args.functional_mask,
        no_noise=args.no_noise,
        map_size=tuple(args.map_size),
        disaster_severity=args.disaster_severity,
        num_depots=args.num_depots,
        lambda_anchor=args.lambda_anchor,
        fix_share_reward=args.fix_share_reward,
    )

    out_name = "eval_eps_greedy.json" if args.no_greedy else "eval_greedy.json"
    out_path = Path(args.out) if args.out else Path(args.checkpoint).parent / out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"result saved -> {out_path}")


if __name__ == "__main__":
    main()
