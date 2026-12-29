"""
evaluate_baselines.py —— 启发式基线评估（E1）。

设计文档 §6.4 定义的 5 个启发式基线（均不按 severity 排序，目标由环境选择）：
  - Random:     12 个动作上均匀随机，无 mask、无 EGT
  - StrictTreat: 有资源时 TREAT，否则 REFILL（无 SHARE）
  - FCFS:       有资源时 80% TREAT / 20% SHARE，否则 REFILL（阈值 0%）
  - Greedy:     同 FCFS，但 REFILL 阈值 50%
  - Priority:   有资源时始终 TREAT（不采样 SHARE），否则 REFILL（阈值 30%）

用法：
    python -m experiments.evaluate_baselines --num_episodes 100 --num_agents 15
    python -m experiments.evaluate_baselines --num_episodes 100 --num_agents 15 --baseline greedy
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.environments.disaster_sim import DisasterSim
from v2.utils.env_spec import (
    ACTION_DIM, NUM_TASKS, NUM_COMMS,
    AGENT_CAPACITY, CAN_TREAT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("evaluate_baselines")

# 任务 ID 常量
TASK_FIND = 0
TASK_TREAT = 1
TASK_SHARE = 2
TASK_REFILL = 3


class HeuristicPolicy:
    """启发式策略基类。"""

    def __init__(self, num_agents: int, seed: int = 42):
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)

    def _encode_action(self, task_id: int, comm_id: int = 2) -> int:
        """编码动作：task_id + comm_id * NUM_TASKS。"""
        return task_id + comm_id * NUM_TASKS

    def select_actions(self, env: DisasterSim) -> dict:
        """返回 {agent_id: action_idx}。"""
        raise NotImplementedError


class RandomPolicy(HeuristicPolicy):
    """Random: 每步随机选动作（均匀分布）。"""

    def select_actions(self, env: DisasterSim) -> dict:
        actions = {}
        for aid in range(self.num_agents):
            if aid in env.agents and env.agents[aid].alive:
                actions[aid] = int(self.rng.integers(0, ACTION_DIM))
        return actions


class StrictTreatPolicy(HeuristicPolicy):
    """F2: 强制 TREAT 优先。

    审计发现 v22 的 SHARE 占 57.6% 是性能瓶颈。
    本策略完全禁止 SHARE，强制功能分化：
    - CAN_TREAT 且有资源 → TREAT（找最近未处理伤员）
    - CAN_TREAT 且无资源 → REFILL（去最近仓库）
    - 无治疗能力（DRONE）→ FIND（探索）
    - 通信维度固定 SILENT（comm_id=2）

    与 Q 学习的本质差异：task_id 由规则硬编码，不经过 argmax(Q)。
    """

    def _has_resources(self, agent) -> bool:
        return sum(agent.inventory.values()) > 0

    def select_actions(self, env: DisasterSim) -> dict:
        actions = {}
        for aid in range(self.num_agents):
            if aid not in env.agents or not env.agents[aid].alive:
                continue
            agent = env.agents[aid]
            agent_type = agent.agent_type

            if CAN_TREAT.get(agent_type, False):
                if self._has_resources(agent):
                    actions[aid] = self._encode_action(TASK_TREAT)
                else:
                    actions[aid] = self._encode_action(TASK_REFILL)
            else:
                actions[aid] = self._encode_action(TASK_FIND)
        return actions


class FCFSPolicy(HeuristicPolicy):
    """FCFS: 有资源时 80% TREAT / 20% SHARE，无资源时 REFILL。

    说明：动作只编码 task 与 comm，具体目标（最近的未处理伤员/仓库）由
    DisasterSim.step 自动选择；本策略不实现额外的目标排序或 severity 排序。
    """

    def _has_resources(self, agent) -> bool:
        return sum(agent.inventory.values()) > 0

    def select_actions(self, env: DisasterSim) -> dict:
        actions = {}
        for aid in range(self.num_agents):
            if aid not in env.agents or not env.agents[aid].alive:
                continue
            agent = env.agents[aid]
            agent_type = agent.agent_type

            if CAN_TREAT.get(agent_type, False):
                if self._has_resources(agent):
                    # 资源充足：80% TREAT, 20% SHARE（模拟轻度协调）
                    if self.rng.random() < 0.8:
                        actions[aid] = self._encode_action(TASK_TREAT)
                    else:
                        actions[aid] = self._encode_action(TASK_SHARE)
                else:
                    actions[aid] = self._encode_action(TASK_REFILL)
            else:
                actions[aid] = self._encode_action(TASK_FIND)
        return actions


class GreedyPolicy(HeuristicPolicy):
    """Greedy: FCFS + 资源低于容量 50% 时提前 REFILL。

    与 FCFS 的差异：REFILL 阈值从 0% 提高到 50%；不按 severity 排序，
    也不改变 DisasterSim 的目标选择。名称 greedy 为历史标签。
    """

    def _has_resources(self, agent) -> bool:
        """资源低于容量 50% 时认为不足。"""
        capacity = AGENT_CAPACITY.get(agent.agent_type, 0)
        if capacity == 0:
            return False
        current = sum(agent.inventory.values())
        return current >= capacity * 0.5

    def select_actions(self, env: DisasterSim) -> dict:
        actions = {}
        for aid in range(self.num_agents):
            if aid not in env.agents or not env.agents[aid].alive:
                continue
            agent = env.agents[aid]
            agent_type = agent.agent_type

            if CAN_TREAT.get(agent_type, False):
                if self._has_resources(agent):
                    if self.rng.random() < 0.8:
                        actions[aid] = self._encode_action(TASK_TREAT)
                    else:
                        actions[aid] = self._encode_action(TASK_SHARE)
                else:
                    actions[aid] = self._encode_action(TASK_REFILL)
            else:
                actions[aid] = self._encode_action(TASK_FIND)
        return actions


class PriorityPolicy(HeuristicPolicy):
    """Priority: 有资源时 TREAT，资源低于容量 30% 时 REFILL。

    与 Greedy 的差异：REFILL 阈值从 50% 降到 30%；不按 severity 排序，
    也不改变 DisasterSim 的目标选择。名称 priority 为历史标签。
    """

    def _has_resources(self, agent) -> bool:
        """资源低于容量 30% 时认为不足。"""
        capacity = AGENT_CAPACITY.get(agent.agent_type, 0)
        if capacity == 0:
            return False
        current = sum(agent.inventory.values())
        return current >= capacity * 0.3

    def select_actions(self, env: DisasterSim) -> dict:
        actions = {}
        for aid in range(self.num_agents):
            if aid not in env.agents or not env.agents[aid].alive:
                continue
            agent = env.agents[aid]
            agent_type = agent.agent_type

            if CAN_TREAT.get(agent_type, False):
                if self._has_resources(agent):
                    actions[aid] = self._encode_action(TASK_TREAT)
                else:
                    actions[aid] = self._encode_action(TASK_REFILL)
            else:
                actions[aid] = self._encode_action(TASK_FIND)
        return actions


POLICY_MAP = {
    "random": RandomPolicy,
    "strict_treat": StrictTreatPolicy,
    "fcfs": FCFSPolicy,
    "greedy": GreedyPolicy,
    "priority": PriorityPolicy,
}


def evaluate_baseline(
    baseline_name: str,
    num_episodes: int = 100,
    num_agents: int = 15,
    num_casualties: int = 50,
    max_steps: int = 1200,
    seed: int = 1000,
    map_size: tuple = (30, 30),
    disaster_severity: str = "medium",
    num_depots: int = 3,
):
    """运行启发式基线评估（默认环境协议与 evaluate.py 一致）。"""
    policy_cls = POLICY_MAP[baseline_name]

    rr_list, dr_list, steps_list = [], [], []
    rew_list, shares_list, unnecessary_list, share_reward_list = [], [], [], []

    for i in range(num_episodes):
        env = DisasterSim(
            seed=seed + i,
            map_size=map_size,
            num_agents=num_agents,
            num_casualties=num_casualties,
            num_depots=num_depots,
            max_steps=max_steps,
            disaster_severity=disaster_severity,
        )
        obs_dict, info = env.reset()
        policy = policy_cls(num_agents=num_agents, seed=seed + i)
        ep_steps = 0
        ep_rew = 0.0

        for step in range(max_steps):
            actions = policy.select_actions(env)
            obs_dict, reward_dict, terminated, truncated, info = env.step(actions)
            ep_steps += 1
            ep_rew += float(np.mean([reward_dict.get(a, 0.0) for a in range(num_agents)]))
            if terminated or truncated:
                break

        rescued = env.statistics["total_rescued"]
        deaths = env.statistics["total_deaths"]
        rr = rescued / max(1, num_casualties)
        dr = deaths / max(1, num_casualties)

        rr_list.append(rr)
        dr_list.append(dr)
        steps_list.append(ep_steps)
        rew_list.append(ep_rew)
        shares_list.append(int(env.statistics.get("total_shares", 0)))
        unnecessary_list.append(int(env.statistics.get("total_unnecessary_shares", 0)))
        share_reward_list.append(float(env.statistics.get("total_share_reward", 0.0)))

        if (i + 1) % 20 == 0 or i == num_episodes - 1:
            logger.info(
                f"[{baseline_name}] [{i+1}/{num_episodes}] "
                f"RR={rr:.2%} DR={dr:.2%} steps={ep_steps}"
            )

    rr_mean = float(np.mean(rr_list))
    rr_std = float(np.std(rr_list))
    dr_mean = float(np.mean(dr_list))
    steps_mean = float(np.mean(steps_list))
    rew_mean = float(np.mean(rew_list))
    # 每步奖励 = 平均 episode 累计奖励 / 平均 episode 步数（与 rew_mean、
    # steps_mean 两列一致）。
    reward_per_step_mean = float(rew_mean / steps_mean) if steps_mean > 0 else 0.0

    logger.info("=" * 60)
    logger.info(f"[{baseline_name}] Summary (n={num_episodes})")
    logger.info(f"  Rescue Rate:  {rr_mean:.2%} ± {rr_std:.2%}")
    logger.info(f"  Death Rate:   {dr_mean:.2%}")
    logger.info(f"  Avg Reward:   {rew_mean:.1f}  per-step={reward_per_step_mean:.3f}")
    logger.info(f"  Avg Steps:    {steps_mean}")
    logger.info("=" * 60)

    return {
        "baseline": baseline_name,
        "num_episodes": num_episodes,
        "seed": seed,
        "num_agents": num_agents,
        "num_casualties": num_casualties,
        "max_steps": max_steps,
        "map_size": list(map_size),
        "disaster_severity": disaster_severity,
        "num_depots": num_depots,
        "rr_mean": round(rr_mean, 4),
        "rr_std": round(rr_std, 4),
        "dr_mean": round(dr_mean, 4),
        "rew_mean": round(rew_mean, 2),
        "reward_per_step_mean": round(reward_per_step_mean, 4),
        "steps_mean": round(steps_mean, 1),
        "shares_mean": round(float(np.mean(shares_list)), 2),
        "unnecessary_shares_mean": round(float(np.mean(unnecessary_list)), 2),
        "share_reward_mean": round(float(np.mean(share_reward_list)), 2),
        "rr_list": rr_list,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_episodes", type=int, default=100)
    parser.add_argument("--num_agents", type=int, default=15)
    parser.add_argument("--num_casualties", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--map_size", type=int, nargs=2, default=[30, 30])
    parser.add_argument("--disaster_severity", type=str, default="medium")
    parser.add_argument("--num_depots", type=int, default=3)
    parser.add_argument(
        "--baseline", type=str, default="all",
        choices=["all", "random", "strict_treat", "fcfs", "greedy", "priority"],
    )
    parser.add_argument("--save_dir", type=str, default=None)
    args = parser.parse_args()

    baselines = ["random", "strict_treat", "fcfs", "greedy", "priority"] if args.baseline == "all" else [args.baseline]
    results = {}

    for name in baselines:
        logger.info(f"\n{'='*60}\nEvaluating baseline: {name}\n{'='*60}")
        result = evaluate_baseline(
            baseline_name=name,
            num_episodes=args.num_episodes,
            num_agents=args.num_agents,
            num_casualties=args.num_casualties,
            max_steps=args.max_steps,
            seed=args.seed,
            map_size=tuple(args.map_size),
            disaster_severity=args.disaster_severity,
            num_depots=args.num_depots,
        )
        results[name] = result

    # 汇总对比表
    if len(results) > 1:
        logger.info("\n" + "=" * 60)
        logger.info("Baseline Comparison Summary")
        logger.info(f"{'Baseline':<12} {'RR':<12} {'DR':<10} {'Steps':<8}")
        logger.info("-" * 42)
        for name, r in results.items():
            logger.info(
                f"{name:<12} {r['rr_mean']:.2%}±{r['rr_std']:.2%}  "
                f"{r['dr_mean']:.2%}    {r['steps_mean']:.0f}"
            )
        logger.info("=" * 60)

    if args.save_dir:
        save_path = Path(args.save_dir) / "baseline_results.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        # 移除 rr_list 以节省空间
        for r in results.values():
            r.pop("rr_list", None)
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"results saved -> {save_path}")


if __name__ == "__main__":
    main()
