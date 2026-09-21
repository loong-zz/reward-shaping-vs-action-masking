"""用随机 action 运行 env，看 RR 是否由 env seed 决定（与 action 无关）。"""
from __future__ import annotations
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.egt_layer import EGTLayer, EGTConfig


def run_random(seed, num_agents=15, num_casualties=50, max_steps=1200, action_dim=12):
    rng = np.random.default_rng(seed)
    env = DisasterSim(seed=seed, num_agents=num_agents,
                      num_casualties=num_casualties, max_steps=max_steps)
    egt = EGTLayer(EGTConfig())
    obs, _ = env.reset()
    egt.reset()
    env.egt_signal_fn = egt.get_signal
    env.egt_lambda_fn = egt.get_lambda
    for step in range(max_steps):
        # 完全随机 action
        actions = {a: int(rng.integers(0, action_dim)) for a in range(num_agents)}
        obs, _, term, trunc, _ = env.step(actions)
        if term or trunc:
            break
    rr = env.statistics["total_rescued"] / max(1, num_casualties)
    return rr, step + 1


def run_fmask_compliant(seed, num_agents=15, num_casualties=50, max_steps=1200):
    """functional_mask 合规的随机 action（DRONE→FIND, 其他→TREAT/REFILL/FIND）。"""
    rng = np.random.default_rng(seed)
    env = DisasterSim(seed=seed, num_agents=num_agents,
                      num_casualties=num_casualties, max_steps=max_steps)
    egt = EGTLayer(EGTConfig())
    obs, _ = env.reset()
    egt.reset()
    env.egt_signal_fn = egt.get_signal
    env.egt_lambda_fn = egt.get_lambda

    # action 索引: NUM_TASKS=4 (TREAT=1, FIND=2, REFILL=3, SHARE=0), NUM_COMMS=3
    # action_idx = comm * NUM_TASKS + task_id
    NUM_TASKS = 4
    FIND_IDX = 2  # task_id for FIND

    for step in range(max_steps):
        actions = {}
        for aid in range(num_agents):
            agent_obs = obs[aid]
            agent_type_code = float(agent_obs[2])
            resource_ratio = float(agent_obs[3])
            can_treat = agent_type_code >= 0.4
            has_resources = resource_ratio > 0.0

            if can_treat:
                if has_resources:
                    task_id = 1  # TREAT
                else:
                    task_id = 3  # REFILL
            else:
                task_id = FIND_IDX  # FIND
            comm = int(rng.integers(0, 3))
            actions[aid] = comm * NUM_TASKS + task_id
        obs, _, term, trunc, _ = env.step(actions)
        if term or trunc:
            break
    rr = env.statistics["total_rescued"] / max(1, num_casualties)
    return rr, step + 1


print("=== 完全随机 action ===")
print(f"{'Seed':<8} {'RR':<8} {'Steps':<8}")
for seed in range(1000, 1005):
    rr, steps = run_random(seed)
    print(f"{seed:<8} {rr:<8.4f} {steps:<8}")

print("\n=== functional_mask 合规的随机 action ===")
print(f"{'Seed':<8} {'RR':<8} {'Steps':<8}")
for seed in range(1000, 1005):
    rr, steps = run_fmask_compliant(seed)
    print(f"{seed:<8} {rr:<8.4f} {steps:<8}")

print("\n=== 对比模型 RR (已知 v36_s42 = [0.98, 0.80, 0.56, 0.24, 0.42]) ===")
print("如果随机 action 也得到相同 RR，说明 RR 由 env seed 决定，与模型无关")
