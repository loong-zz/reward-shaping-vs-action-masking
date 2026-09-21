"""直接对比两个模型在相同 env 下的完整 action 序列和 RR。"""
from __future__ import annotations
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch
from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC

STATE_DIM = 12


def load_model(ckpt_path: Path, num_agents: int = 15):
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    marl_state = blob["marl_state"]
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
        noisy_std_decay=cfg_dict.get("noisy_std_decay", 0.9995),
        noisy_std_min=cfg_dict.get("noisy_std_min", 0.1),
        use_dynamic_mask=cfg_dict.get("use_dynamic_mask", True),
        dynamic_refill_threshold=cfg_dict.get("dynamic_refill_threshold", 0.2),
        use_functional_mask=True,
        use_role_heads=cfg_dict.get("use_role_heads", False),
        num_roles=cfg_dict.get("num_roles", 3),
    )
    marl = MARLLayer(
        obs_dim=DEFAULT_OBS_SPEC.dim, action_dim=ACTION_DIM,
        num_agents=num_agents, config=marl_cfg, state_dim=STATE_DIM,
    )
    marl.load_state_dict(marl_state)
    # 打印 weight_mu hash 验证模型不同
    wm = marl.q_net.shared[0].weight_mu
    print(f"  {ckpt_path.parent.name}: shared.0.weight_mu hash={hash(wm.data.numpy().tobytes())}")
    return marl


def run_episode(marl, seed, num_agents=15, num_casualties=50, max_steps=1200):
    env = DisasterSim(seed=seed, num_agents=num_agents,
                      num_casualties=num_casualties, max_steps=max_steps)
    egt = EGTLayer(EGTConfig())
    obs, _ = env.reset()
    egt.reset()
    env.egt_signal_fn = egt.get_signal
    env.egt_lambda_fn = egt.get_lambda

    actions_seq = []
    for step in range(max_steps):
        actions = marl.select_actions(obs, greedy=True, use_noise=False)
        actions_seq.append(tuple(actions[a] for a in range(num_agents)))
        obs, _, term, trunc, _ = env.step(actions)
        if term or trunc:
            break
    rr = env.statistics["total_rescued"] / max(1, num_casualties)
    return rr, len(actions_seq), actions_seq


base = Path("..")
print("加载模型...")
marl_a = load_model(base / "train_v2_v36_s42" / "best.pt")
marl_b = load_model(base / "train_v2_wqmix_s42" / "best.pt")

print("\n运行 episode 0 (seed=1000)...")
rr_a, steps_a, act_a = run_episode(marl_a, seed=1000)
rr_b, steps_b, act_b = run_episode(marl_b, seed=1000)

print(f"  v36_s42:   RR={rr_a:.4f} steps={steps_a}")
print(f"  wqmix_s42: RR={rr_b:.4f} steps={steps_b}")

# 对比前 20 步的 action
print("\n前 20 步 action 对比:")
match_count = 0
total = min(20, len(act_a), len(act_b))
for i in range(total):
    a_actions = act_a[i]
    b_actions = act_b[i]
    matches = sum(1 for x, y in zip(a_actions, b_actions) if x == y)
    match_count += matches
    print(f"  step {i:3d}: v36={a_actions[:5]} wqmix={b_actions[:5]} match={matches}/15")
print(f"  前 {total} 步总 match: {match_count}/{total*15} = {match_count/(total*15):.1%}")

# 对比全 episode
min_len = min(len(act_a), len(act_b))
all_match = sum(1 for i in range(min_len)
                for x, y in zip(act_a[i], act_b[i]) if x == y)
print(f"\n全 episode match: {all_match}/{min_len*15} = {all_match/(min_len*15):.1%}")
