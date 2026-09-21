"""对比多个模型的 5ep RR，找出哪些真的不同。"""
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
    return marl


def run_eps(marl, num_episodes=5, num_agents=15, num_casualties=50, max_steps=1200):
    rr_list = []
    for ep in range(num_episodes):
        env = DisasterSim(seed=1000 + ep, num_agents=num_agents,
                          num_casualties=num_casualties, max_steps=max_steps)
        egt = EGTLayer(EGTConfig())
        obs, _ = env.reset()
        egt.reset()
        env.egt_signal_fn = egt.get_signal
        env.egt_lambda_fn = egt.get_lambda
        for step in range(max_steps):
            actions = marl.select_actions(obs, greedy=True, use_noise=False)
            obs, _, term, trunc, _ = env.step(actions)
            if term or trunc:
                break
        rr = env.statistics["total_rescued"] / max(1, num_casualties)
        rr_list.append(rr)
    return rr_list


base = Path("..")
models = [
    ("v36_s42", "train_v2_v36_s42/best.pt"),
    ("v36_s43", "train_v2_v36_s43/best.pt"),
    ("v36_s44", "train_v2_v36_s44/best.pt"),
    ("v36_off_s42", "train_v2_v36_off_s42/best.pt"),
    ("v36_off_s43", "train_v2_v36_off_s43/best.pt"),
    ("v36_off_s44", "train_v2_v36_off_s44/best.pt"),
    ("v36_fixed_s42", "train_v2_v36_fixed_s42/best.pt"),
    ("v36_fixed_s43", "train_v2_v36_fixed_s43/best.pt"),
    ("v36_fixed_s44", "train_v2_v36_fixed_s44/best.pt"),
    ("wqmix_s42", "train_v2_wqmix_s42/best.pt"),
    ("wqmix_s43", "train_v2_wqmix_s43/best.pt"),
    ("wqmix_s44", "train_v2_wqmix_s44/best.pt"),
    ("qplex_s42", "train_v2_qplex_s42/best.pt"),
]

print(f"{'Model':<20} {'RR[5ep]':<40} {'mean':<8}")
print("-" * 70)
results = {}
for name, path in models:
    ckpt = base / path
    if not ckpt.exists():
        print(f"{name:<20} (checkpoint not found)")
        continue
    marl = load_model(ckpt)
    rr = run_eps(marl, num_episodes=5)
    results[name] = rr
    print(f"{name:<20} {[f'{r:.2f}' for r in rr]!s:<40} {np.mean(rr):.4f}")

# 找出相同的模型组
print("\n=== RR 完全相同的模型组 ===")
seen = {}
for name, rr in results.items():
    key = tuple(round(r, 4) for r in rr)
    if key not in seen:
        seen[key] = []
    seen[key].append(name)

for key, names in seen.items():
    if len(names) > 1:
        print(f"  {names} → RR={[f'{r:.2f}' for r in key]}")
