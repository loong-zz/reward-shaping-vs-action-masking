"""验证关闭 functional_mask 后，不同模型的评估结果是否不同。"""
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


def load_model(ckpt_path: Path, use_fmask: bool, num_agents: int = 15):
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
        use_functional_mask=use_fmask,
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

for use_fmask in [True, False]:
    label = "functional_mask=ON" if use_fmask else "functional_mask=OFF"
    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")

    marl_a = load_model(base / "train_v2_v36_s42" / "best.pt", use_fmask)
    marl_b = load_model(base / "train_v2_wqmix_s42" / "best.pt", use_fmask)

    rr_a = run_eps(marl_a, num_episodes=5)
    rr_b = run_eps(marl_b, num_episodes=5)

    print(f"  v36_s42:   RR={[f'{r:.2f}' for r in rr_a]} mean={np.mean(rr_a):.4f}")
    print(f"  wqmix_s42: RR={[f'{r:.2f}' for r in rr_b]} mean={np.mean(rr_b):.4f}")
    print(f"  RR same? {rr_a == rr_b}")
