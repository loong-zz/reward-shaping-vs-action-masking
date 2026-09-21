"""检查 Q-net 参数名，确认哪些参数相同（怀疑 weight_mu 未被训练）。"""
from __future__ import annotations
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC

STATE_DIM = 12


def load_q_state(ckpt_path: Path):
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
        num_agents=15, config=marl_cfg, state_dim=STATE_DIM,
    )
    marl.load_state_dict(marl_state)
    return marl.q_net.state_dict(), marl_state


base = Path("..")
q_a, _ = load_q_state(base / "train_v2_v36_s42" / "best.pt")
q_b, _ = load_q_state(base / "train_v2_wqmix_s42" / "best.pt")

print(f"{'Param Name':<45} {'Shape':<18} {'Same?'}")
print("-" * 80)
for k in q_a:
    if k in q_b:
        same = torch.allclose(q_a[k], q_b[k])
        print(f"{k:<45} {str(list(q_a[k].shape)):<18} {'SAME' if same else 'DIFF'}")
