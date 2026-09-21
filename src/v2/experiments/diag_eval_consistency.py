"""诊断脚本：验证不同模型在 functional_mask 下是否产生相同 action 序列。

加载两个不同的 best.pt，在相同 env seed 下对比 Q 值和 action 选择。
如果 action 序列一致，说明 functional_mask 主导了 action 选择，Q 值不起作用。
"""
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
from v2.experiments.evaluate import evaluate as eval_model

STATE_DIM = 12


def load_model(ckpt_path: Path, num_agents: int = 15):
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
        use_action_mask=cfg_dict.get("use_action_mask", True),
        noisy_std_decay=cfg_dict.get("noisy_std_decay", 0.9995),
        noisy_std_min=cfg_dict.get("noisy_std_min", 0.1),
        use_dynamic_mask=cfg_dict.get("use_dynamic_mask", True),
        dynamic_refill_threshold=cfg_dict.get("dynamic_refill_threshold", 0.2),
        use_functional_mask=True,  # 与 batch_eval_sota 一致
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
    return marl, blob


def compare_q_values(ckpt_a: Path, ckpt_b: Path, label_a: str, label_b: str):
    """对比两个模型在相同 env 下的 Q 值和 action。"""
    print(f"\n{'='*70}")
    print(f"对比: {label_a} vs {label_b}")
    print(f"{'='*70}")

    marl_a, blob_a = load_model(ckpt_a)
    marl_b, blob_b = load_model(ckpt_b)

    # 检查 checkpoint 元信息
    print(f"  [{label_a}] ep={blob_a.get('episode','?')} RR={blob_a.get('rescue_rate','?')}")
    print(f"  [{label_b}] ep={blob_b.get('episode','?')} RR={blob_b.get('rescue_rate','?')}")

    # 检查 Q 网络权重是否相同
    q_a = marl_a.q_net.state_dict()
    q_b = marl_b.q_net.state_dict()
    shared_keys = set(q_a.keys()) & set(q_b.keys())
    same_count = 0
    diff_count = 0
    for k in shared_keys:
        if torch.allclose(q_a[k], q_b[k]):
            same_count += 1
        else:
            diff_count += 1
    print(f"  Q-net params: {same_count} same, {diff_count} different (out of {len(shared_keys)})")

    # 运行 5 个 episode，对比 action 序列
    num_agents = 15
    action_match_total = 0
    action_total = 0
    for ep in range(5):
        env_a = DisasterSim(seed=1000 + ep, num_agents=num_agents,
                            num_casualties=50, max_steps=1200)
        env_b = DisasterSim(seed=1000 + ep, num_agents=num_agents,
                            num_casualties=50, max_steps=1200)
        egt_a = EGTLayer(EGTConfig())
        egt_b = EGTLayer(EGTConfig())

        obs_a, _ = env_a.reset()
        obs_b, _ = env_b.reset()
        egt_a.reset()
        egt_b.reset()
        env_a.egt_signal_fn = egt_a.get_signal
        env_a.egt_lambda_fn = egt_a.get_lambda
        env_b.egt_signal_fn = egt_b.get_signal
        env_b.egt_lambda_fn = egt_b.get_lambda

        ep_match = 0
        ep_total = 0
        for step in range(50):  # 只对比前 50 步
            actions_a = marl_a.select_actions(obs_a, greedy=True, use_noise=False)
            actions_b = marl_b.select_actions(obs_b, greedy=True, use_noise=False)
            for aid in range(num_agents):
                ep_total += 1
                action_total += 1
                if actions_a[aid] == actions_b[aid]:
                    ep_match += 1
                    action_match_total += 1
            # 同步推进
            obs_a, _, _, _, _ = env_a.step(actions_a)
            obs_b, _, _, _, _ = env_b.step(actions_b)
            # 如果 env 状态发散，action 对比就没意义了
        if ep_total > 0:
            print(f"  ep{ep}: action match rate = {ep_match}/{ep_total} = {ep_match/ep_total:.1%}")

    if action_total > 0:
        print(f"  总体 action match rate = {action_match_total}/{action_total} = "
              f"{action_match_total/action_total:.1%}")


def main():
    base = Path("..")
    # 对比 1: v36_s42 vs wqmix_s42 (greedy 评估结果完全相同)
    compare_q_values(
        base / "train_v2_v36_s42" / "best.pt",
        base / "train_v2_wqmix_s42" / "best.pt",
        "v36_s42", "wqmix_s42",
    )

    # 对比 2: v36_s42 vs v36_off_s42 (greedy 评估结果完全相同)
    compare_q_values(
        base / "train_v2_v36_s42" / "best.pt",
        base / "train_v2_v36_off_s42" / "best.pt",
        "v36_s42", "v36_off_s42",
    )

    # 对比 3: v36_fixed_s43 vs v36_s42 (评估结果不同，作为对照)
    compare_q_values(
        base / "train_v2_v36_fixed_s43" / "best.pt",
        base / "train_v2_v36_s42" / "best.pt",
        "v36_fixed_s43(RR=0.7326)", "v36_s42(RR=0.6176)",
    )


if __name__ == "__main__":
    main()
