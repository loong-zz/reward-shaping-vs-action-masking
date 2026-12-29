"""
QPLEX (Dueling QMIX) —— Dueling 值分解网络。

依据：Wang et al. 2021 "QPLEX: Duplex Dueling Network with Value Decomposition".

设计：
1. QPLEXMixer：dueling 分解
   - V(s)：通过 hypernetwork 从 state 生成标量（团队状态价值）
   - A_i：各 agent 的 advantage 值（输入到 mixer 的 per-agent Q）
   - w_i：通过 hypernetwork 从 state 生成，用 sigmoid 压缩到 [0,1]（保持非负）
   - A_i 中心化：A_i - mean(A_i)，保证 advantage 之和为 0
   - Q_total = V(s) + sum(w_i * (A_i - mean(A_i)))
2. QPLEXLayer：与 MARLLayer 接口一致（继承）
3. QPLEXConfig：继承 MARLConfig

接口与 MARLLayer 完全兼容：select_actions / compute_td_loss / state_dict / load_state_dict

注：v33 实验失败，此处作为反例保留复现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v2.algorithms.marl_layer import (
    MARLConfig, MARLLayer, NoisyLinear, QNetwork,
)


@dataclass
class QPLEXConfig(MARLConfig):
    """QPLEX 超参数（继承 MARLConfig）。"""
    # Advantage 压缩：sigmoid 输出范围
    # True（默认）= w_i ∈ [0, 1]；False = w_i 无约束
    adv_sigmoid: bool = True


class QPLEXMixer(nn.Module):
    """QPLEX Dueling Mixing Network：Q_total = V(s) + sum(w_i * (A_i - mean(A_i))).

    与 QMIX 的区别：
    - 显式分离 V(s) 和 A_i（dueling 结构）
    - V(s) 由 state 直接生成（不依赖 agent Q）
    - A_i 通过 w_i 加权后求和（保留 QMIX 的 hypernetwork 风格）
    - A_i 中心化消除冗余自由度（与 Dueling DQN 一致）
    """

    def __init__(self, num_agents: int, state_dim: int, embed_dim: int = 32,
                 adv_sigmoid: bool = True):
        super().__init__()
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        self.adv_sigmoid = adv_sigmoid

        # V(s)：state → 标量状态价值
        # 与 QPLEX 论文一致，V 是团队级别的（每个 batch 一个标量）
        self.hyper_v = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

        # w_i：state → (num_agents,) advantage 权重
        # 用 sigmoid 压缩到 [0,1]，保留非负性（与 QMIX 单调性约束精神一致）
        self.hyper_w = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_agents),
        )

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            agent_qs: (B, num_agents) per-agent Q 值（作为 advantage A_i）
            state: (B, state_dim) 全局状态
        Returns:
            q_total: (B,) 团队总 Q 值
        """
        # V(s)：(B, 1) → (B,)
        v = self.hyper_v(state).squeeze(-1)  # (B,)

        # w_i：(B, num_agents)
        w = self.hyper_w(state)
        if self.adv_sigmoid:
            w = torch.sigmoid(w)

        # A_i 中心化：A_i - mean(A_i)
        # 这样 sum(A_i_centered) = 0，与 Dueling DQN 一致
        a_mean = agent_qs.mean(dim=1, keepdim=True)  # (B, 1)
        a_centered = agent_qs - a_mean  # (B, num_agents)

        # Q_total = V(s) + sum(w_i * A_i_centered)
        # 广播：(B, num_agents) * (B, num_agents) → (B, num_agents) → sum → (B,)
        weighted_adv = (w * a_centered).sum(dim=1)  # (B,)
        q_total = v + weighted_adv
        return q_total


class QPLEXLayer(MARLLayer):
    """QPLEX：MARLLayer 的子类，替换 mixer 为 dueling 分解。

    其余接口（select_actions / state_dict / load_state_dict 等）完全继承自 MARLLayer。
    compute_td_loss 复用 MARLLayer 的实现（因为 mixer 接口一致）。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        config: Optional[QPLEXConfig] = None,
        state_dim: int = 0,
        device: str = "cpu",
        seed: int = 42,
    ):
        # 调用父类构造（会创建 QMIXMixer，随后替换为 QPLEXMixer）
        super().__init__(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=num_agents,
            config=config or QPLEXConfig(),
            state_dim=state_dim,
            device=device,
            seed=seed,
        )

        # 替换 mixer 为 QPLEXMixer（dueling 分解）
        if state_dim > 0:
            adv_sigmoid = getattr(self.cfg, "adv_sigmoid", True)
            self.mixer = QPLEXMixer(
                num_agents, state_dim, self.cfg.mix_embed_dim, adv_sigmoid=adv_sigmoid
            ).to(self.device)
            self.target_mixer = QPLEXMixer(
                num_agents, state_dim, self.cfg.mix_embed_dim, adv_sigmoid=adv_sigmoid
            ).to(self.device)
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            for p in self.target_mixer.parameters():
                p.requires_grad = False
            # 重建优化器
            params = list(self.q_net.parameters()) + list(self.mixer.parameters())
            self.optimizer = torch.optim.Adam(params, lr=self.cfg.learning_rate)


__all__ = ["QPLEXConfig", "QPLEXLayer", "QPLEXMixer"]
