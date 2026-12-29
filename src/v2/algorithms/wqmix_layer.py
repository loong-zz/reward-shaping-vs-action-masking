"""
WQMIX (Weighted QMIX) —— QMIX 的加权变体。

依据：Rashid et al. 2020 "Weighted QMIX: Improving Sequential Quality of QMIX".

设计：
1. WQMIXMixer：与 QMIXMixer 结构相同，但移除 torch.abs()，允许负权重
   - 原版 QMIX 用 abs 强制单调性，无法表达非单调的 agent 协作关系
   - WQMIX 放开此约束，通过加权损失补偿
2. WQMIXLayer：compute_td_loss 中使用加权损失
   - OW-QMIX (Optimistically-Weighted)：downweight 正 Q 样本，让网络多关注负 Q
   - weight = torch.where(q_total > 0, w_lambda, 1.0)
   - w_lambda=0.5：正 Q 样本权重减半（中心化权重）
3. 其他逻辑与 QMIX 相同（Double DQN、Noisy DQN、EGT 角色分配等）

接口与 MARLLayer 完全兼容：select_actions / compute_td_loss / state_dict / load_state_dict
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v2.algorithms.marl_layer import (
    MARLConfig, MARLLayer, QMIXMixer, QNetwork, NoisyLinear,
)


@dataclass
class WQMIXConfig(MARLConfig):
    """WQMIX 超参数（继承 MARLConfig）。"""
    # OW-QMIX 中心化权重：正 Q 样本被 downweight 到 w_lambda
    # 论文中 w ∈ (0, 1)，越小越激进；0.5 是 OW-QMIX 默认值
    w_lambda: float = 0.5


class WQMIXMixer(nn.Module):
    """WQMIX Mixing Network：与 QMIXMixer 相同，但移除非负约束。

    Q_total = W2^T · ReLU(W1^T · Q_agents + b1) + b2
    其中 W1, W2 通过 hypernetwork 从 global state 生成，**允许负值**。
    """

    def __init__(self, num_agents: int, state_dim: int, embed_dim: int = 32):
        super().__init__()
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim

        # Hypernetwork: state → W1 (num_agents × embed_dim), b1 (embed_dim)
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_agents * embed_dim),
        )
        self.hyper_b1 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
        )

        # Hypernetwork: state → W2 (embed_dim × 1), b2 (1)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, 1),
        )

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            agent_qs: (B, num_agents) per-agent Q 值
            state: (B, state_dim) 全局状态
        Returns:
            q_total: (B,) 团队总 Q 值
        """
        B = agent_qs.shape[0]

        # W1: (B, num_agents * embed_dim) → (B, num_agents, embed_dim)
        w1 = self.hyper_w1(state).view(B, self.num_agents, self.embed_dim)
        # WQMIX: 不做 abs，允许负权重（违反单调性约束）

        # b1: (B, embed_dim)
        b1 = self.hyper_b1(state)

        # W2: (B, embed_dim) → (B, embed_dim, 1)
        w2 = self.hyper_w2(state).view(B, self.embed_dim, 1)
        # WQMIX: 不做 abs

        # b2: (B, 1)
        b2 = self.hyper_b2(state)

        # agent_qs: (B, 1, num_agents) × (B, num_agents, embed_dim) → (B, 1, embed_dim)
        hidden = torch.bmm(agent_qs.unsqueeze(1), w1) + b1.unsqueeze(1)
        hidden = F.relu(hidden)

        # (B, 1, embed_dim) × (B, embed_dim, 1) → (B, 1, 1)
        q_total = torch.bmm(hidden, w2) + b2.unsqueeze(1)
        return q_total.squeeze(-1).squeeze(-1)  # (B,)


class WQMIXLayer(MARLLayer):
    """WQMIX：MARLLayer 的子类，替换 mixer 并改用加权损失。

    其余接口（select_actions / state_dict / load_state_dict 等）完全继承自 MARLLayer。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        config: Optional[WQMIXConfig] = None,
        state_dim: int = 0,
        device: str = "cpu",
        seed: int = 42,
    ):
        # 调用父类构造（会创建 QMIXMixer，随后替换为 WQMIXMixer）
        super().__init__(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=num_agents,
            config=config or WQMIXConfig(),
            state_dim=state_dim,
            device=device,
            seed=seed,
        )

        # 替换 mixer 为 WQMIXMixer（允许负权重）
        if state_dim > 0:
            self.mixer = WQMIXMixer(num_agents, state_dim, self.cfg.mix_embed_dim).to(self.device)
            self.target_mixer = WQMIXMixer(num_agents, state_dim, self.cfg.mix_embed_dim).to(self.device)
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            for p in self.target_mixer.parameters():
                p.requires_grad = False
            # 重建优化器，把新的 mixer 参数纳入
            params = list(self.q_net.parameters()) + list(self.mixer.parameters())
            self.optimizer = torch.optim.Adam(params, lr=self.cfg.learning_rate)

    def compute_td_loss(
        self,
        obs_batch: np.ndarray,
        actions_batch: np.ndarray,
        rewards_batch: np.ndarray,
        next_obs_batch: np.ndarray,
        dones_batch: np.ndarray,
        state_batch: Optional[np.ndarray] = None,
        next_state_batch: Optional[np.ndarray] = None,
        is_weights: Optional[np.ndarray] = None,
    ) -> tuple:
        """WQMIX TD loss：用 OW-QMIX 加权损失替代普通 MSE。

        weight = torch.where(q_total > 0, w_lambda, 1.0)
        - 正 Q 样本被 downweight（OW-QMIX 中心化权重）
        - 负 Q 样本权重保持 1.0（让网络多关注被低估的情况）
        """
        B = obs_batch.shape[0]
        obs = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(next_obs_batch, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions_batch, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards_batch, dtype=torch.float32, device=self.device)
        if rewards.ndim == 1:
            rewards = rewards.unsqueeze(-1).expand(-1, self.num_agents)
        dones = torch.as_tensor(dones_batch, dtype=torch.float32, device=self.device)

        use_mixer = self.mixer is not None and state_batch is not None
        if use_mixer:
            states = torch.as_tensor(state_batch, dtype=torch.float32, device=self.device)
            next_states = torch.as_tensor(next_state_batch, dtype=torch.float32, device=self.device)

        # G2: 角色 batch
        if self.cfg.use_role_heads:
            role_array = np.array(
                [self.strategy_assignment.get(aid, 0) for aid in range(self.num_agents)],
                dtype=np.int64,
            )
            role_batch = np.tile(role_array, (B, 1))
            roles = torch.as_tensor(role_batch, dtype=torch.long, device=self.device).view(B * self.num_agents)
            next_roles = roles
        else:
            roles = None
            next_roles = None

        # === Q_total（当前） ===
        q_all = self.q_net(obs.view(B * self.num_agents, -1), role=roles).view(B, self.num_agents, -1)
        q_taken = q_all.gather(2, actions.unsqueeze(-1)).squeeze(-1)

        if use_mixer:
            q_total = self.mixer(q_taken, states)
        else:
            q_total = q_taken.sum(dim=1)

        # === target Q_total ===
        with torch.no_grad():
            q_next_online = self.q_net(next_obs.view(B * self.num_agents, -1), role=next_roles).view(B, self.num_agents, -1)
            next_actions = q_next_online.argmax(dim=-1)
            q_next_all = self.target_q_net(next_obs.view(B * self.num_agents, -1), role=next_roles).view(B, self.num_agents, -1)
            q_next_taken = q_next_all.gather(2, next_actions.unsqueeze(-1)).squeeze(-1)

            if use_mixer:
                q_next_total = self.target_mixer(q_next_taken, next_states)
            else:
                q_next_total = q_next_taken.sum(dim=1)

            team_reward = rewards.sum(dim=1)
            target = team_reward + self.cfg.gamma * (1 - dones) * q_next_total

        # === OW-QMIX 加权损失 ===
        td_errors = (q_total - target).detach()  # (B,)
        w_lambda = getattr(self.cfg, "w_lambda", 0.5)
        # weight = w_lambda if q_total > 0 else 1.0
        wqmix_weight = torch.where(q_total > 0, torch.full_like(q_total, w_lambda), torch.ones_like(q_total))

        if is_weights is not None:
            weights = torch.as_tensor(is_weights, dtype=torch.float32, device=self.device)
            # PER 权重 × WQMIX 权重
            total_weight = weights * wqmix_weight
            loss = (total_weight * (q_total - target) ** 2).mean()
        else:
            loss = (wqmix_weight * (q_total - target) ** 2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip)
        if self.mixer is not None:
            torch.nn.utils.clip_grad_norm_(self.mixer.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        # target 网络更新
        self._steps_since_target_update += 1
        if self.cfg.use_soft_update:
            with torch.no_grad():
                for tp, op in zip(self.target_q_net.parameters(), self.q_net.parameters()):
                    tp.data.mul_(1 - self.cfg.tau).add_(op.data, alpha=self.cfg.tau)
                if self.mixer is not None:
                    for tp, op in zip(self.target_mixer.parameters(), self.mixer.parameters()):
                        tp.data.mul_(1 - self.cfg.tau).add_(op.data, alpha=self.cfg.tau)
        elif self._steps_since_target_update >= self.target_update_interval:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
            if self.mixer is not None:
                self.target_mixer.load_state_dict(self.mixer.state_dict())
            self._steps_since_target_update = 0

        # Noisy DQN：每步重置噪声
        self.q_net.reset_noise()
        self.target_q_net.reset_noise()

        if self.cfg.noisy_std_decay < 1.0:
            self._decay_noisy_std()

        # ε 衰减
        self.train_step += 1
        self.eps = max(
            self.cfg.eps_end,
            self.cfg.eps_start - (self.cfg.eps_start - self.cfg.eps_end)
            * (self.train_step / max(1, self.cfg.eps_decay_steps))
        )
        return float(loss.item()), td_errors.cpu().numpy()


__all__ = ["WQMIXConfig", "WQMIXLayer", "WQMIXMixer"]
