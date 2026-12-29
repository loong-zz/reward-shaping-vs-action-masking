"""
ReplayBuffer —— 支持优先级经验回放（PER）的环形缓冲区。

依据：设计文档 §5.2（MARL 训练）。

设计：
1. 存 (obs_dict, actions_dict, reward, next_obs_dict, done)
2. 每条样本按 agent 维度对齐（用 padding agent_id 占位）
3. 用 numpy 数组加速批量采样
4. 支持 per-agent 个体奖励（非团队均分）
5. P1-2: 支持优先级经验回放（PER）
   - 优先级 p_i = |δ_i| + ε
   - 采样概率 P(i) = p_i^α / Σ p_j^α
   - 重要性采样权重 w_i = (1/N * 1/P(i))^β
   - 新样本初始优先级 = max_priority（保证至少被采样一次）
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, Union
import numpy as np


@dataclass
class Transition:
    """单步经验（针对所有 agent）。"""
    obs: Dict[int, np.ndarray]          # {aid: obs_vec}
    actions: Dict[int, int]             # {aid: action_idx}
    reward: Union[float, np.ndarray]    # 标量(team) 或 per-agent array
    next_obs: Dict[int, np.ndarray]
    done: bool
    state: Optional[np.ndarray] = None        # 全局状态（QMIX）
    next_state: Optional[np.ndarray] = None   # 下一步全局状态（QMIX）


class ReplayBuffer:
    """FIFO 经验回放，支持 PER（优先级经验回放）。"""

    def __init__(self, capacity: int, num_agents: int, obs_dim: int, action_dim: int,
                 state_dim: int = 0,
                 use_per: bool = True,
                 per_alpha: float = 0.6,
                 per_beta: float = 0.4,
                 per_epsilon: float = 1e-6,
                 seed: Optional[int] = None):
        self.capacity = int(capacity)
        # 采样 RNG：绑定种子后可复现（seed=None 保持旧行为）
        self.rng = np.random.default_rng(seed)
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.state_dim = state_dim

        # 用 np 数组存，按 agent 维度（缺失 agent 用 padding）
        self.obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, num_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents), dtype=np.int64)
        self.agent_mask = np.zeros((capacity, num_agents), dtype=np.float32)
        # per-agent 个体奖励 (capacity, num_agents)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        # 全局状态（QMIX）
        if state_dim > 0:
            self.states = np.zeros((capacity, state_dim), dtype=np.float32)
            self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        else:
            self.states = None
            self.next_states = None

        # P1-2: PER 优先级
        self.use_per = use_per
        self.per_alpha = per_alpha
        self.per_beta = per_beta
        self.per_epsilon = per_epsilon
        if use_per:
            self.priorities = np.zeros(capacity, dtype=np.float32)
            self.max_priority = 1.0  # 初始最大优先级

        self._idx = 0
        self._size = 0

    def __len__(self):
        return self._size

    def add(self, tr: Transition):
        """存一条经验。agent 不全时用 mask 标记。"""
        i = self._idx
        for aid in range(self.num_agents):
            if aid in tr.obs:
                self.obs[i, aid, :] = tr.obs[aid]
                self.next_obs[i, aid, :] = tr.next_obs.get(aid, np.zeros(self.obs_dim, dtype=np.float32))
                self.actions[i, aid] = tr.actions.get(aid, 0)
                self.agent_mask[i, aid] = 1.0
            else:
                self.obs[i, aid, :] = 0.0
                self.next_obs[i, aid, :] = 0.0
                self.actions[i, aid] = 0
                self.agent_mask[i, aid] = 0.0

        # 存储 per-agent 奖励
        if isinstance(tr.reward, np.ndarray) and tr.reward.ndim == 1:
            self.rewards[i, :] = tr.reward[:self.num_agents]
        elif isinstance(tr.reward, dict):
            for aid in range(self.num_agents):
                self.rewards[i, aid] = tr.reward.get(aid, 0.0)
        else:
            # 标量 → 广播到所有 agent（向后兼容）
            self.rewards[i, :] = float(tr.reward)

        self.dones[i] = 1.0 if tr.done else 0.0

        # 全局状态（QMIX）
        if self.states is not None:
            if tr.state is not None:
                self.states[i, :] = tr.state
            if tr.next_state is not None:
                self.next_states[i, :] = tr.next_state

        # P1-2: 新样本设为最大优先级，保证至少被采样一次
        if self.use_per:
            self.priorities[i] = self.max_priority

        self._idx = (self._idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """
        采样 batch_size 条。

        PER 模式下返回：
        - indices: 采样的样本索引，用于更新优先级
        - is_weights: 重要性采样权重，用于修正梯度偏差
        """
        if self._size < batch_size:
            raise ValueError(f"buffer size {self._size} < batch {batch_size}")

        if self.use_per:
            # 按优先级概率采样
            prios = self.priorities[:self._size]
            probs = prios ** self.per_alpha
            probs = probs / probs.sum()
            idxs = self.rng.choice(self._size, size=batch_size, p=probs, replace=False)
            # 计算重要性采样权重
            # w_i = (1/N * 1/P(i))^β
            weights = (self._size * probs[idxs]) ** (-self.per_beta)
            # 归一化权重（除以最大值，稳定训练）
            weights = weights / weights.max()
        else:
            idxs = self.rng.integers(0, self._size, size=batch_size)
            weights = np.ones(batch_size, dtype=np.float32)

        result = {
            "obs": self.obs[idxs],
            "actions": self.actions[idxs],
            "rewards": self.rewards[idxs],          # (B, num_agents)
            "next_obs": self.next_obs[idxs],
            "dones": self.dones[idxs],
            "agent_mask": self.agent_mask[idxs],
            "indices": idxs,
            "is_weights": weights.astype(np.float32),
        }
        if self.states is not None:
            result["states"] = self.states[idxs]
            result["next_states"] = self.next_states[idxs]
        return result

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        更新指定索引样本的优先级。

        Args:
            indices: 样本索引数组 (B,)
            td_errors: 对应的 TD error 绝对值 (B,)
        """
        if not self.use_per:
            return
        priorities = np.abs(td_errors) + self.per_epsilon
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max()))


__all__ = ["Transition", "ReplayBuffer"]
