"""
MARL Layer (v2) —— QMIX 值分解网络。

依据：设计文档 §2.1（QMIX）、§4.1（网络结构）、§5.2（训练）。

设计：
1. 共享参数的 Agent Q 网络：obs → Q(action)
   - 所有 agent 共享同一网络参数（标准 QMIX 做法）
   - 输入：obs_dim（= DEFAULT_OBS_SPEC.dim = 52）
   - 输出：action_dim（= ACTION_DIM = 12）
2. Mixing Network：将各 agent 的 Q 值非线性组合成 Q_total
   - 输入：各 agent Q 值 + 全局状态
   - 权重通过 hypernetwork 从 state 生成，且非负（单调性约束）
   - Q_total = W2^T · ReLU(W1^T · Q_agents + b1) + b2
3. Double DQN：选动作用 online net，估值用 target net
4. Noisy DQN + EGT 角色分配：解决策略坍缩
   - NoisyLinear：网络权重加可学习噪声，greedy 时仍有探索
   - EGT 角色分配：基于策略分布给 agent 分配任务偏置，强制功能分化
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: 支持的 mask 模式（组件消融与固定预算对照共用）
MASK_MODES = ("base", "base_noshare", "fdm", "fdm_no_rescond", "fdm_no_type")
FUNCTIONAL_MASK_MODES = ("fdm", "fdm_no_rescond", "fdm_no_type")


@dataclass
class MARLConfig:
    hidden_dim: int = 64
    learning_rate: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005              # soft update 系数（仅 use_soft_update=True 时生效）
    grad_clip: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 5000
    target_update_interval: int = 100
    # P1: 软更新开关（True=软更新, False=硬同步）
    # 硬同步更稳定，防止策略过早固化到坏局部最优
    use_soft_update: bool = False
    # QMIX mixing network embed dim
    mix_embed_dim: int = 32
    # 任务数
    num_tasks: int = 4
    # Noisy DQN
    noisy_std_init: float = 0.5      # NoisyLinear 初始噪声 std（p9 基线值）
    # P2: 噪声衰减（每步 sigma *= noisy_std_decay，1.0=不衰减）
    noisy_std_decay: float = 1.0
    noisy_std_min: float = 0.1
    # EGT 角色分配：任务偏置强度（greedy 时 Q += bias * scale）
    role_bias_scale: float = 1.0
    # 固定角色分配：不随 EGT 策略分布变化，始终保持均匀分配
    # 防止 EGT 策略坍缩导致所有 agent 变成同一角色
    fixed_role_assignment: bool = True
    # 动作掩码：强制角色只能选特定任务，确保功能分化
    # 比偏置更可靠，不受 Q 值动态变化影响
    use_action_mask: bool = True
    # P3: 动态掩码：资源不足时允许所有角色 REFILL
    use_dynamic_mask: bool = True
    dynamic_refill_threshold: float = 0.2  # 资源低于容量 20% 时触发
    # 方向 C: 功能分化掩码——基于 agent 类型和资源状态动态计算掩码
    # 替换角色掩码，将 strict_treat 的功能分化规则作为硬约束注入
    # CAN_TREAT 且有资源 → {TREAT, FIND}; CAN_TREAT 且无资源 → {REFILL, FIND}; DRONE → {FIND, SHARE}
    use_functional_mask: bool = False
    # 组件消融：显式 mask 模式；空字符串表示由 use_functional_mask 推导
    # base | base_noshare | fdm | fdm_no_rescond | fdm_no_type
    mask_mode: str = ""
    # G2 实验失败回退：角色独立 Q-head 让 EFFICIENT 彻底放弃 FIND 转向 SHARE
    # greedy RR 从 34.84%（v16）崩塌到 10.50%，证明问题不在网络结构而在 reward shaping
    use_role_heads: bool = False
    num_roles: int = 3  # FAIR / EFFICIENT / BALANCED


class NoisyLinear(nn.Module):
    """NoisyLinear：权重 = μ + σ ⊙ ε，ε 为可学习的探索噪声。

    与 ε-greedy 不同，Noisy DQN 在网络权重上加噪声，即使 greedy 也能探索。
    参考：Fortunato et al. 2017 "Noisy Networks for Exploration"。
    """

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        # 可学习参数 μ, σ
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))

        # 不可学习的噪声 ε（buffer，每次 forward 重新采样）
        self.register_buffer("weight_eps", torch.empty(out_features, in_features))
        self.register_buffer("bias_eps", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        # μ 用均匀分布初始化（与标准 Linear 一致）
        bound = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-bound, bound)
        self.bias_mu.data.uniform_(-bound, bound)
        # σ 初始化为常数
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    @staticmethod
    def _scale_noise(size, device):
        x = torch.randn(size, device=device)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        # factorized Gaussian noise（与原论文一致，减少随机数维度）
        device = self.weight_mu.device
        eps_in = self._scale_noise(self.in_features, device)
        eps_out = self._scale_noise(self.out_features, device)
        self.weight_eps.copy_(eps_out.ger(eps_in))
        self.bias_eps.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # 训练时：加噪声，提供探索
            weight = self.weight_mu + self.weight_sigma * self.weight_eps
            bias = self.bias_mu + self.bias_sigma * self.bias_eps
        else:
            # 评估时：仅用 μ（确定性），探索依赖 ε-greedy
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class QNetwork(nn.Module):
    """单 agent Q 网络：obs → Q(action)。

    G2: 支持每个 EGT 角色独立 Q-head（共享底层网络）。
    - 共享底层：提取通用观测特征
    - 独立 head：让 FAIR/EFFICIENT/BALANCED 分别学习自己的动作价值
    - 解决共享 Q 网络导致角色内动作价值估计错误（如 EFFICIENT 偏向 SHARE）

    当 role 未指定时，默认使用 head 0（保持与旧 checkpoint 兼容）。
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int,
        noisy_std_init: float = 0.5,
        use_role_heads: bool = False,
        num_roles: int = 3,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.use_role_heads = use_role_heads
        self.num_roles = num_roles

        # 共享特征提取层
        self.shared = nn.Sequential(
            NoisyLinear(obs_dim, hidden_dim, noisy_std_init),
            nn.ReLU(),
            NoisyLinear(hidden_dim, hidden_dim, noisy_std_init),
            nn.ReLU(),
        )

        if use_role_heads:
            # 每个角色一个独立输出头
            self.heads = nn.ModuleList([
                NoisyLinear(hidden_dim, action_dim, noisy_std_init)
                for _ in range(num_roles)
            ])
        else:
            # 兼容旧模式：单一输出头
            self.heads = nn.ModuleList([
                NoisyLinear(hidden_dim, action_dim, noisy_std_init)
            ])

    def forward(self, obs: torch.Tensor, role: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            obs: (N, obs_dim)
            role: (N,) optional，每个样本的角色 ID（0/1/2）
        Returns:
            q: (N, action_dim)
        """
        features = self.shared(obs)  # (N, hidden_dim)
        N = features.shape[0]

        if role is None:
            # 未指定角色：使用第一个 head（兼容旧 checkpoint / 评估时无角色信息）
            return self.heads[0](features)

        q = torch.zeros(N, self.action_dim, device=features.device, dtype=features.dtype)
        for r in range(len(self.heads)):
            mask = role == r
            if mask.any():
                q[mask] = self.heads[r](features[mask])
        return q

    def reset_noise(self):
        for m in self.shared:
            if isinstance(m, NoisyLinear):
                m.reset_noise()
        for head in self.heads:
            for m in head.modules():
                if isinstance(m, NoisyLinear):
                    m.reset_noise()


class QMIXMixer(nn.Module):
    """QMIX Mixing Network：将 per-agent Q 值组合成 Q_total。

    Q_total = W2^T · ReLU(W1^T · Q_agents + b1) + b2
    其中 W1, W2 通过 hypernetwork 从 global state 生成，且非负。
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
        w1 = torch.abs(w1)  # 单调性约束：非负
        # F2-B 实验失败回退：移除 abs 导致 greedy RR 从 34.84% 崩塌到 4.10%
        # 原因：负权重让 credit assignment 混乱，greedy 时 Q_total 被噪声主导

        # b1: (B, embed_dim)
        b1 = self.hyper_b1(state)

        # W2: (B, embed_dim) → (B, embed_dim, 1)
        w2 = self.hyper_w2(state).view(B, self.embed_dim, 1)
        w2 = torch.abs(w2)  # 单调性约束：非负

        # b2: (B, 1)
        b2 = self.hyper_b2(state)

        # agent_qs: (B, 1, num_agents) × (B, num_agents, embed_dim) → (B, 1, embed_dim)
        hidden = torch.bmm(agent_qs.unsqueeze(1), w1) + b1.unsqueeze(1)  # (B, 1, embed_dim)
        hidden = F.relu(hidden)

        # (B, 1, embed_dim) × (B, embed_dim, 1) → (B, 1, 1)
        q_total = torch.bmm(hidden, w2) + b2.unsqueeze(1)  # (B, 1, 1)
        return q_total.squeeze(-1).squeeze(-1)  # (B,)


class MARLLayer:
    """
    QMIX-based MARL：共享 agent Q 网络 + mixing network。

    P1-1: EGT 角色分配 + Noisy DQN
    - 给每个 agent 分配 EGT 策略标签（FAIR/EFFICIENT/BALANCED）
    - 不同策略的 agent 有不同的任务偏置，从根本上避免策略坍缩
    - 偏置仅在动作选择时生效，不参与反向传播
    - NoisyLinear 提供可学习的探索噪声，greedy 时仍有探索

    任务偏置设计（基于设计文档 §1.4 策略语义）：
    - FAIR (λ=0.9)：公平救援，偏置 TREAT（救治优先）
    - EFFICIENT (λ=0.5)：高效协作，偏置 FIND（发现优先）
    - BALANCED (λ=0.7)：均衡，偏置 SHARE（资源协调）

    动作索引：action_idx = task * NUM_COMMS + comm
    - task: 0=FIND, 1=TREAT, 2=SHARE, 3=REFILL
    - 对同一 task 的所有 comm 变体施加相同偏置
    """

    # 任务索引常量（与 env_spec.TASK_NAMES 对应）
    TASK_FIND = 0
    TASK_TREAT = 1
    TASK_SHARE = 2
    TASK_REFILL = 3
    NUM_TASKS = 4     # 与 env_spec.NUM_TASKS 一致
    NUM_COMMS = 3     # 与 env_spec.NUM_COMMS 一致

    # 策略 → 任务偏置（正数表示偏好该任务）
    # 索引：[FIND, TREAT, SHARE, REFILL]
    STRATEGY_TASK_BIAS = {
        0: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),   # FAIR: 偏 TREAT
        1: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),   # EFFICIENT: 偏 FIND
        2: np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),   # BALANCED: 偏 SHARE
    }

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        config: Optional[MARLConfig] = None,
        state_dim: int = 0,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.cfg = config or MARLConfig()
        self.mask_mode = self.cfg.mask_mode or (
            "fdm" if self.cfg.use_functional_mask else "base"
        )
        if self.mask_mode not in MASK_MODES:
            raise ValueError(
                f"unknown mask_mode={self.mask_mode!r}; expected one of {MASK_MODES}"
            )
        self.cfg.mask_mode = self.mask_mode
        self.cfg.use_functional_mask = self.mask_mode in FUNCTIONAL_MASK_MODES
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.device = torch.device(device)
        self.train_seed = seed

        # G2: agent Q 网络（支持角色独立 head）
        self.q_net = QNetwork(
            obs_dim, action_dim, self.cfg.hidden_dim, self.cfg.noisy_std_init,
            use_role_heads=self.cfg.use_role_heads,
            num_roles=self.cfg.num_roles,
        ).to(self.device)
        self.target_q_net = QNetwork(
            obs_dim, action_dim, self.cfg.hidden_dim, self.cfg.noisy_std_init,
            use_role_heads=self.cfg.use_role_heads,
            num_roles=self.cfg.num_roles,
        ).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        for p in self.target_q_net.parameters():
            p.requires_grad = False
        # 噪声一致性：NoisyLinear 仅在 train() 下生效。行为选择始终使用 μ（eval），
        # 因此 target/online 网络在 TD 计算中也统一使用 eval()（见 compute_td_loss）。
        self.target_q_net.eval()

        # Mixing network（如果有 state_dim）
        self.mixer: Optional[QMIXMixer] = None
        self.target_mixer: Optional[QMIXMixer] = None
        if state_dim > 0:
            self.mixer = QMIXMixer(num_agents, state_dim, self.cfg.mix_embed_dim).to(self.device)
            self.target_mixer = QMIXMixer(num_agents, state_dim, self.cfg.mix_embed_dim).to(self.device)
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            for p in self.target_mixer.parameters():
                p.requires_grad = False

        # 优化器：agent net + mixer 一起优化
        params = list(self.q_net.parameters())
        if self.mixer is not None:
            params += list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(params, lr=self.cfg.learning_rate)

        # target 网络硬同步间隔
        self.target_update_interval = self.cfg.target_update_interval
        self._steps_since_target_update = 0

        self.eps = self.cfg.eps_start
        self.train_step = 0

        # EGT 角色分配：{agent_id: strategy_id}
        # 初始化为均匀分布，后续由 update_strategy_assignment 更新
        self.strategy_assignment: Dict[int, int] = {}
        self._init_strategy_assignment()

        # 预计算任务偏置向量（action_dim 维，对每个策略）
        self._task_bias_vectors = self._build_task_bias_vectors()
        # 预计算动作掩码（action_dim 维，对每个策略）
        self._action_masks = self._build_action_masks()
        # P3: 预计算 REFILL 动作索引（task_id=3 的所有 comm 变体）
        # action_idx = comm * NUM_TASKS + task_id, task_id=3 (REFILL)
        self._refill_action_indices = np.array(
            [comm * self.NUM_TASKS + self.TASK_REFILL for comm in range(self.NUM_COMMS)],
            dtype=np.int64,
        )
        # P3: 动态掩码阈值（从 config 暴露为属性，便于 select_actions 访问）
        self.dynamic_refill_threshold = self.cfg.dynamic_refill_threshold

    def _init_strategy_assignment(self):
        """均匀分配策略：确保每个策略都有 agent，避免策略坍缩。"""
        strategies = [0, 1, 2]  # FAIR, EFFICIENT, BALANCED
        for aid in range(self.num_agents):
            self.strategy_assignment[aid] = strategies[aid % len(strategies)]

    # 策略 → 允许的任务集合（动作掩码）
    # 每个角色有明确的任务分工，强制功能分化
    # FAIR: 救治优先 → TREAT + REFILL（救治+补给）
    # EFFICIENT: 发现优先 → FIND + SHARE（探索+协调）
    # BALANCED: 资源支持 → SHARE + REFILL（协调+补给）
    # B2 实验失败回退：让 BALANCED 也能 TREAT 导致公地悲剧
    #   - 多 agent 竞争同一伤员，后到者浪费 proximity 无 rescue reward
    #   - FAIR 学到"抢不过 BALANCED"转向 REFILL，TREAT 从 40% 崩塌到 0%
    #   - greedy 时所有角色 Q(REFILL) > Q(TREAT)，训练-评估严重不一致
    #   保持角色任务垄断，避免公地悲剧
    STRATEGY_ALLOWED_TASKS = {
        0: {1, 3},       # FAIR: TREAT, REFILL
        1: {0, 2},       # EFFICIENT: FIND, SHARE
        2: {2, 3},       # BALANCED: SHARE, REFILL
    }

    # base mask − SHARE：仅从策略掩码中删除 SHARE，其余（含动态 REFILL）不变
    STRATEGY_ALLOWED_TASKS_NOSHARE = {
        0: {1, 3},       # FAIR: TREAT, REFILL
        1: {0},          # EFFICIENT: FIND
        2: {3},          # BALANCED: REFILL
    }

    def _strategy_allowed_tasks(self) -> Dict[int, set]:
        if self.mask_mode == "base_noshare":
            return self.STRATEGY_ALLOWED_TASKS_NOSHARE
        return self.STRATEGY_ALLOWED_TASKS

    def _build_task_bias_vectors(self) -> Dict[int, np.ndarray]:
        """为每个策略构建 action_dim 维的偏置向量。

        动作索引布局（与环境一致）：
            action_idx = comm * NUM_TASKS + task
        即 task 是低位，comm 是高位。
        对同一 task 的所有 comm 变体施加相同偏置。
        """
        bias_vectors = {}
        for sid, task_bias in self.STRATEGY_TASK_BIAS.items():
            vec = np.zeros(self.action_dim, dtype=np.float32)
            for task_id in range(len(task_bias)):
                for comm in range(self.NUM_COMMS):
                    action_idx = comm * self.NUM_TASKS + task_id
                    if action_idx < self.action_dim:
                        vec[action_idx] = task_bias[task_id]
            bias_vectors[sid] = vec
        return bias_vectors

    def _build_action_masks(self) -> Dict[int, np.ndarray]:
        """为每个策略构建 action_dim 维的动作掩码。

        掩码：True 表示允许，False 表示禁止。
        动作索引布局（与环境一致）：
            action_idx = comm * NUM_TASKS + task
        即 task 是低位，comm 是高位。
        """
        masks = {}
        for sid, allowed_tasks in self._strategy_allowed_tasks().items():
            mask = np.zeros(self.action_dim, dtype=bool)
            for task_id in allowed_tasks:
                for comm in range(self.NUM_COMMS):
                    action_idx = comm * self.NUM_TASKS + task_id
                    if action_idx < self.action_dim:
                        mask[action_idx] = True
            masks[sid] = mask
        return masks

    def _build_functional_mask(self, obs: np.ndarray) -> np.ndarray:
        """方向 C3: 基于 agent 类型和资源状态的功能分化掩码。

        从 obs 提取 agent 类型和资源比例，动态计算掩码：
        - obs[2]: agent_type (DRONE=0.0, VEHICLE=0.5, PERSONNEL=1.0)
        - obs[3]: resources_total / capacity

        规则（来自 strict_treat 启发式基线，已验证 RR=56.48%）：
        - CAN_TREAT 且有资源 → {TREAT, FIND}
        - CAN_TREAT 且无资源 → {REFILL, FIND}
        - 无治疗能力（DRONE）→ {FIND}（C3: 禁止 SHARE，避免 DRONE 刷 SHARE 不探索）

        C3 修复：s43 崩溃根因是 DRONE 选 SHARE（Q 值高于 FIND），
        导致无 agent 发现伤员，整个救援系统瘫痪。
        """
        agent_type_code = float(obs[2])
        resource_ratio = float(obs[3])
        can_treat = agent_type_code >= 0.4  # VEHICLE(0.5) 或 PERSONNEL(1.0)
        has_resources = resource_ratio > 0.0

        mask = np.zeros(self.action_dim, dtype=bool)
        if self.mask_mode == "fdm_no_rescond":
            # 去掉资源条件：可治疗单位始终可选 TREAT/FIND/REFILL
            if can_treat:
                allowed_tasks = {self.TASK_FIND, self.TASK_TREAT, self.TASK_REFILL}
            else:
                allowed_tasks = {self.TASK_FIND}
        elif self.mask_mode == "fdm_no_type":
            # 去掉类型限制：所有单位按资源状态在 TREAT / REFILL 间切换
            if has_resources:
                allowed_tasks = {self.TASK_FIND, self.TASK_TREAT}
            else:
                allowed_tasks = {self.TASK_FIND, self.TASK_REFILL}
        elif can_treat:
            if has_resources:
                allowed_tasks = {self.TASK_TREAT, self.TASK_FIND}
            else:
                allowed_tasks = {self.TASK_REFILL, self.TASK_FIND}
        else:
            # C3: DRONE 只允许 FIND，禁止 SHARE（避免刷 SHARE 不探索）
            allowed_tasks = {self.TASK_FIND}

        for task_id in allowed_tasks:
            for comm in range(self.NUM_COMMS):
                action_idx = comm * self.NUM_TASKS + task_id
                if action_idx < self.action_dim:
                    mask[action_idx] = True
        return mask

    def _build_mask_tensor(self, obs_flat: torch.Tensor) -> torch.Tensor:
        """为一批扁平观测 (N, obs_dim) 构造动作掩码（bool, (N, action_dim)）。

        与 select_actions 的掩码逻辑逐条一致，用于 TD target 的动作选择。
        """
        device = obs_flat.device
        n = obs_flat.shape[0]
        tasks = torch.arange(self.action_dim, device=device) % self.NUM_TASKS  # (A,)
        mask = torch.zeros((n, self.action_dim), dtype=torch.bool, device=device)

        if self.mask_mode in FUNCTIONAL_MASK_MODES:
            can_treat = obs_flat[:, 2] >= 0.4
            has_res = obs_flat[:, 3] > 0.0
            find_t = tasks == self.TASK_FIND
            treat_t = tasks == self.TASK_TREAT
            refill_t = tasks == self.TASK_REFILL
            mask |= find_t.unsqueeze(0)  # 所有 agent 均可 FIND
            if self.mask_mode == "fdm_no_rescond":
                mask |= can_treat.unsqueeze(1) & (treat_t | refill_t).unsqueeze(0)
            elif self.mask_mode == "fdm_no_type":
                mask |= has_res.unsqueeze(1) & treat_t.unsqueeze(0)
                mask |= (~has_res).unsqueeze(1) & refill_t.unsqueeze(0)
            else:
                mask |= (can_treat & has_res).unsqueeze(1) & treat_t.unsqueeze(0)
                mask |= (can_treat & ~has_res).unsqueeze(1) & refill_t.unsqueeze(0)
        else:
            sids = torch.tensor(
                [self.strategy_assignment.get(a, 0) for a in range(self.num_agents)],
                dtype=torch.long, device=device,
            )
            row_sid = sids[torch.arange(n, device=device) % self.num_agents]
            for sid, allowed_tasks in self._strategy_allowed_tasks().items():
                tmask = torch.zeros(self.action_dim, dtype=torch.bool, device=device)
                for t in allowed_tasks:
                    tmask |= tasks == t
                mask |= (row_sid == sid).unsqueeze(1) & tmask.unsqueeze(0)
            if self.cfg.use_dynamic_mask and self.dynamic_refill_threshold > 0.0:
                low = obs_flat[:, 3] < self.dynamic_refill_threshold
                mask |= low.unsqueeze(1) & (tasks == self.TASK_REFILL).unsqueeze(0)
        return mask

    def update_strategy_assignment(self, strategy_dist: np.ndarray):
        """根据 EGT 策略分布更新 agent 角色分配。

        Args:
            strategy_dist: [p_F, p_E, p_B]，策略分布
        """
        # 固定角色分配模式：不更新，保持均匀分配
        # 防止 EGT 策略坍缩导致所有 agent 变成同一角色
        if self.cfg.fixed_role_assignment:
            return

        if strategy_dist is None or len(strategy_dist) != 3:
            return

        # 按策略分布比例分配 agent 数量
        n_per_strategy = [0, 0, 0]
        for sid in range(3):
            n_per_strategy[sid] = int(round(self.num_agents * strategy_dist[sid]))
        # 修正：确保总数 == num_agents
        total = sum(n_per_strategy)
        if total < self.num_agents:
            # 不足的补到概率最大的策略
            dominant = int(np.argmax(strategy_dist))
            n_per_strategy[dominant] += self.num_agents - total
        elif total > self.num_agents:
            # 超出的从概率最小的策略减
            while sum(n_per_strategy) > self.num_agents:
                minor = int(np.argmin(strategy_dist))
                if n_per_strategy[minor] > 0:
                    n_per_strategy[minor] -= 1
                else:
                    break

        # 分配策略（保证每个策略至少有 1 个 agent，除非该策略概率为 0）
        aid = 0
        for sid in range(3):
            count = max(1, n_per_strategy[sid]) if strategy_dist[sid] > 0.01 else n_per_strategy[sid]
            for _ in range(count):
                if aid < self.num_agents:
                    self.strategy_assignment[aid] = sid
                    aid += 1
        # 剩余 agent 分配到概率最大的策略
        dominant = int(np.argmax(strategy_dist))
        while aid < self.num_agents:
            self.strategy_assignment[aid] = dominant
            aid += 1

    def set_learning_rate(self, lr: float):
        """动态调整学习率（课程学习用）。"""
        self.cfg.learning_rate = lr
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    # ============== 动作选择 ==============

    def select_actions(
        self,
        obs_dict: Dict[int, np.ndarray],
        eps: Optional[float] = None,
        greedy: bool = False,
        use_noise: bool = True,
    ) -> Dict[int, int]:
        """
        ε-greedy + EGT 角色掩码/偏置 + Noisy DQN 动作选择。

        greedy=False（训练）：ε-greedy 探索 + 角色掩码/偏置
        greedy=True（评估）：纯 Q + 角色掩码/偏置（掩码仍生效，确保功能分化）
        use_noise=False（方向 C2）：评估时关闭 Noisy DQN 噪声重采样，避免 greedy 策略崩溃

        Returns:
            {agent_id: action_idx ∈ [0, action_dim)}
        """
        epsilon = 0.0 if greedy else (eps if eps is not None else self.eps)
        actions: Dict[int, int] = {}
        bias_scale = self.cfg.role_bias_scale
        use_mask = self.cfg.use_action_mask

        if greedy and use_noise:
            self.q_net.reset_noise()
            self.target_q_net.reset_noise()

        self.q_net.eval()
        with torch.no_grad():
            for aid, obs in obs_dict.items():
                if 0 <= aid < self.num_agents:
                    x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                    sid = self.strategy_assignment.get(aid, 0)
                    # G2: 根据角色选择对应 Q-head
                    role_t = torch.tensor([sid], device=self.device) if self.cfg.use_role_heads else None
                    q = self.q_net(x.unsqueeze(0), role=role_t).squeeze(0).cpu().numpy()  # (A,)

                    if use_mask:
                        if self.mask_mode in FUNCTIONAL_MASK_MODES:
                            # 方向 C: 功能分化掩码（基于 agent 类型和资源状态）
                            mask = self._build_functional_mask(obs)
                        else:
                            mask = self._action_masks[sid]
                            # P3: 动态掩码——资源低于阈值时允许所有角色 REFILL，避免死锁
                            # obs[3] = resources_total / capacity（见 _self_state）
                            if (self.cfg.use_dynamic_mask
                                    and self.dynamic_refill_threshold > 0.0
                                    and float(obs[3]) < self.dynamic_refill_threshold):
                                mask = mask.copy()
                                mask[self._refill_action_indices] = True
                        q_masked = np.where(mask, q, -np.inf)
                        if self.rng.random() < epsilon:
                            # 探索：从允许的动作中随机选
                            allowed = np.where(mask)[0]
                            actions[aid] = int(self.rng.choice(allowed))
                        else:
                            actions[aid] = int(np.argmax(q_masked))
                    else:
                        # 偏置模式：Q' = Q + bias * scale
                        q_biased = q + self._task_bias_vectors[sid] * bias_scale
                        if self.rng.random() < epsilon:
                            actions[aid] = int(self.rng.integers(0, self.action_dim))
                        else:
                            actions[aid] = int(np.argmax(q_biased))
        return actions

    @property
    def rng(self):
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(self.train_seed)
        return self._rng

    # ============== 学习 ==============

    def compute_td_loss(
        self,
        obs_batch: np.ndarray,        # (B, num_agents, obs_dim)
        actions_batch: np.ndarray,    # (B, num_agents)
        rewards_batch: np.ndarray,    # (B, num_agents) per-agent 个体奖励
        next_obs_batch: np.ndarray,   # (B, num_agents, obs_dim)
        dones_batch: np.ndarray,      # (B,)
        state_batch: Optional[np.ndarray] = None,       # (B, state_dim)
        next_state_batch: Optional[np.ndarray] = None,  # (B, state_dim)
        is_weights: Optional[np.ndarray] = None,        # (B,) PER 重要性采样权重
    ) -> tuple:
        """
        QMIX TD loss：用 mixing network 组合 per-agent Q 值，学团队 Q_total。

        如果没有 state（state_dim=0），退化为独立 DQN。

        P1-2: 支持 PER 重要性采样权重
        - is_weights: 每个样本的 IS 权重，用于修正优先级采样偏差
        - 返回 (loss, td_errors): scalar loss + per-sample TD error 数组

        Returns:
            (loss_value, td_errors_numpy)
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

        # G2: 构建角色 batch（每个 agent 的角色固定）
        if self.cfg.use_role_heads:
            role_array = np.array(
                [self.strategy_assignment.get(aid, 0) for aid in range(self.num_agents)],
                dtype=np.int64,
            )
            role_batch = np.tile(role_array, (B, 1))  # (B, num_agents)
            roles = torch.as_tensor(role_batch, dtype=torch.long, device=self.device).view(B * self.num_agents)
            next_roles = roles  # 同一 episode 内角色不变
        else:
            roles = None
            next_roles = None

        # === 计算 Q_total（当前） ===
        # 一致性修复：行为选择使用 μ（q_net.eval()），学习端也统一使用 eval()，
        # 避免 NoisyLinear 噪声仅在 TD 路径生效造成的行为-目标不一致。
        self.q_net.eval()
        self.target_q_net.eval()
        # agent Q 值：(B, num_agents, action_dim)
        q_all = self.q_net(obs.view(B * self.num_agents, -1), role=roles).view(B, self.num_agents, -1)
        # 取实际动作的 Q 值：(B, num_agents)
        q_taken = q_all.gather(2, actions.unsqueeze(-1)).squeeze(-1)

        if use_mixer:
            q_total = self.mixer(q_taken, states)  # (B,)
        else:
            q_total = q_taken.sum(dim=1)  # 退化：简单求和

        # === 计算 target Q_total ===
        with torch.no_grad():
            # Double DQN：选动作用 online net，估值用 target net
            q_next_online = self.q_net(next_obs.view(B * self.num_agents, -1), role=next_roles).view(B, self.num_agents, -1)
            if self.cfg.use_action_mask:
                # 修复：target 动作选择也必须遵守与行为相同的动作掩码
                next_mask = self._build_mask_tensor(
                    next_obs.view(B * self.num_agents, -1)
                ).view(B, self.num_agents, -1)
                q_next_online = q_next_online.masked_fill(~next_mask, float("-inf"))
            next_actions = q_next_online.argmax(dim=-1)  # (B, num_agents)
            q_next_all = self.target_q_net(next_obs.view(B * self.num_agents, -1), role=next_roles).view(B, self.num_agents, -1)
            q_next_taken = q_next_all.gather(2, next_actions.unsqueeze(-1)).squeeze(-1)

            if use_mixer:
                q_next_total = self.target_mixer(q_next_taken, next_states)  # (B,)
            else:
                q_next_total = q_next_taken.sum(dim=1)

            # 团队奖励 = per-agent 奖励之和
            team_reward = rewards.sum(dim=1)  # (B,)
            target = team_reward + self.cfg.gamma * (1 - dones) * q_next_total

        # P1-2: PER 重要性采样加权 loss
        td_errors = (q_total - target).detach()  # (B,)
        if is_weights is not None:
            weights = torch.as_tensor(is_weights, dtype=torch.float32, device=self.device)
            # 加权 MSE loss
            loss = (weights * (q_total - target) ** 2).mean()
        else:
            loss = F.mse_loss(q_total, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip)
        if self.mixer is not None:
            torch.nn.utils.clip_grad_norm_(self.mixer.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        # P1: 目标网络更新（软更新或硬同步）
        self._steps_since_target_update += 1
        if self.cfg.use_soft_update:
            # 软更新：每步都做 θ_target = τ·θ_online + (1-τ)·θ_target
            with torch.no_grad():
                for tp, op in zip(self.target_q_net.parameters(), self.q_net.parameters()):
                    tp.data.mul_(1 - self.cfg.tau).add_(op.data, alpha=self.cfg.tau)
                if self.mixer is not None:
                    for tp, op in zip(self.target_mixer.parameters(), self.mixer.parameters()):
                        tp.data.mul_(1 - self.cfg.tau).add_(op.data, alpha=self.cfg.tau)
        elif self._steps_since_target_update >= self.target_update_interval:
            # 硬同步（fallback）
            self.target_q_net.load_state_dict(self.q_net.state_dict())
            if self.mixer is not None:
                self.target_mixer.load_state_dict(self.mixer.state_dict())
            self._steps_since_target_update = 0

        # Noisy DQN：每步重置噪声（提供新的探索方向）
        self.q_net.reset_noise()
        self.target_q_net.reset_noise()

        # P2: 噪声强度衰减（sigma 逐步减小，训练后期更稳定）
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

    # ============== P2: 噪声衰减 ==============

    def _decay_noisy_std(self):
        """衰减 NoisyLinear 的 sigma，训练后期减少探索噪声。

        每步将 weight_sigma 和 bias_sigma 乘以 noisy_std_decay，
        但不低于 noisy_std_min / sqrt(in_features)（与 reset_parameters 的初始化公式一致）。
        """
        with torch.no_grad():
            for module in [self.q_net, self.target_q_net]:
                for m in module.modules():
                    if isinstance(m, NoisyLinear):
                        w_min = self.cfg.noisy_std_min / math.sqrt(m.in_features)
                        b_min = self.cfg.noisy_std_min / math.sqrt(m.out_features)
                        m.weight_sigma.data.mul_(self.cfg.noisy_std_decay).clamp_(min=w_min)
                        m.bias_sigma.data.mul_(self.cfg.noisy_std_decay).clamp_(min=b_min)

    # ============== 序列化 ==============

    def state_dict(self) -> Dict:
        sd = {
            "q_net": self.q_net.state_dict(),
            "target_q_net": self.target_q_net.state_dict(),
            "config": self.cfg.__dict__,
            "eps": self.eps,
            "train_step": self.train_step,
            "strategy_assignment": self.strategy_assignment,
        }
        if self.mixer is not None:
            sd["mixer"] = self.mixer.state_dict()
            sd["target_mixer"] = self.target_mixer.state_dict()
        return sd

    def load_state_dict(self, sd: Dict):
        q_net_sd = self._compat_q_net_state_dict(sd["q_net"])
        self.q_net.load_state_dict(q_net_sd)
        if "target_q_net" in sd:
            target_sd = self._compat_q_net_state_dict(sd["target_q_net"])
            self.target_q_net.load_state_dict(target_sd)
        else:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        if "mixer" in sd and self.mixer is not None:
            self.mixer.load_state_dict(sd["mixer"])
            self.target_mixer.load_state_dict(sd.get("target_mixer", sd["mixer"]))
        self.eps = sd.get("eps", self.eps)
        self.train_step = sd.get("train_step", 0)
        if "strategy_assignment" in sd:
            self.strategy_assignment = {int(k): int(v) for k, v in sd["strategy_assignment"].items()}

    def _compat_q_net_state_dict(self, q_sd: Dict) -> Dict:
        """兼容旧 checkpoint：单一 shared net → shared + N role heads。

        旧格式 key: net.0.*, net.2.*, net.4.*
        新格式 key: shared.0.*, shared.2.*, heads.{i}.*
        若检测到旧格式，把 net.0/net.2 复制到 shared，net.4 复制到 head。
        head 数量取决于当前 use_role_heads 配置。
        """
        if any(k.startswith("shared.") or k.startswith("heads.") for k in q_sd):
            # 新格式：如果 head 数量与当前配置不匹配，裁剪/扩展
            num_expected_heads = self.cfg.num_roles if self.cfg.use_role_heads else 1
            existing_heads = set()
            for k in q_sd:
                if k.startswith("heads."):
                    existing_heads.add(int(k.split(".")[1]))
            if len(existing_heads) == num_expected_heads:
                return q_sd  # 匹配，直接返回
            # 不匹配：提取 head 0 的参数，重建
            head0_params = {}
            other_sd = {}
            for k, v in q_sd.items():
                if k.startswith("heads.0."):
                    head0_params[k[len("heads.0."):]] = v
                elif k.startswith("shared."):
                    other_sd[k] = v
            new_sd = dict(other_sd)
            for role_id in range(num_expected_heads):
                for k, v in head0_params.items():
                    new_sd[f"heads.{role_id}.{k}"] = v
            return new_sd

        # 旧格式转换
        new_sd = {}
        head_params = {}
        for k, v in q_sd.items():
            if k.startswith("net.0."):
                new_sd["shared.0." + k[6:]] = v
            elif k.startswith("net.2."):
                new_sd["shared.2." + k[6:]] = v
            elif k.startswith("net.4."):
                head_params[k[6:]] = v  # 去掉 "net.4." 前缀
            else:
                new_sd[k] = v
        # 把单一输出层参数复制到 head（数量取决于配置）
        num_heads = self.cfg.num_roles if self.cfg.use_role_heads else 1
        for role_id in range(num_heads):
            for k, v in head_params.items():
                new_sd[f"heads.{role_id}.{k}"] = v
        return new_sd


__all__ = ["MARLConfig", "MARLLayer", "QNetwork", "QMIXMixer", "NoisyLinear"]
