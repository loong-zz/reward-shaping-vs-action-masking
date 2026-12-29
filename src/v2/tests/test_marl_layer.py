"""tests for MARL v2 (current single-Q-network API + mask/TD-target regressions)."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest
import torch

from v2.algorithms.marl_layer import MARLLayer, MARLConfig

OBS_DIM = 58
ACTION_DIM = 12


def make_marl(**overrides):
    cfg = MARLConfig(
        hidden_dim=16,
        use_functional_mask=True,
        use_action_mask=True,
        use_dynamic_mask=True,
        dynamic_refill_threshold=0.2,
        fixed_role_assignment=True,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=100,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return MARLLayer(
        obs_dim=OBS_DIM, action_dim=ACTION_DIM, num_agents=5,
        config=cfg, state_dim=0, seed=42,
    )


@pytest.fixture
def marl():
    return make_marl()


def _obs_dict(n=5, seed=0):
    return {i: np.random.default_rng(seed + i).standard_normal(OBS_DIM).astype(np.float32)
            for i in range(n)}


def test_init_creates_online_and_target_nets(marl):
    assert isinstance(marl.q_net, torch.nn.Module)
    assert isinstance(marl.target_q_net, torch.nn.Module)
    for p in marl.target_q_net.parameters():
        assert not p.requires_grad


def test_select_actions_returns_correct_count(marl):
    actions = marl.select_actions(_obs_dict(), eps=0.0)
    assert set(actions.keys()) == {0, 1, 2, 3, 4}
    for a in actions.values():
        assert 0 <= a < ACTION_DIM


def test_select_actions_eps_explores(marl):
    obs = {i: np.zeros(OBS_DIM, dtype=np.float32) for i in range(5)}
    seen = set()
    for _ in range(200):
        actions = marl.select_actions(obs, eps=1.0)
        seen.update(actions.values())
    assert len(seen) > 1


def test_select_actions_greedy_deterministic(marl):
    obs = _obs_dict()
    a1 = marl.select_actions(obs, greedy=True)
    a2 = marl.select_actions(obs, greedy=True)
    assert a1 == a2


def test_compute_td_loss_returns_loss_and_td_errors(marl):
    B, N = 4, 5
    obs = np.random.default_rng(0).standard_normal((B, N, OBS_DIM)).astype(np.float32)
    next_obs = np.random.default_rng(1).standard_normal((B, N, OBS_DIM)).astype(np.float32)
    actions = np.random.default_rng(2).integers(0, ACTION_DIM, size=(B, N)).astype(np.int64)
    rewards = np.random.default_rng(3).standard_normal((B, N)).astype(np.float32)
    dones = np.zeros(B, dtype=np.float32)
    loss, td_errors = marl.compute_td_loss(obs, actions, rewards, next_obs, dones)
    assert isinstance(loss, float) and np.isfinite(loss)
    assert td_errors.shape == (B,)
    # 学习路径统一使用 eval()，NoisyLinear 噪声在行为与目标中保持一致关闭
    assert not marl.q_net.training
    assert not marl.target_q_net.training


def test_state_dict_round_trip(marl):
    sd = marl.state_dict()
    assert "q_net" in sd and "target_q_net" in sd
    original = marl.q_net.state_dict()["shared.0.weight_mu"].detach().clone()
    marl2 = make_marl()
    marl2.load_state_dict(sd)
    loaded = marl2.q_net.state_dict()["shared.0.weight_mu"].detach()
    assert torch.allclose(original, loaded)
    assert marl2.cfg.use_functional_mask is True


def test_mask_tensor_matches_functional_mask(marl):
    """_build_mask_tensor 必须与 select_actions 的 FDM 允许集合一致。"""
    rows = []
    # (agent_type_code, resource_ratio)
    combos = [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5), (1.0, 0.0), (1.0, 0.5)]
    for t, r in combos:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[2], obs[3] = t, r
        rows.append(obs)
    flat = torch.as_tensor(np.stack(rows))
    masks = marl._build_mask_tensor(flat).numpy()
    tasks = np.arange(ACTION_DIM) % 4
    for i, (t, r) in enumerate(combos):
        can_treat = t >= 0.4
        has_res = r > 0.0
        allowed = {0}  # FIND always allowed
        if can_treat and has_res:
            allowed.add(1)  # TREAT
        if can_treat and not has_res:
            allowed.add(3)  # REFILL
        expected = np.isin(tasks, list(allowed))
        assert np.array_equal(masks[i], expected), (t, r, masks[i], expected)


def test_mask_tensor_matches_base_strategy_mask_with_dynamic_refill():
    marl = make_marl(use_functional_mask=False)
    tasks = np.arange(ACTION_DIM) % 4
    obs_low = np.zeros(OBS_DIM, dtype=np.float32)
    obs_low[3] = 0.1  # below dynamic REFILL threshold 0.2
    obs_high = np.zeros(OBS_DIM, dtype=np.float32)
    obs_high[3] = 0.5
    # 行索引 i 对应 agent i % num_agents；每个 agent 放 low/high 两行
    rows = []
    for _aid in range(marl.num_agents):
        rows.extend([obs_low, obs_high])
    # 重新排列，使行 i % num_agents 对应同一 agent：逐 agent 各放两行不行，
    # 改为 num_agents 行 low 后接 num_agents 行 high，保证 row % N 对齐。
    flat = torch.as_tensor(np.stack(
        [obs_low] * marl.num_agents + [obs_high] * marl.num_agents
    ))
    masks = marl._build_mask_tensor(flat).numpy()
    for aid in range(marl.num_agents):
        sid = marl.strategy_assignment[aid]
        base_tasks = set(marl.STRATEGY_ALLOWED_TASKS[sid])
        expected_high = np.isin(tasks, list(base_tasks))
        expected_low = np.isin(tasks, list(base_tasks | {3}))
        assert np.array_equal(masks[aid], expected_low)
        assert np.array_equal(masks[marl.num_agents + aid], expected_high)


def test_mask_tensor_matches_base_noshare_and_state_dict_records_mode():
    marl = make_marl(use_functional_mask=False, mask_mode="base_noshare")
    tasks = np.arange(ACTION_DIM) % 4
    obs_low = np.zeros(OBS_DIM, dtype=np.float32)
    obs_low[3] = 0.1
    obs_high = np.zeros(OBS_DIM, dtype=np.float32)
    obs_high[3] = 0.5
    flat = torch.as_tensor(np.stack(
        [obs_low] * marl.num_agents + [obs_high] * marl.num_agents
    ))
    masks = marl._build_mask_tensor(flat).numpy()
    allowed_by_sid = {0: {1, 3}, 1: {0}, 2: {3}}
    for aid in range(marl.num_agents):
        sid = marl.strategy_assignment[aid]
        assert 2 not in allowed_by_sid[sid]
        expected_high = np.isin(tasks, list(allowed_by_sid[sid]))
        expected_low = np.isin(tasks, list(allowed_by_sid[sid] | {3}))
        assert np.array_equal(masks[aid], expected_low)
        assert np.array_equal(masks[marl.num_agents + aid], expected_high)
    assert marl._build_action_masks()[1].reshape(-1, 4)[:, 2].sum() == 0
    assert marl.state_dict()["config"]["mask_mode"] == "base_noshare"


@pytest.mark.parametrize("mode", ["fdm_no_rescond", "fdm_no_type"])
def test_mask_tensor_matches_fdm_component_ablations(mode):
    marl = make_marl(mask_mode=mode)
    combos = [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5), (1.0, 0.0), (1.0, 0.5)]
    rows = []
    for t, r in combos:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[2], obs[3] = t, r
        rows.append(obs)
    masks = marl._build_mask_tensor(torch.as_tensor(np.stack(rows))).numpy()
    tasks = np.arange(ACTION_DIM) % 4
    for i, (t, r) in enumerate(combos):
        can_treat = t >= 0.4
        has_res = r > 0.0
        if mode == "fdm_no_rescond":
            allowed = {0, 1, 3} if can_treat else {0}
        else:
            allowed = {0, 1} if has_res else {0, 3}
        expected = np.isin(tasks, list(allowed))
        assert np.array_equal(masks[i], expected), (mode, t, r, masks[i], expected)
        assert not expected[tasks == 2].any()


def test_compute_td_loss_masks_target_actions():
    """TD target 的 argmax 必须在允许动作内，而不是全 12 动作取最大。"""
    marl = make_marl()
    marl.num_agents = 2
    marl.strategy_assignment = {0: 0, 1: 1}
    marl._action_masks = marl._build_action_masks()
    # 构造允许集合只包含 action=1 的掩码
    marl._build_mask_tensor = lambda obs_flat: (
        torch.arange(ACTION_DIM, device=obs_flat.device) == 1
    ).expand(obs_flat.shape[0], -1)

    def fake_forward(x, role=None):
        base = torch.zeros((x.shape[0], ACTION_DIM), dtype=torch.float32)
        base[:, 0] = 100.0   # 未掩码时会 argmax 到 action 0
        base[:, 1] = 1.0     # 掩码后唯一允许的 action
        # 挂一个真实参数的零梯度路径，使 loss.backward() 可执行
        offset = next(marl.q_net.parameters()).sum() * 0.0
        return base + offset

    marl.q_net.forward = fake_forward
    marl.target_q_net.forward = fake_forward
    marl.cfg.gamma = 0.5

    B, N = 2, 2
    obs = np.zeros((B, N, OBS_DIM), dtype=np.float32)
    next_obs = np.zeros((B, N, OBS_DIM), dtype=np.float32)
    actions = np.ones((B, N), dtype=np.int64)
    rewards = np.zeros((B, N), dtype=np.float32)
    dones = np.zeros(B, dtype=np.float32)

    loss, td_errors = marl.compute_td_loss(obs, actions, rewards, next_obs, dones)
    # q_total=2, target=0.5*(1+1)=1 -> td_error=1, loss=1
    assert np.allclose(td_errors, 1.0, atol=1e-4)
    assert loss == pytest.approx(1.0, abs=1e-4)
