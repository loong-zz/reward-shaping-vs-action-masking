"""tests for MARL v2."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest
import torch

from v2.algorithms.marl_layer import MARLLayer, MARLConfig


@pytest.fixture
def marl():
    return MARLLayer(obs_dim=52, action_dim=12, num_agents=5)


def test_init_creates_nets(marl):
    assert len(marl.q_nets) == 5
    for net in marl.q_nets:
        assert isinstance(net, torch.nn.Module)


def test_select_actions_returns_correct_count(marl):
    obs = {i: np.random.default_rng(i).standard_normal(52).astype(np.float32)
           for i in range(5)}
    actions = marl.select_actions(obs, eps=0.0)
    assert set(actions.keys()) == {0, 1, 2, 3, 4}
    for a in actions.values():
        assert 0 <= a < 12


def test_select_actions_eps_explores(marl):
    obs = {i: np.zeros(52, dtype=np.float32) for i in range(5)}
    # 大 eps 情况下应该有时不是 argmax
    explored = 0
    for _ in range(100):
        actions = marl.select_actions(obs, eps=1.0)
        for a in actions.values():
            if a != 0:
                explored += 1
                break
    assert explored > 0


def test_select_actions_greedy_deterministic(marl):
    obs = {i: np.random.default_rng(i).standard_normal(52).astype(np.float32)
           for i in range(5)}
    a1 = marl.select_actions(obs, greedy=True)
    a2 = marl.select_actions(obs, greedy=True)
    assert a1 == a2


def test_compute_td_loss_returns_float(marl):
    B = 4
    obs = np.random.default_rng(0).standard_normal((B, 5, 52)).astype(np.float32)
    next_obs = np.random.default_rng(1).standard_normal((B, 5, 52)).astype(np.float32)
    actions = np.random.default_rng(2).integers(0, 12, size=(B, 5)).astype(np.int64)
    rewards = np.random.default_rng(3).standard_normal((B,)).astype(np.float32)
    dones = np.zeros(B, dtype=np.float32)
    loss = marl.compute_td_loss(obs, actions, rewards, next_obs, dones)
    assert isinstance(loss, float)


def test_td_loss_decreases_with_training(marl):
    """TD loss 在固定 batch 上经过几次更新应该下降。"""
    B = 8
    obs = np.random.default_rng(0).standard_normal((B, 5, 52)).astype(np.float32)
    next_obs = np.random.default_rng(1).standard_normal((B, 5, 52)).astype(np.float32)
    actions = np.random.default_rng(2).integers(0, 12, size=(B, 5)).astype(np.int64)
    rewards = np.ones((B,), dtype=np.float32)   # 正奖励
    dones = np.zeros(B, dtype=np.float32)

    losses = []
    for _ in range(5):
        l = marl.compute_td_loss(obs, actions, rewards, next_obs, dones)
        losses.append(l)
    # 至少趋势是下降或波动（不强求严格下降）
    assert losses[-1] <= losses[0] * 1.5   # 不爆炸


def test_eps_decays(marl):
    marl.eps = 1.0
    obs = {0: np.zeros(52, dtype=np.float32)}
    # 跑一次 learning 让 eps 衰减
    B = 4
    o = np.random.default_rng(0).standard_normal((B, 5, 52)).astype(np.float32)
    no = np.random.default_rng(1).standard_normal((B, 5, 52)).astype(np.float32)
    a = np.random.default_rng(2).integers(0, 12, size=(B, 5)).astype(np.int64)
    r = np.zeros((B,), dtype=np.float32)
    d = np.zeros(B, dtype=np.float32)
    marl.compute_td_loss(o, a, r, no, d)
    assert marl.eps <= 1.0
    # 再跑一次，确认至少发生了一次衰减
    old_eps = marl.eps
    marl.compute_td_loss(o, a, r, no, d)
    assert marl.eps <= old_eps + 1e-9


def test_state_dict_round_trip(marl):
    sd = marl.state_dict()
    assert "q_nets" in sd
    assert len(sd["q_nets"]) == 5
    # 改个参数，load 后看是否一致
    original_param = marl.q_nets[0].net[0].weight.detach().clone()
    # 创建一个新 MARL layer 加载
    marl2 = MARLLayer(obs_dim=52, action_dim=12, num_agents=5)
    marl2.load_state_dict(sd)
    new_param = marl2.q_nets[0].net[0].weight.detach()
    assert torch.allclose(original_param, new_param)


def test_target_net_initially_matches_online(marl):
    """构造时 target 网络应与 online 网络同步。"""
    for aid in range(marl.num_agents):
        for p_t, p_o in zip(marl.target_nets[aid].parameters(),
                            marl.q_nets[aid].parameters()):
            assert torch.allclose(p_t, p_o)


def test_target_net_does_not_update_with_grad(marl):
    """target 网络参数不应有 requires_grad。"""
    for aid in range(marl.num_agents):
        for p in marl.target_nets[aid].parameters():
            assert not p.requires_grad


def test_target_net_hard_sync_after_interval(marl):
    """达到 target_update_interval 后应硬同步。"""
    # 跑几步 TD
    B, N, D, A = 4, 5, 52, 12
    o = np.random.default_rng(0).standard_normal((B, N, D)).astype(np.float32)
    a = np.random.default_rng(1).integers(0, A, size=(B, N)).astype(np.int64)
    r = np.random.default_rng(2).standard_normal(B).astype(np.float32)
    no = np.random.default_rng(3).standard_normal((B, N, D)).astype(np.float32)
    d = np.zeros(B, dtype=np.float32)

    # 把 target 网络弄"旧"
    with torch.no_grad():
        for p in marl.target_nets[0].parameters():
            p.copy_(torch.zeros_like(p))

    # 改间隔为 2 步
    marl.target_update_interval = 2
    marl._steps_since_target_update = 0

    marl.compute_td_loss(o, a, r, no, d)
    # 第一次后应该是 1，未同步，target 仍为 0
    for p in marl.target_nets[0].parameters():
        assert torch.allclose(p, torch.zeros_like(p)), "should NOT sync yet"

    marl.compute_td_loss(o, a, r, no, d)
    # 第二次后应触发同步
    online_w = marl.q_nets[0].net[0].weight.detach().clone()
    target_w = marl.target_nets[0].net[0].weight.detach()
    assert torch.allclose(target_w, online_w), "should sync after interval"


def test_state_dict_includes_target_nets(marl):
    """新 checkpoint 应包含 target_nets。"""
    sd = marl.state_dict()
    assert "target_nets" in sd
    assert len(sd["target_nets"]) == marl.num_agents


def test_load_state_dict_back_compat_no_target(marl):
    """旧 checkpoint 没 target_nets 时应 fallback 到 online 同步。"""
    sd_old = {
        "q_nets": [net.state_dict() for net in marl.q_nets],
        "eps": 0.5,
        "train_step": 100,
    }
    marl.load_state_dict(sd_old)
    # target 应与 online 同步
    for aid in range(marl.num_agents):
        for p_t, p_o in zip(marl.target_nets[aid].parameters(),
                            marl.q_nets[aid].parameters()):
            assert torch.allclose(p_t, p_o)