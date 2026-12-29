"""Regression tests for audit fixes: seeding, EGT reset order, SHARE stats."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import torch

from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.environments.disaster_sim import DisasterSim
from v2.experiments.train import resolve_curriculum, set_seed
from v2.utils.config import TrainingConfig
from v2.utils.episode_utils import reset_episode
from v2.utils.replay_buffer import ReplayBuffer, Transition


def test_set_seed_reproduces_network_init_and_replay_sampling():
    set_seed(123)
    marl_a = MARLLayer(obs_dim=58, action_dim=12, num_agents=3,
                       config=MARLConfig(hidden_dim=16), state_dim=0, seed=123)
    buf_a = ReplayBuffer(capacity=10, num_agents=2, obs_dim=4, action_dim=12, seed=123)
    obs = {i: np.zeros(4, dtype=np.float32) for i in range(2)}
    acts = {0: 1, 1: 2}
    for i in range(5):
        buf_a.add(Transition(obs=obs, actions=acts, reward=float(i),
                             next_obs=obs, done=False))
    sample_a = buf_a.sample(3)

    set_seed(123)
    marl_b = MARLLayer(obs_dim=58, action_dim=12, num_agents=3,
                       config=MARLConfig(hidden_dim=16), state_dim=0, seed=123)
    buf_b = ReplayBuffer(capacity=10, num_agents=2, obs_dim=4, action_dim=12, seed=123)
    for i in range(5):
        buf_b.add(Transition(obs=obs, actions=acts, reward=float(i),
                             next_obs=obs, done=False))
    sample_b = buf_b.sample(3)

    for (k, pa), (_, pb) in zip(marl_a.q_net.state_dict().items(),
                                marl_b.q_net.state_dict().items()):
        assert torch.allclose(pa, pb), k
    assert np.array_equal(sample_a["indices"], sample_b["indices"])
    assert np.allclose(sample_a["rewards"], sample_b["rewards"])


def test_same_seed_different_mask_shares_initial_weights():
    """同 run seed 的 FDM on/off 在阶段起点必须共享初始网络权重。"""
    set_seed(42)
    marl_on = MARLLayer(obs_dim=58, action_dim=12, num_agents=15,
                        config=MARLConfig(hidden_dim=64, use_functional_mask=True),
                        state_dim=12, seed=42)
    set_seed(42)
    marl_off = MARLLayer(obs_dim=58, action_dim=12, num_agents=15,
                         config=MARLConfig(hidden_dim=64, use_functional_mask=False),
                         state_dim=12, seed=42)
    for (k, pa), (_, pb) in zip(marl_on.q_net.state_dict().items(),
                                marl_off.q_net.state_dict().items()):
        assert torch.allclose(pa, pb), k
    for (k, pa), (_, pb) in zip(marl_on.mixer.state_dict().items(),
                                marl_off.mixer.state_dict().items()):
        assert torch.allclose(pa, pb), k


def test_final_phase_only_curriculum_uses_last_phase_for_all_episodes():
    cfg = TrainingConfig(num_episodes=200)
    full = resolve_curriculum(cfg, final_phase_only=False)
    only = resolve_curriculum(cfg, final_phase_only=True)
    assert len(full) == 3 and len(only) == 1
    assert only[0]["end_episode"] == 200
    for key in ("num_agents", "num_casualties", "lr_mult", "eps_start", "eps_end", "lambda_anchor"):
        assert only[0][key] == full[-1][key]


def test_reset_episode_resets_egt_before_first_observation():
    egt = EGTLayer(EGTConfig(lambda_anchor=0.75))
    env = DisasterSim(seed=7, map_size=(10, 10), num_agents=2,
                      num_casualties=3, num_depots=1, max_steps=20)
    env.egt_signal_fn = egt.get_signal
    env.egt_lambda_fn = egt.get_lambda
    # 模拟上一集演化后的状态
    egt.p = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    egt.lambda_history = [0.6]

    obs_dict, _ = reset_episode(env, egt)
    first = obs_dict[0]
    # layout: self 5 + casualty 21 + agents 15 + depots 12 = 53; egt 53:56; time 56:58
    np.testing.assert_allclose(first[53:56], np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32), atol=1e-5)
    assert abs(float(first[57]) - 0.75) < 1e-5


def test_share_statistics_track_unnecessary_shares_and_reward():
    env = DisasterSim(seed=1, map_size=(10, 10), num_agents=2,
                      num_casualties=1, num_depots=1, max_steps=5,
                      fix_share_reward=False)
    env.reset()
    a0, a1 = env.agents[0], env.agents[1]
    # 让两个 agent 相邻、持有同一种资源且都已有该资源（recipient_needs=False）
    a0.position = (2, 2)
    a1.position = (2, 3)
    a0.inventory = {"medkit": 3}
    a1.inventory = {"medkit": 1}
    a0.capacity = 10
    a1.capacity = 10
    # task_id=2 (SHARE), comm=2 (SILENT)
    actions = {0: 2 * 4 + 2, 1: 2 * 4 + 2}
    env.step(actions)
    assert env.statistics["total_shares"] >= 1
    assert env.statistics["total_unnecessary_shares"] >= 1
    assert env.statistics["total_share_reward"] > 0.0

    env2 = DisasterSim(seed=1, map_size=(10, 10), num_agents=2,
                       num_casualties=1, num_depots=1, max_steps=5,
                       fix_share_reward=True)
    env2.reset()
    b0, b1 = env2.agents[0], env2.agents[1]
    b0.position = (2, 2)
    b1.position = (2, 3)
    b0.inventory = {"medkit": 3}
    b1.inventory = {"medkit": 1}
    b0.capacity = 10
    b1.capacity = 10
    env2.step(actions)
    assert env2.statistics["total_shares"] >= 1
    assert env2.statistics["total_unnecessary_shares"] >= 1
    assert env2.statistics["total_share_reward"] == 0.0
