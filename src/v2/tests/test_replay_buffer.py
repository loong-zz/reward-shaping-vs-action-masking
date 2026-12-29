"""tests for ReplayBuffer."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest

from v2.utils.replay_buffer import ReplayBuffer, Transition


@pytest.fixture
def buf():
    return ReplayBuffer(capacity=100, num_agents=3, obs_dim=5, action_dim=12)


def _mk_obs(seed=0):
    rng = np.random.default_rng(seed)
    return {0: rng.standard_normal(5).astype(np.float32),
            1: rng.standard_normal(5).astype(np.float32),
            2: rng.standard_normal(5).astype(np.float32)}


def _mk_actions(seed=0):
    rng = np.random.default_rng(seed + 100)
    return {0: int(rng.integers(0, 12)),
            1: int(rng.integers(0, 12)),
            2: int(rng.integers(0, 12))}


def test_buffer_starts_empty(buf):
    assert len(buf) == 0


def test_buffer_add_increases_size(buf):
    tr = Transition(obs=_mk_obs(), actions=_mk_actions(), reward=1.0,
                    next_obs=_mk_obs(seed=1), done=False)
    buf.add(tr)
    assert len(buf) == 1


def test_buffer_add_stores_correct_values(buf):
    obs = _mk_obs(seed=42)
    actions = _mk_actions(seed=42)
    tr = Transition(obs=obs, actions=actions, reward=5.0,
                    next_obs=_mk_obs(seed=43), done=True)
    buf.add(tr)
    sample = buf.sample(batch_size=1)
    np.testing.assert_allclose(sample["obs"][0, 0], obs[0])
    np.testing.assert_allclose(sample["obs"][0, 1], obs[1])
    np.testing.assert_allclose(sample["obs"][0, 2], obs[2])
    assert sample["actions"][0, 0] == actions[0]
    assert sample["rewards"][0, 0] == 5.0
    assert sample["dones"][0] == 1.0


def test_buffer_circular_overwrite(buf):
    """超出 capacity 时应覆盖最早的。"""
    for i in range(150):  # capacity=100
        tr = Transition(
            obs=_mk_obs(seed=i),
            actions=_mk_actions(seed=i),
            reward=float(i),
            next_obs=_mk_obs(seed=i + 1),
            done=False,
        )
        buf.add(tr)
    assert len(buf) == 100


def test_buffer_sample_returns_correct_shape(buf):
    for i in range(20):
        buf.add(Transition(
            obs=_mk_obs(seed=i), actions=_mk_actions(seed=i),
            reward=1.0, next_obs=_mk_obs(seed=i + 1), done=False,
        ))
    s = buf.sample(batch_size=8)
    assert s["obs"].shape == (8, 3, 5)
    assert s["actions"].shape == (8, 3)
    assert s["rewards"].shape == (8, 3)
    assert s["next_obs"].shape == (8, 3, 5)
    assert s["dones"].shape == (8,)
    assert s["agent_mask"].shape == (8, 3)


def test_buffer_sample_too_large_raises(buf):
    buf.add(Transition(_mk_obs(), _mk_actions(), 1.0, _mk_obs(seed=1), False))
    with pytest.raises(ValueError):
        buf.sample(batch_size=10)


def test_buffer_handles_partial_agents(buf):
    """只有部分 agent 存活时，mask 应为 0。"""
    obs_partial = {0: np.ones(5, dtype=np.float32)}   # agent 1, 2 死亡
    actions_partial = {0: 3}
    tr = Transition(obs=obs_partial, actions=actions_partial,
                    reward=2.0, next_obs=obs_partial, done=False)
    buf.add(tr)
    s = buf.sample(batch_size=1)
    assert s["agent_mask"][0, 0] == 1.0
    assert s["agent_mask"][0, 1] == 0.0
    assert s["agent_mask"][0, 2] == 0.0
    np.testing.assert_allclose(s["obs"][0, 0], np.ones(5, dtype=np.float32))
    np.testing.assert_allclose(s["obs"][0, 1], np.zeros(5, dtype=np.float32))


def test_buffer_rewards_clipping_safe(buf):
    """rewards 大值不应 NaN。"""
    for i in range(10):
        buf.add(Transition(
            obs=_mk_obs(seed=i), actions=_mk_actions(seed=i),
            reward=1e6, next_obs=_mk_obs(seed=i+1), done=False,
        ))
    s = buf.sample(batch_size=5)
    assert not np.isnan(s["rewards"]).any()
    assert np.all(s["rewards"] <= 1e6 + 1)