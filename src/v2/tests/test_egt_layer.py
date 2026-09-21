"""tests package for EGT v2."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest

from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.utils.env_spec import STRATEGY_LAMBDA, NUM_STRATEGIES


def test_default_distribution_uniform():
    egt = EGTLayer()
    sig = egt.get_signal()
    assert sig.shape == (NUM_STRATEGIES,)
    assert np.allclose(sig, [1/3, 1/3, 1/3])


def test_default_lambda_is_anchor():
    egt = EGTLayer()
    assert egt.get_lambda() == 0.5


def test_reset_clears_state():
    egt = EGTLayer()
    egt.update({0: 100.0, 1: 0.0})
    egt.reset()
    assert np.allclose(egt.get_signal(), [1/3, 1/3, 1/3])
    assert egt.get_lambda() == 0.5


def test_update_increases_higher_fitness_strategy():
    """策略 E 拿到更高奖励时，p_E 应该上升。"""
    egt = EGTLayer()
    # agent 0 走 EFFICIENT (idx=1)，拿到很高奖励；agent 1 走 FAIR (idx=0)，拿到 0
    egt.update(
        agent_rewards={0: 5.0, 1: 0.0},
        strategy_assign={0: 1, 1: 0},
    )
    p = egt.get_signal()
    assert p[1] > 1/3
    assert p.sum() == pytest.approx(1.0)


def test_update_lambda_changes_smoothly():
    """λ 应随 EMA 平滑变化，单步不会突变。"""
    cfg = EGTConfig(ema_alpha=0.5, lambda_anchor_blend=0.0)
    egt = EGTLayer(cfg)
    egt.update(
        agent_rewards={0: 10.0, 1: 0.0, 2: 0.0},
        strategy_assign={0: 1, 1: 0, 2: 2},   # 全押 EFFICIENT
    )
    lam = egt.get_lambda()
    assert 0.0 < lam < 1.0


def test_lambda_anchor_blend_pulls_to_anchor():
    cfg = EGTConfig(ema_alpha=1.0, lambda_anchor_blend=1.0)
    egt = EGTLayer(cfg)
    egt.update({0: 1.0})
    # 100% 受 anchor 影响
    assert egt.get_lambda() == pytest.approx(0.5, abs=1e-5)


def test_distribution_sums_to_one():
    egt = EGTLayer()
    for _ in range(5):
        egt.update({0: 1.0, 1: -0.5, 2: 2.0, 3: 0.0})
    p = egt.get_signal()
    assert p.sum() == pytest.approx(1.0)
    assert (p >= 0).all()


def test_dominant_strategy_returns_int():
    egt = EGTLayer()
    egt.update(
        agent_rewards={0: 10.0, 1: 0.0, 2: 0.0},
        strategy_assign={0: 0, 1: 1, 2: 2},
    )
    dom = egt.get_dominant_strategy()
    assert isinstance(dom, int)
    assert 0 <= dom < NUM_STRATEGIES


def test_empty_rewards_no_update():
    egt = EGTLayer()
    egt.update({})
    p = egt.get_signal()
    assert np.allclose(p, [1/3, 1/3, 1/3])


def test_negative_fitness_handled():
    """全负奖励不应导致 NaN。"""
    egt = EGTLayer()
    egt.update({0: -5.0, 1: -10.0, 2: -1.0})
    p = egt.get_signal()
    assert not np.isnan(p).any()
    assert p.sum() == pytest.approx(1.0)


def test_zero_rewards_keep_distribution():
    """全零 fitness 时分布保持不变。"""
    egt = EGTLayer()
    before = egt.get_signal().copy()
    egt.update({0: 0.0, 1: 0.0, 2: 0.0})
    after = egt.get_signal()
    assert np.allclose(before, after)


def test_state_dict_round_trip_compatible():
    """get_state_dict 返回可 JSON 序列化的对象。"""
    import json
    egt = EGTLayer()
    egt.update({0: 1.0})
    s = egt.get_state_dict()
    json.dumps(s)   # 不抛异常即通过


def test_compatible_with_strategy_lambda_dict():
    """STRATEGY_LAMBDA 应含全部 EGT_STRATEGIES。"""
    from v2.utils.env_spec import EGT_STRATEGIES
    for s in EGT_STRATEGIES:
        assert s in STRATEGY_LAMBDA