"""
Unit tests for utils.padding
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest

from v2.utils.padding import nearest_k_pad, nearest_k_pad_flat


def test_basic_three_candidates_k2():
    self_pos = np.array([0.0, 0.0])
    # dist: A=1, B=5, C=3 -> 取 A 和 C
    cands = [
        (np.array([1.0, 2.0]), np.array([1.0, 0.0])),       # A 距离 1
        (np.array([3.0, 4.0]), np.array([5.0, 0.0])),       # B 距离 5
        (np.array([5.0, 6.0]), np.array([3.0, 0.0])),       # C 距离 3
    ]
    out = nearest_k_pad(cands, self_pos, k_max=2, feature_dim=2)
    assert out.shape == (2, 3)   # feature_dim + mask
    # 第 0 行：距离最近的是 A
    assert np.allclose(out[0, :2], [1.0, 2.0])
    assert out[0, 2] == 1.0
    # 第 1 行：C
    assert np.allclose(out[1, :2], [5.0, 6.0])
    assert out[1, 2] == 1.0


def test_k_larger_than_n_pads_with_zero():
    self_pos = np.array([0.0, 0.0])
    cands = [(np.array([1.0, 1.0]), np.array([0.0, 1.0]))]
    out = nearest_k_pad(cands, self_pos, k_max=3, feature_dim=2)
    assert out.shape == (3, 3)
    assert out[0, 2] == 1.0       # mask
    assert out[1, 2] == 0.0       # mask=0 占位
    assert out[2, 2] == 0.0


def test_k0_returns_empty():
    out = nearest_k_pad([], np.zeros(2), k_max=0, feature_dim=2)
    assert out.shape == (0, 3)


def test_order_is_by_distance_asc():
    self_pos = np.array([0.0, 0.0])
    cands = [
        (np.array([10.0]), np.array([10.0, 0.0])),     # 远
        (np.array([1.0]), np.array([1.0, 0.0])),        # 近
        (np.array([5.0]), np.array([5.0, 0.0])),        # 中
    ]
    out = nearest_k_pad(cands, self_pos, k_max=3, feature_dim=1)
    # 应按 1, 5, 10
    assert out[0, 0] == 1.0
    assert out[1, 0] == 5.0
    assert out[2, 0] == 10.0
    assert np.all(out[:, 1] == 1.0)


def test_flatten_shape():
    out = nearest_k_pad_flat([], np.zeros(2), k_max=3, feature_dim=4)
    assert out.shape == (15,)   # 3 * (4 + 1)
    assert np.all(out == 0.0)


def test_no_mask_channel():
    self_pos = np.array([0.0, 0.0])
    cands = [(np.array([1.0]), np.array([0.0, 1.0]))]
    out = nearest_k_pad(cands, self_pos, k_max=1, feature_dim=1, return_mask=False)
    assert out.shape == (1, 1)
    assert out[0, 0] == 1.0


def test_equal_distance_stable():
    """距离相等时，argsort 稳定即可。"""
    self_pos = np.array([0.0, 0.0])
    cands = [
        (np.array([1.0]), np.array([1.0, 0.0])),
        (np.array([2.0]), np.array([0.0, 1.0])),
    ]
    out = nearest_k_pad(cands, self_pos, k_max=2, feature_dim=1)
    # 都应该被选
    assert np.all(out[:, 1] == 1.0)
    assert sorted(out[:, 0].tolist()) == [1.0, 2.0]