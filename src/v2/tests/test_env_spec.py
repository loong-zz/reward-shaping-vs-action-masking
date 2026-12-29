"""
Unit tests for env_spec.

验证项：
  1. 默认常量与设计文档一致（action_dim=12, NUM_TASKS=4, NUM_COMMS=3）。
  2. ObservationSpec.dim = 51（默认 K_max=3）。
  3. ActionSpec.encode/decode 互逆。
  4. 非法构造被 __post_init__ 拒绝。
  5. slice_index 累加等于总维度。
"""

import sys
from pathlib import Path

# 把 src 加进 path，使 `from v2.utils.env_spec import ...` 可用
SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest

from v2.utils.env_spec import (
    ACTION_DIM,
    NUM_TASKS,
    NUM_COMMS,
    K_MAX_CASUALTIES,
    K_MAX_AGENTS,
    K_MAX_DEPOTS,
    ObservationSpec,
    ActionSpec,
    DEFAULT_OBS_SPEC,
    DEFAULT_ACTION_SPEC,
    assert_action_dim,
)


# ---------- 1. 常量与设计文档一致 ----------

def test_constants_match_design_doc():
    assert NUM_TASKS == 4, "NUM_TASKS must be 4 per design doc §3.3"
    assert NUM_COMMS == 3, "NUM_COMMS must be 3 per design doc §3.3"
    assert ACTION_DIM == 12, "ACTION_DIM must be 12 (= 4 × 3) per design doc §3.3.3"
    assert K_MAX_CASUALTIES == 3
    assert K_MAX_AGENTS == 3
    assert K_MAX_DEPOTS == 3


# ---------- 2. ObservationSpec.dim ----------

def test_default_obs_spec_dim():
    """默认 K_max=3 时 obs_dim = 5 + 21 + 15 + 12 + 3 + 2 = 58。"""
    assert DEFAULT_OBS_SPEC.dim == 58, (
        f"expected 58 (= 5 + 7·3 + 5·3 + 4·3 + 3 + 2), got {DEFAULT_OBS_SPEC.dim}"
    )


def test_obs_spec_k0_dim():
    """K_max=0 时 obs_dim = 10（只有 self/egt/time）。"""
    spec = ObservationSpec(k_max_casualties=0, k_max_agents=0, k_max_depots=0)
    assert spec.dim == 10


def test_obs_spec_k5_dim():
    spec = ObservationSpec(
        k_max_casualties=5, k_max_agents=2, k_max_depots=4
    )
    # 5 + 7·5 + 5·2 + 4·4 + 3 + 2 = 5 + 35 + 10 + 16 + 3 + 2 = 71
    assert spec.dim == 71


# ---------- 3. ActionSpec encode/decode ----------

def test_action_spec_default_dim():
    assert DEFAULT_ACTION_SPEC.dim == 12


@pytest.mark.parametrize(
    "action_idx, expected_task, expected_comm",
    [
        (0, 0, 0),
        (1, 1, 0),
        (3, 3, 0),
        (4, 0, 1),   # task=0 comm=1
        (8, 0, 2),   # task=0 comm=2
        (11, 3, 2),  # 边界：最后一个
    ],
)
def test_action_decode(action_idx, expected_task, expected_comm):
    task, comm = DEFAULT_ACTION_SPEC.decode(action_idx)
    assert (task, comm) == (expected_task, expected_comm)


@pytest.mark.parametrize(
    "task, comm",
    [
        (0, 0), (1, 0), (3, 0), (0, 1), (3, 2),
    ],
)
def test_action_encode_decode_roundtrip(task, comm):
    idx = DEFAULT_ACTION_SPEC.encode(task, comm)
    t2, c2 = DEFAULT_ACTION_SPEC.decode(idx)
    assert (t2, c2) == (task, comm)


def test_action_decode_out_of_range():
    with pytest.raises(ValueError):
        DEFAULT_ACTION_SPEC.decode(12)
    with pytest.raises(ValueError):
        DEFAULT_ACTION_SPEC.decode(-1)


def test_action_encode_out_of_range():
    with pytest.raises(ValueError):
        DEFAULT_ACTION_SPEC.encode(task_id=4, comm_id=0)
    with pytest.raises(ValueError):
        DEFAULT_ACTION_SPEC.encode(task_id=0, comm_id=3)


# ---------- 4. 非法构造被拒绝 ----------

def test_action_spec_wrong_num_tasks_rejected():
    """如果 yaml 误填 num_tasks=5，ActionSpec 必须 assert 失败。"""
    with pytest.raises(AssertionError):
        ActionSpec(num_tasks=5, num_comms=3)


def test_obs_spec_negative_k_rejected():
    with pytest.raises(AssertionError):
        ObservationSpec(k_max_casualties=-1)


# ---------- 5. slice_index 自洽 ----------

def test_obs_slice_index_sums_to_dim():
    spec = DEFAULT_OBS_SPEC
    idx = spec.slice_index()
    assert idx["self_state"][1] - idx["self_state"][0] == 5
    assert idx["casualties"][1] - idx["casualties"][0] == 21
    assert idx["agents"][1] - idx["agents"][0] == 15
    assert idx["depots"][1] - idx["depots"][0] == 12
    assert idx["egt"][1] - idx["egt"][0] == 3
    assert idx["time"][1] - idx["time"][0] == 2
    # 起始与结束
    assert idx["self_state"][0] == 0
    assert idx["time"][1] == spec.dim
    # 没有 "mask" 键了（per-element mask 在 padding 内部）
    assert "mask" not in idx


def test_obs_slice_index_disjoint():
    """所有切片互不重叠。"""
    spec = DEFAULT_OBS_SPEC
    idx = spec.slice_index()
    ranges = sorted((s, e) for s, e in idx.values())
    for i in range(len(ranges) - 1):
        assert ranges[i][1] == ranges[i + 1][0], (
            f"slice {i} 与 {i + 1} 重叠或间隔"
        )


# ---------- 6. assert_action_dim 工具 ----------

def test_assert_action_dim_ok():
    assert_action_dim(12)  # 不抛


def test_assert_action_dim_fail():
    with pytest.raises(AssertionError):
        assert_action_dim(15)
    with pytest.raises(AssertionError):
        assert_action_dim(32)