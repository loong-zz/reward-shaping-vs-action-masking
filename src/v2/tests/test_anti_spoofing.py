"""tests for AntiSpoofing + BayesianReputationBook."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest

from v2.algorithms.anti_spoofing import (
    AntiSpoofing, BayesianReputationBook, Report, SpoofFlag,
)


# ============ BayesianReputationBook ============

def test_book_init_empty():
    book = BayesianReputationBook()
    assert book.trust(0) == 0.5


def test_book_init_with_agents():
    book = BayesianReputationBook(agents=[0, 1, 2])
    for aid in [0, 1, 2]:
        assert 0.0 <= book.trust(aid) <= 1.0


def test_book_update_success_increases_trust():
    book = BayesianReputationBook(agents=[0])
    book.update(0, success=True)
    book.update(0, success=True)
    book.update(0, success=True)
    assert book.trust(0) > 0.5


def test_book_update_fail_decreases_trust():
    book = BayesianReputationBook(agents=[0])
    book.update(0, success=False)
    book.update(0, success=False)
    assert book.trust(0) < 0.5


def test_book_weights_asymmetric():
    """失败权重 (3) 应比成功权重 (1) 影响更大。"""
    # 默认 REPUTATION_ALPHA_INIT=1, REPUTATION_BETA_INIT=1
    book = BayesianReputationBook(agents=[0])
    book.update(0, success=True)
    book.update(0, success=False)
    # alpha = 1 + 1 = 2, beta = 1 + 3 = 4, trust = 2/6 = 0.333
    expected = 2.0 / 6.0
    assert abs(book.trust(0) - expected) < 1e-5
    # 对比：对称权重下 trust = 2/4 = 0.5
    # 验证 fail 权重大
    book2 = BayesianReputationBook(agents=[1])
    book2.update(1, success=True, w_success=1.0, w_fail=1.0)
    book2.update(1, success=False, w_success=1.0, w_fail=1.0)
    assert abs(book2.trust(1) - 0.5) < 1e-5
    # asymmetric trust < symmetric trust (失败惩罚更重)
    assert book.trust(0) < book2.trust(1)


def test_book_trust_level_discretization():
    book = BayesianReputationBook(agents=[0])
    assert book.trust_level(0) == "neutral"
    book.update(0, success=True)
    book.update(0, success=True)
    book.update(0, success=True)
    book.update(0, success=True)
    # alpha=5, beta=1 → trust=5/6=0.83 > 0.7 → trusted
    assert book.trust_level(0) == "trusted"


def test_book_distrusted_after_many_fails():
    book = BayesianReputationBook(agents=[0])
    for _ in range(5):
        book.update(0, success=False)
    book.update(0, success=True)
    # alpha=2, beta=15 → trust ≈ 0.118 < 0.3 → distrusted
    assert book.trust_level(0) == "distrusted"


def test_book_snapshot():
    book = BayesianReputationBook(agents=[0, 1, 2])
    book.update(0, success=True)
    snap = book.snapshot()
    assert set(snap.keys()) == {0, 1, 2}
    assert snap[0] > 0.5
    assert snap[1] == 0.5
    assert snap[2] == 0.5


def test_book_auto_register_on_update():
    book = BayesianReputationBook()
    book.update(99, success=True)
    assert 99 in book.snapshot()


# ============ AntiSpoofing ============

def test_antispoofing_layer3_detects_duplicate():
    asys = AntiSpoofing()
    rep1 = Report(0, 100, (3, 5), 1)
    rep2 = Report(0, 100, (3, 5), 2)   # 同一 casualty
    flags = asys.check([rep1, rep2])
    layer3 = [f for f in flags if f.layer == "signal"]
    assert len(layer3) == 1
    assert layer3[0].agent_id == 0
    assert layer3[0].reason == "duplicate report of same casualty"


def test_antispoofing_layer3_keeps_history_per_agent():
    """Agent A 报 casualty X 不应影响 Agent B 报同一 casualty。"""
    asys = AntiSpoofing()
    rep1 = Report(0, 100, (3, 5), 1)
    rep2 = Report(1, 100, (4, 6), 1)
    flags = asys.check([rep1, rep2])
    assert len(flags) == 0


def test_antispoofing_empty_input():
    asys = AntiSpoofing()
    flags = asys.check([])
    assert flags == []


def test_antispoofing_records_legitimate_reports():
    asys = AntiSpoofing()
    reports = [
        Report(0, 100, (3, 5), 1),
        Report(0, 101, (4, 6), 1),
        Report(1, 102, (2, 8), 1),
    ]
    flags = asys.check(reports)
    assert flags == []
    # history 记录
    assert len(asys.history) == 3


def test_antispoofing_caps_history():
    asys = AntiSpoofing(max_history=3)
    for i in range(10):
        asys.check([Report(0, 100 + i, (3, 5), i)])
    assert len(asys.history) == 3


def test_antispoofing_record_outcome_updates_book():
    book = BayesianReputationBook(agents=[0])
    asys = AntiSpoofing(book=book)
    asys.record_outcome(0, success=False)
    asys.record_outcome(0, success=False)
    assert book.trust(0) < 0.5


def test_antispoofing_flag_dataclass_fields():
    f = SpoofFlag(agent_id=1, casualty_id=42, t=5,
                  layer="signal", reason="test")
    assert f.agent_id == 1
    assert f.casualty_id == 42
    assert f.t == 5