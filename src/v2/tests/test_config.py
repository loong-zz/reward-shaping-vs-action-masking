"""tests for ConfigMerger."""

import sys
import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse
import pytest
import tempfile

from v2.utils.config import (
    TrainingConfig, ConfigMerger, load_config_from_cli,
)


def test_defaults_only():
    cfg = ConfigMerger().merge()
    assert isinstance(cfg, TrainingConfig)
    assert cfg.learning_rate > 0


def test_yaml_override(tmp_path):
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("learning_rate: 0.005\nseed: 123\n", encoding="utf-8")
    cfg = ConfigMerger(yaml_path=str(yaml_path)).merge()
    assert cfg.learning_rate == 0.005
    assert cfg.seed == 123


def test_cli_overrides_yaml(tmp_path):
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("learning_rate: 0.005\n", encoding="utf-8")
    cli = argparse.Namespace(learning_rate=0.0001, num_episodes=50)
    cfg = ConfigMerger(yaml_path=str(yaml_path), cli_args=cli).merge()
    assert cfg.learning_rate == 0.0001
    assert cfg.num_episodes == 50


def test_invalid_value_rejected():
    with pytest.raises(AssertionError):
        TrainingConfig(learning_rate=2.0)   # 超出 (0,1)


def test_invalid_severity_rejected():
    with pytest.raises(AssertionError):
        TrainingConfig(disaster_severity="very_high")


def test_cli_load_returns_tuple():
    cfg, args = load_config_from_cli([])
    assert isinstance(cfg, TrainingConfig)
    assert isinstance(args, argparse.Namespace)


def test_load_config_from_cli_with_overrides():
    cfg, args = load_config_from_cli([
        "--seed", "7",
        "--num_episodes", "20",
        "--learning_rate", "0.002",
    ])
    assert cfg.seed == 7
    assert cfg.num_episodes == 20
    assert cfg.learning_rate == 0.002


def test_yaml_with_curriculum(tmp_path):
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text("""
curriculum:
  - end_episode: 10
    num_agents: 3
    num_casualties: 5
  - end_episode: 20
    num_agents: 5
    num_casualties: 10
""", encoding="utf-8")
    cfg = ConfigMerger(yaml_path=str(yaml_path)).merge()
    assert len(cfg.curriculum) == 2
    assert cfg.curriculum[0]["num_agents"] == 3


def test_missing_yaml_uses_defaults(tmp_path):
    fake_path = str(tmp_path / "missing.yaml")
    cfg = ConfigMerger(yaml_path=fake_path).merge()
    assert cfg.learning_rate > 0


def test_curriculum_default_has_4_stages():
    cfg = TrainingConfig()
    assert len(cfg.curriculum) == 4


def test_eps_range_validated():
    """eps_end > eps_start 应被拒绝。"""
    with pytest.raises(AssertionError):
        TrainingConfig(eps_start=0.1, eps_end=0.5)