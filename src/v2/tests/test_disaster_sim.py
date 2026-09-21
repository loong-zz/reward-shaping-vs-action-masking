"""
Tests for DisasterSim v2 + MovementPolicy + entities_v2.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pytest

from v2.utils.env_spec import (
    ACTION_DIM, NUM_TASKS, NUM_COMMS,
    DEFAULT_OBS_SPEC, AGENT_CAPACITY,
)
from v2.utils.movement_policy import MovementPolicy
from v2.environments.entities import Agent, Casualty, Severity, Depot, Area
from v2.environments.behaviors import BehaviorFactory
from v2.environments.disaster_sim import DisasterSim, RESOURCES_NEEDED


# ============== MovementPolicy ==============

def test_movement_in_bounds():
    obs = np.zeros((5, 5), dtype=bool)
    m = MovementPolicy((5, 5), obs)
    assert m.passable(0, 0)
    assert not m.passable(5, 0)
    assert not m.passable(-1, 0)


def test_movement_obstacles_block():
    obs = np.zeros((5, 5), dtype=bool)
    obs[1, 1] = True
    m = MovementPolicy((5, 5), obs)
    assert not m.passable(1, 1)


def test_movement_apply_step():
    obs = np.zeros((5, 5), dtype=bool)
    m = MovementPolicy((5, 5), obs)
    # 0 = N: (0, +1)
    assert m.apply((2, 2), 0) == (2, 3)
    # 1 = E: (+1, 0)
    assert m.apply((2, 2), 1) == (3, 2)
    # 2 = S: (0, -1)
    assert m.apply((2, 2), 2) == (2, 1)
    # 3 = W: (-1, 0)
    assert m.apply((2, 2), 3) == (1, 2)


def test_movement_apply_idle():
    obs = np.zeros((5, 5), dtype=bool)
    m = MovementPolicy((5, 5), obs)
    assert m.apply((2, 2), None) == (2, 2)


def test_movement_apply_blocked_stays():
    obs = np.zeros((5, 5), dtype=bool)
    obs[3, 2] = True
    m = MovementPolicy((5, 5), obs)
    # 想往北走到 (2,3) 是障碍，应停留
    assert m.apply((2, 2), 0) == (2, 2)


def test_direction_already_there():
    obs = np.zeros((5, 5), dtype=bool)
    m = MovementPolicy((5, 5), obs)
    assert m.direction_towards((2, 2), (2, 2)) is None


def test_direction_prefers_farther_axis():
    """距离更大的轴先走，避免同距离时陷入死锁。"""
    obs = np.zeros((5, 5), dtype=bool)
    m = MovementPolicy((5, 5), obs)
    # 从 (0,0) 到 (3,2)：x 差更大，应该走 E
    d = m.direction_towards((0, 0), (3, 2))
    assert d == 1


# ============== Entities ==============

def test_casualty_weibull_positive():
    c = Casualty(id=0, position=(1, 1), severity=Severity.CRITICAL)
    assert c.max_survival_steps > 0
    assert not c.dead


def test_casualty_step_increments_and_dies():
    c = Casualty(id=0, position=(1, 1), severity=Severity.CRITICAL, max_survival_steps=3)
    for _ in range(3):
        c.step()
    assert c.dead


def test_casualty_discover_once():
    c = Casualty(id=0, position=(1, 1), severity=Severity.MODERATE, max_survival_steps=100)
    assert c.discover(7)
    assert c.discovered_by == 7
    assert not c.discover(9)        # 第二次不允许
    assert c.discovered_by == 7


def test_agent_capacity_and_speed():
    a = Agent(id=0, agent_type="DRONE", position=(0, 0))
    assert a.speed == 3
    assert a.capacity == 5
    assert a.has_capacity(5)
    assert not a.has_capacity(6)


def test_agent_add_remove_resource():
    a = Agent(id=0, agent_type="VEHICLE", position=(0, 0))
    a.add_resource("medkit", 3)
    assert a.resources_total() == 3
    assert a.remove_resource("medkit", 2)
    assert a.inventory["medkit"] == 1
    assert not a.remove_resource("medkit", 2)


def test_agent_reputation_update():
    a = Agent(id=0, agent_type="DRONE", position=(0, 0))
    initial = a.reputation
    assert abs(initial - 0.5) < 1e-6
    a.update_reputation(success=True)
    after_success = a.reputation
    assert after_success > initial
    a.update_reputation(success=False)
    after_fail = a.reputation
    # 失败权重 (3.0) > 成功权重 (1.0)，一次失败应比一次成功扣得多
    assert after_fail < after_success


def test_depot_load_to_works():
    a = Agent(id=0, agent_type="VEHICLE", position=(0, 0))
    d = Depot(id=0, position=(1, 1))
    assert d.load_to(a, "medkit", 5)
    assert a.inventory["medkit"] == 5
    assert d.inventory["medkit"] == 95


def test_depot_load_to_blocked_by_capacity():
    a = Agent(id=0, agent_type="DRONE", position=(0, 0))
    d = Depot(id=0, position=(1, 1))
    assert not d.load_to(a, "medkit", 10)   # DRONE 容量只 5


def test_depot_load_to_blocked_by_inventory():
    a = Agent(id=0, agent_type="VEHICLE", position=(0, 0))
    d = Depot(id=0, position=(1, 1), inventory={"medkit": 2})
    assert not d.load_to(a, "medkit", 5)


def test_depot_receive_from_works():
    a = Agent(id=0, agent_type="VEHICLE", position=(0, 0))
    a.add_resource("medkit", 3)
    d = Depot(id=0, position=(1, 1))
    assert d.receive_from(a, "medkit", 3)
    assert a.resources_total() == 0
    assert d.inventory["medkit"] == 103


def test_depot_transfer_to_replaces():
    a = Agent(id=0, agent_type="VEHICLE", position=(0, 0))
    a.add_resource("medkit", 3)
    d = Depot(id=0, position=(1, 1))
    assert d.transfer_to(a, "medkit", 5)
    assert a.inventory["medkit"] == 5     # 被替换为 5


# ============== DisasterSim ==============

def test_sim_dims():
    env = DisasterSim(seed=1, num_agents=8, num_casualties=20, num_depots=2)
    obs, info = env.reset()
    assert len(obs) == 8
    for aid in obs:
        assert obs[aid].shape == (DEFAULT_OBS_SPEC.dim,)
    assert env.get_action_dimension() == ACTION_DIM


def test_sim_deterministic_same_seed():
    env1 = DisasterSim(seed=42, num_agents=6, num_casualties=10, num_depots=2)
    env2 = DisasterSim(seed=42, num_agents=6, num_casualties=10, num_depots=2)
    obs1, _ = env1.reset()
    obs2, _ = env2.reset()
    for aid in obs1:
        assert np.allclose(obs1[aid], obs2[aid])


def test_sim_step_returns_5tuple():
    env = DisasterSim(seed=0, num_agents=4, num_casualties=5, num_depots=1)
    env.reset()
    actions = {aid: 0 for aid in env.agents}    # 全员 FIND + REPORT
    out = env.step(actions)
    assert len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_sim_action_invalid_out_of_range_skipped():
    env = DisasterSim(seed=0, num_agents=4, num_casualties=5, num_depots=1)
    env.reset()
    # 故意给一个非法动作，环境应该静默忽略（不崩）
    actions = {aid: 99 for aid in env.agents}
    obs, reward, terminated, truncated, info = env.step(actions)
    assert len(obs) == 4


def test_sim_full_episode_with_find():
    env = DisasterSim(
        seed=7, num_agents=6, num_casualties=20,
        num_depots=2, max_steps=50, map_size=(20, 20),
    )
    obs, _ = env.reset()
    rng = np.random.default_rng(7)
    for t in range(30):
        actions = {
            aid: int(rng.integers(0, ACTION_DIM)) for aid in env.agents
        }
        obs, reward, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            break
    stats = info["statistics"]
    assert "total_rescued" in stats
    assert "total_deaths" in stats


def test_sim_treat_requires_resources():
    """DRONE 不能治（即使距离 ≤1 也不扣分）。"""
    env = DisasterSim(
        seed=0, num_agents=4, num_casualties=5,
        num_depots=1, max_steps=10, map_size=(10, 10),
    )
    env.reset()
    # 把 DRONE 强行放到伤员旁边
    drone = next(a for a in env.agents.values() if a.agent_type == "DRONE")
    c0 = next(iter(env.casualties.values()))
    # 强制把伤员标为已发现
    c0.discover(drone.id)
    drone.position = c0.position
    # DRONE 执行 TREAT（task=1，comm=0，idx=1）
    actions = {a.id: 1 for a in env.agents.values()}
    obs, reward, terminated, truncated, info = env.step(actions)
    assert not c0.treated
    assert env.statistics["total_rescued"] == 0


def test_sim_dies_when_no_agents_alive():
    """全死亡不报 'total_deaths' 异常。"""
    env = DisasterSim(seed=0, num_agents=2, num_casualties=3, num_depots=1, max_steps=5)
    env.reset()
    for a in env.agents.values():
        a.alive = False
    # 强制 step 一次看是否终止
    actions = {aid: 0 for aid in env.agents}
    _, _, terminated, _, _ = env.step(actions)
    assert terminated is True


def test_egt_signal_default_uniform():
    env = DisasterSim(seed=0, num_agents=2, num_casualties=2, num_depots=1)
    env.reset()
    sig = env._get_egt_signal()
    assert np.allclose(sig, [1/3, 1/3, 1/3])


def test_egt_signal_custom():
    custom = np.array([0.1, 0.7, 0.2])
    env = DisasterSim(
        seed=0, num_agents=2, num_casualties=2, num_depots=1,
        egt_signal_fn=lambda: custom,
    )
    env.reset()
    assert np.allclose(env._get_egt_signal(), custom)


def test_behavior_factory_returns_correct_behavior():
    from v2.environments.behaviors import (
        FindCasualtyBehavior, TreatCasualtyBehavior,
        ShareResourcesBehavior, RefillResourcesBehavior,
    )
    assert isinstance(BehaviorFactory.get(0), FindCasualtyBehavior)
    assert isinstance(BehaviorFactory.get(1), TreatCasualtyBehavior)
    assert isinstance(BehaviorFactory.get(2), ShareResourcesBehavior)
    assert isinstance(BehaviorFactory.get(3), RefillResourcesBehavior)


def test_behavior_factory_rejects_invalid():
    with pytest.raises(ValueError):
        BehaviorFactory.get(99)


def test_find_behavior_returns_uncovered_casualty():
    env = DisasterSim(seed=0, num_agents=2, num_casualties=2, num_depots=1)
    env.reset()
    # 全伤员未发现
    for c in env.casualties.values():
        assert not c.discovered
    drone = next(iter(env.agents.values()))
    target = BehaviorFactory.get(0).get_target(drone, env)
    assert target is not None


def test_treat_behavior_returns_none_for_drone():
    env = DisasterSim(seed=0, num_agents=2, num_casualties=2, num_depots=1)
    env.reset()
    drone = next(a for a in env.agents.values() if a.agent_type == "DRONE")
    # 把所有伤员都标为已发现
    for c in env.casualties.values():
        c.discover(0)
    # DRONE 不应得到治疗目标
    target = BehaviorFactory.get(1).get_target(drone, env)
    assert target is None