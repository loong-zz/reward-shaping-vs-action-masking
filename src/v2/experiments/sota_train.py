"""
sota_train.py —— SOTA MARL 基线（WQMIX / QPLEX）训练脚本。

复用 train.py 的训练循环逻辑（curriculum / EGT / buffer / 课程切换），
仅替换 MARL 层为 WQMIX 或 QPLEX，作为对比基线。

用法：
    python -m experiments.sota_train --algo wqmix --num_episodes 50 --save_dir ./train_wqmix
    python -m experiments.sota_train --algo qplex --num_episodes 50 --save_dir ./train_qplex

输出：
    - {save_dir}/training.jsonl        训练日志
    - {save_dir}/best.pt               最佳模型（与 evaluate.py 格式兼容 + algo 字段）
    - {save_dir}/checkpoint_ep_*.pt    周期 checkpoint
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

# 让脚本可独立运行
SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.algorithms.marl_layer import MARLLayer, MARLConfig
from v2.algorithms.wqmix_layer import WQMIXLayer, WQMIXConfig
from v2.algorithms.qplex_layer import QPLEXLayer, QPLEXConfig
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC
from v2.utils.config import TrainingConfig
from v2.utils.replay_buffer import ReplayBuffer, Transition

#: QMIX 全局状态维度（与 DisasterSim.GLOBAL_STATE_DIM 一致）
STATE_DIM = 12

#: 算法注册表
ALGO_REGISTRY = {
    "wqmix": (WQMIXLayer, WQMIXConfig),
    "qplex": (QPLEXLayer, QPLEXConfig),
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sota_train")


def create_marl_layer(algo: str, num_agents: int, cfg: TrainingConfig,
                      lr_mult: float = 1.0, eps_start: Optional[float] = None,
                      eps_end: Optional[float] = None):
    """根据算法名创建对应的 Layer 实例。

    Args:
        algo: "wqmix" 或 "qplex"
        num_agents: agent 数量
        cfg: TrainingConfig（提供 hidden_dim / lr / gamma 等）
        lr_mult: 课程学习率倍率
        eps_start/eps_end: 探索率范围（覆盖 cfg）
    Returns:
        layer 实例（MARLLayer / WQMIXLayer / QPLEXLayer）
    """
    if algo not in ALGO_REGISTRY:
        raise ValueError(f"unknown algo: {algo}, must be one of {list(ALGO_REGISTRY)}")
    LayerCls, ConfigCls = ALGO_REGISTRY[algo]

    marl_cfg = ConfigCls(
        hidden_dim=cfg.hidden_dim,
        learning_rate=cfg.learning_rate * lr_mult,
        gamma=cfg.gamma,
        eps_start=eps_start if eps_start is not None else cfg.eps_start,
        eps_end=eps_end if eps_end is not None else cfg.eps_end,
        eps_decay_steps=cfg.eps_decay_steps,
        grad_clip=cfg.grad_clip,
        target_update_interval=cfg.target_update_interval,
        # 方向 C: 启用功能分化掩码（与 train.py 一致）
        use_functional_mask=True,
    )
    layer = LayerCls(
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        num_agents=num_agents,
        config=marl_cfg,
        state_dim=STATE_DIM,
    )
    return layer


def save_checkpoint(marl, egt, episode: int, save_dir: Path, metrics: dict,
                    algo: str):
    """保存 checkpoint（与 train.py 格式兼容 + algo 字段）。"""
    import torch
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = save_dir / f"checkpoint_ep_{episode}.pt"
    torch.save({
        "marl_state": marl.state_dict(),
        "egt_state": egt.get_state_dict(),
        "episode": episode,
        "metrics": metrics,
        "algo": algo,
    }, ckpt)
    logger.info(f"saved checkpoint -> {ckpt}")
    return ckpt


def load_checkpoint(marl, egt, ckpt_path: Path):
    """加载 checkpoint。"""
    import torch
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    marl.load_state_dict(blob["marl_state"])
    egt_state = blob["egt_state"]
    egt.p = np.array(egt_state["p"], dtype=np.float32)
    egt.lambda_history = list(egt_state["lambda_history"])
    ep = int(blob["episode"])
    logger.info(f"loaded checkpoint from {ckpt_path} @ ep={ep}")
    return ep


def train(
    cfg: TrainingConfig,
    save_dir: Path,
    algo: str = "wqmix",
    resume: str | None = None,
    checkpoint_interval: int = 25,
    log_every: int = 5,
    egt_mode: str = "dynamic",
):
    """主训练循环（复用 train.py 逻辑，仅替换 Layer 类）。

    Args:
        cfg: TrainingConfig
        save_dir: 输出目录
        algo: "wqmix" 或 "qplex"
        resume: 恢复 checkpoint 路径
        checkpoint_interval: checkpoint 保存间隔（episode）
        log_every: 日志打印间隔
        egt_mode: "dynamic" / "fixed" / "off"
    """
    if algo not in ALGO_REGISTRY:
        raise ValueError(f"unknown algo: {algo}")

    # ===== 4 阶段课程（与 train.py 一致） =====
    curriculum = cfg.curriculum if cfg.curriculum else []

    def get_curriculum_phase(ep):
        for phase in curriculum:
            if ep < phase["end_episode"]:
                return phase
        return curriculum[-1] if curriculum else {}

    def create_env(phase):
        n_agents = phase.get("num_agents", cfg.num_agents)
        n_cas = phase.get("num_casualties", cfg.num_casualties)
        return DisasterSim(
            seed=cfg.seed,
            map_size=cfg.map_size,
            num_agents=n_agents,
            num_casualties=n_cas,
            num_depots=cfg.num_depots,
            disaster_severity=cfg.disaster_severity,
            malicious_ratio=cfg.malicious_ratio,
            max_steps=cfg.max_steps_per_episode,
        )

    # 1. 环境 + EGT + MARL（根据 algo 创建）
    init_phase = get_curriculum_phase(0)
    env = create_env(init_phase)
    cur_num_agents = init_phase.get("num_agents", cfg.num_agents)

    egt = EGTLayer(EGTConfig(
        ema_alpha=cfg.ema_alpha,
        lambda_anchor=init_phase.get("lambda_anchor", cfg.lambda_anchor),
        lambda_anchor_blend=cfg.lambda_anchor_blend,
    ))

    marl = create_marl_layer(
        algo=algo,
        num_agents=cur_num_agents,
        cfg=cfg,
        lr_mult=init_phase.get("lr_mult", 1.0),
        eps_start=init_phase.get("eps_start", cfg.eps_start),
        eps_end=init_phase.get("eps_end", cfg.eps_end),
    )

    env.egt_signal_fn = egt.get_signal
    env.egt_lambda_fn = egt.get_lambda

    # 2. Replay buffer
    buffer = ReplayBuffer(
        capacity=cfg.buffer_size,
        num_agents=cur_num_agents,
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        state_dim=STATE_DIM,
    )

    # 3. 恢复
    start_ep = 0
    if resume:
        start_ep = load_checkpoint(marl, egt, Path(resume))

    # 4. 日志
    log_path = save_dir / "training.jsonl"
    save_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "a", encoding="utf-8")

    best_rescue_rate = 0.0
    ema_rr = 0.0
    best_ema_rr = 0.0
    t0 = time.time()

    # 5. 主循环
    cur_phase = get_curriculum_phase(start_ep)
    cur_casualties = cur_phase.get("num_casualties", cfg.num_casualties)
    cur_num_agents = cur_phase.get("num_agents", cfg.num_agents)
    for ep in range(start_ep, cfg.num_episodes):
        # Curriculum 切换
        new_phase = get_curriculum_phase(ep)
        if new_phase is not cur_phase:
            cur_phase = new_phase
            cur_casualties = cur_phase.get("num_casualties", cfg.num_casualties)
            new_num_agents = cur_phase.get("num_agents", cfg.num_agents)

            env = create_env(cur_phase)
            env.egt_signal_fn = egt.get_signal
            env.egt_lambda_fn = egt.get_lambda

            egt.cfg.lambda_anchor = cur_phase.get("lambda_anchor", cfg.lambda_anchor)
            egt.cfg.lambda_anchor_blend = 0.3

            lr_mult = cur_phase.get("lr_mult", 1.0)
            marl.set_learning_rate(cfg.learning_rate * lr_mult)
            marl.cfg.eps_start = cur_phase.get("eps_start", marl.cfg.eps_start)
            marl.cfg.eps_end = cur_phase.get("eps_end", marl.cfg.eps_end)
            marl.eps = marl.cfg.eps_start

            if new_num_agents != cur_num_agents:
                cur_num_agents = new_num_agents
                logger.info(
                    f"[{algo}] Curriculum switch @ ep={ep}: agents={cur_num_agents} "
                    f"casualties={cur_casualties} lr_mult={lr_mult} "
                    f"eps={marl.cfg.eps_start}->{marl.cfg.eps_end} "
                    f"lambda_anchor={egt.cfg.lambda_anchor}"
                )
                marl = create_marl_layer(
                    algo=algo,
                    num_agents=cur_num_agents,
                    cfg=cfg,
                    lr_mult=lr_mult,
                    eps_start=marl.cfg.eps_start,
                    eps_end=marl.cfg.eps_end,
                )
                buffer = ReplayBuffer(
                    capacity=cfg.buffer_size,
                    num_agents=cur_num_agents,
                    obs_dim=DEFAULT_OBS_SPEC.dim,
                    action_dim=ACTION_DIM,
                    state_dim=STATE_DIM,
                )
            else:
                logger.info(
                    f"[{algo}] Curriculum switch @ ep={ep}: casualties={cur_casualties} "
                    f"lr_mult={lr_mult} eps={marl.cfg.eps_start}->{marl.cfg.eps_end} "
                    f"lambda_anchor={egt.cfg.lambda_anchor}"
                )

        obs_dict, info = env.reset()
        egt.reset()

        ep_reward_sum = 0.0
        ep_steps = 0
        last_obs_dict = obs_dict
        last_state = env.get_global_state()
        rescued_this_ep = 0
        deaths_this_ep = 0
        rescue_rate = 0.0
        death_rate = 0.0

        for step in range(cfg.max_steps_per_episode):
            actions = marl.select_actions(obs_dict, eps=marl.eps)
            next_obs_dict, reward_dict, terminated, truncated, info = env.step(actions)
            ep_steps += 1
            next_state = env.get_global_state()

            per_agent_reward = np.zeros(cur_num_agents, dtype=np.float32)
            for aid in range(cur_num_agents):
                per_agent_reward[aid] = reward_dict.get(aid, 0.0)

            ep_reward_sum += float(np.mean(per_agent_reward))

            if ep_steps >= 2:
                buffer.add(Transition(
                    obs=last_obs_dict,
                    actions=actions,
                    reward=per_agent_reward,
                    next_obs=next_obs_dict,
                    done=(terminated or truncated),
                    state=last_state,
                    next_state=next_state,
                ))

            env.egt_signal_fn = egt.get_signal
            env.egt_lambda_fn = egt.get_lambda

            if (len(buffer) >= cfg.batch_size and step % 10 == 0):
                batch = buffer.sample(cfg.batch_size)
                is_weights = batch.get("is_weights", None)
                loss_val, td_errors = marl.compute_td_loss(
                    batch["obs"], batch["actions"], batch["rewards"],
                    batch["next_obs"], batch["dones"],
                    state_batch=batch.get("states"),
                    next_state_batch=batch.get("next_states"),
                    is_weights=is_weights,
                )
                if "indices" in batch and hasattr(buffer, 'update_priorities'):
                    buffer.update_priorities(batch["indices"], td_errors)

            last_obs_dict = next_obs_dict
            last_state = next_state
            obs_dict = next_obs_dict

            if terminated or truncated:
                rescued_this_ep = env.statistics["total_rescued"]
                deaths_this_ep = env.statistics["total_deaths"]
                break

        elapsed = time.time() - t0
        rescue_rate = rescued_this_ep / max(1, cur_casualties)
        death_rate = deaths_this_ep / max(1, cur_casualties)

        ep_gini = env._compute_area_gini()
        egt.update_episode(rescue_rate=rescue_rate, gini=ep_gini)

        if egt_mode == "fixed":
            egt.p = np.array([1/3, 1/3, 1/3], dtype=np.float32)
            egt.lambda_history[-1] = 0.5
        elif egt_mode == "off":
            egt.p = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            egt.lambda_history[-1] = 0.0

        lam = egt.get_lambda()
        dom_strat = egt.get_dominant_strategy()

        record = {
            "episode": ep,
            "algo": algo,
            "steps": ep_steps,
            "reward_sum": round(ep_reward_sum, 3),
            "rescued": rescued_this_ep,
            "deaths": deaths_this_ep,
            "rescue_rate": round(rescue_rate, 4),
            "death_rate": round(death_rate, 4),
            "lambda": round(lam, 4),
            "dominant_strategy": dom_strat,
            "eps": round(marl.eps, 4),
            "elapsed_sec": round(elapsed, 1),
            "buffer_size": len(buffer),
            "num_agents": cur_num_agents,
            "num_casualties": cur_casualties,
            "lr": round(marl.cfg.learning_rate, 6),
            "gini": round(ep_gini, 4),
            "p_fair": round(float(egt.p[0]), 4),
            "p_efficient": round(float(egt.p[1]), 4),
            "p_balanced": round(float(egt.p[2]), 4),
        }
        log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_f.flush()

        if (ep + 1) % cfg.log_every == 0:
            logger.info(
                f"[{algo}] ep={ep+1}/{cfg.num_episodes} RR={rescue_rate:.2%} "
                f"DR={death_rate:.2%} lam={lam:.3f} dom={dom_strat} "
                f"eps={marl.eps:.3f} rew={ep_reward_sum:.1f} "
                f"buf={len(buffer)} t={elapsed:.0f}s"
            )

        if (ep + 1) % checkpoint_interval == 0:
            save_checkpoint(marl, egt, ep + 1, save_dir, record, algo=algo)
            # v21: EMA 平滑 best 选择
            if cur_casualties >= cfg.num_casualties:
                if ema_rr == 0.0:
                    ema_rr = rescue_rate
                else:
                    ema_rr = 0.1 * rescue_rate + 0.9 * ema_rr
                if ema_rr > best_ema_rr:
                    best_ema_rr = ema_rr
                    best_rescue_rate = rescue_rate
                    import torch
                    best_path = save_dir / "best.pt"
                    torch.save({
                        "marl_state": marl.state_dict(),
                        "egt_state": egt.get_state_dict(),
                        "episode": ep + 1,
                        "rescue_rate": rescue_rate,
                        "ema_rescue_rate": ema_rr,
                        "algo": algo,
                    }, best_path)
                    logger.info(f"[{algo}] new best EMA-RR={ema_rr:.2%} (raw={rescue_rate:.2%}) -> {best_path}")

    log_f.close()
    final_rescue_rate = locals().get("rescue_rate", best_rescue_rate)
    save_checkpoint(marl, egt, cfg.num_episodes, save_dir,
                   {"final": True, "rescue_rate": final_rescue_rate}, algo=algo)
    logger.info(f"[{algo}] training done. best_rescue_rate={best_rescue_rate:.2%}")

    # 自动生成 dashboard
    try:
        from v2.utils.training_curve import load_records, plot_dashboard, plot_summary
        recs = load_records(save_dir / "training.jsonl")
        dash = save_dir / "dashboard.png"
        sm = save_dir / "summary.png"
        plot_dashboard(recs, dash, window=10, title=f"{algo.upper()} (auto)")
        plot_summary(recs, sm, window=10)
        logger.info(f"saved {dash}")
        logger.info(f"saved {sm}")
    except Exception as e:
        logger.warning(f"visualization skipped: {e}")

    return best_rescue_rate


def main():
    p = argparse.ArgumentParser(description="SOTA MARL baselines (WQMIX/QPLEX) trainer")
    p.add_argument("--algo", type=str, required=True, choices=["wqmix", "qplex"],
                   help="算法: wqmix (Weighted QMIX) 或 qplex (Dueling QMIX)")
    p.add_argument("--num_episodes", type=int, default=None)
    p.add_argument("--num_agents", type=int, default=None)
    p.add_argument("--num_casualties", type=int, default=None)
    p.add_argument("--map_size", type=int, nargs=2, default=None)
    p.add_argument("--buffer_size", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--target_update_interval", type=int, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--eps_end", type=float, default=None)
    p.add_argument("--eps_decay_steps", type=int, default=None)
    p.add_argument("--ema_alpha", type=float, default=None)
    p.add_argument("--max_steps_per_episode", type=int, default=None)
    p.add_argument("--checkpoint_interval", type=int, default=25)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--save_dir", type=str, default="./train_sota_out")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--egt_mode", type=str, default="dynamic",
                   choices=["dynamic", "fixed", "off"],
                   help="EGT 消融模式: dynamic/fixed/off")
    args = p.parse_args()

    algo_args = {
        k: v for k, v in vars(args).items()
        if v is not None
        and k not in ("save_dir", "resume", "checkpoint_interval", "log_every", "egt_mode", "algo")
    }
    cfg = TrainingConfig(**algo_args)
    save_dir = Path(args.save_dir)

    logger.info("=" * 60)
    logger.info(f"SOTA MARL Training: {args.algo.upper()}")
    logger.info(f"  (DisasterSim v2 + EGT v2 + {args.algo.upper()} Layer)")
    logger.info(f"  num_episodes={cfg.num_episodes}  num_agents={cfg.num_agents}  "
                f"num_casualties={cfg.num_casualties}")
    logger.info(f"  obs_dim={DEFAULT_OBS_SPEC.dim}  action_dim={ACTION_DIM}")
    logger.info(f"  save_dir={save_dir}")
    logger.info(f"  checkpoint_interval={args.checkpoint_interval}")
    logger.info(f"  egt_mode={args.egt_mode}")
    logger.info("=" * 60)

    train(cfg, save_dir, algo=args.algo, resume=args.resume,
          checkpoint_interval=args.checkpoint_interval,
          log_every=args.log_every,
          egt_mode=args.egt_mode)


if __name__ == "__main__":
    main()
