"""
train.py —— 用 v2 模块做端到端训练（不破坏 train_egt_marl.py）。

依据：设计文档 §5（训练）。

设计：
1. 用 DisasterSim v2 + EGTLayer v2 + MARLLayer v2
2. ReplayBuffer 存 (obs, action, reward, next_obs, done)
3. 每 update_freq 步做一次 TD 更新
4. 每 checkpoint_interval 集保存一次
5. 输出 JSONL 训练日志

用法：
    python -m experiments.train_v2 \\
        --num_episodes 50 --num_agents 6 --num_casualties 20 \\
        --buffer_size 5000 --batch_size 32 \\
        --checkpoint_interval 25 --log_every 5 \\
        --save_dir ./train_v2_out
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

# 让脚本可独立运行
SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.environments.disaster_sim import DisasterSim
from v2.algorithms.egt_layer import EGTLayer, EGTConfig
from v2.algorithms.marl_layer import (
    MARLLayer, MARLConfig, MASK_MODES, FUNCTIONAL_MASK_MODES,
)
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC
from v2.utils.config import TrainingConfig
from v2.utils.episode_utils import reset_episode
from v2.utils.replay_buffer import ReplayBuffer, Transition

#: QMIX 全局状态维度（与 DisasterSim.GLOBAL_STATE_DIM 一致）
STATE_DIM = 12


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_v2")


def set_seed(seed: int):
    """统一设置 Python/NumPy/PyTorch 随机种子（网络初始化与噪声采样可复现）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_curriculum(cfg: TrainingConfig, final_phase_only: bool = False) -> list:
    """返回本次运行实际使用的课程阶段列表。

    final_phase_only=True 时只保留最后一个课程阶段，并把其 end_episode 设为
    cfg.num_episodes，使阶段 3 的配置（agents/casualties/lr/eps/lambda_anchor）
    在 episode 0 即以全新网络与 buffer 开始训练。
    """
    base = list(cfg.curriculum) if cfg.curriculum else []
    if final_phase_only and base:
        last = dict(base[-1])
        last["end_episode"] = int(cfg.num_episodes)
        return [last]
    return base


def save_checkpoint(
    marl: MARLLayer, egt: EGTLayer, episode: int, save_dir: Path, metrics: dict,
    run_meta: dict | None = None,
):
    """保存 checkpoint（直接用 torch.save），并写入环境/运行元数据。"""
    import torch
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = save_dir / f"checkpoint_ep_{episode}.pt"
    torch.save({
        "marl_state": marl.state_dict(),
        "egt_state": egt.get_state_dict(),
        "episode": episode,
        "metrics": metrics,
        "run_meta": run_meta or {},
    }, ckpt)
    logger.info(f"saved checkpoint -> {ckpt}")
    return ckpt


def load_checkpoint(marl: MARLLayer, egt: EGTLayer, ckpt_path: Path):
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
    resume: str | None = None,
    checkpoint_interval: int = 25,
    log_every: int = 5,
    egt_mode: str = "dynamic",
    fairness_alpha: float = 0.0,
    fairness_mode: str = "none",
    functional_mask: bool = True,
    fix_share_reward: bool = False,
    final_phase_only: bool = False,
    mask_mode: str | None = None,
    max_env_steps: int | None = None,
    checkpoint_interval_steps: int | None = None,
):
    """主训练循环。

    egt_mode:
        - "dynamic": EGT 动态演化（默认，原行为）
        - "fixed":   p 固定 [1/3,1/3,1/3], lambda 固定 0.5（EGT 信号恒定）
        - "off":     p 置零, lambda 置零（完全移除 EGT 信号）

    fairness_alpha (α): 团队级公平性奖励权重。α=0 表示无 reward shaping。
    fairness_mode:
        - "none":       不注入 fairness reward（默认，α 被忽略）
        - "per_step":   每个 step 注入 α·λ·Fairness(s)（I1 风格）
        - "episode_end": 仅 episode 末尾注入 α·λ·Fairness(s)（I2/I3 风格）
    functional_mask: True 启用 FDM，False 禁用（用于 controlled ablation）。
    mask_mode: 显式 mask 组件模式；None 时由 functional_mask 推导为 fdm/base。
    max_env_steps: 固定环境步数预算；达到后在下一个 episode 边界停止。
    checkpoint_interval_steps: 按环境步数网格保存 checkpoint / 更新 EMA-best。
    """
    # ===== 种子控制 =====
    set_seed(cfg.seed)

    resolved_mask_mode = mask_mode or ("fdm" if functional_mask else "base")
    if resolved_mask_mode not in MASK_MODES:
        raise ValueError(
            f"unknown mask_mode={resolved_mask_mode!r}; expected one of {MASK_MODES}"
        )
    effective_functional_mask = resolved_mask_mode in FUNCTIONAL_MASK_MODES

    # ===== 课程阶段（设计文档 §5.2） =====
    # 每阶段有独立的 lr_mult, eps_start/end, lambda_anchor, num_agents, num_casualties
    curriculum = resolve_curriculum(cfg, final_phase_only=final_phase_only)
    run_meta = {
        "seed": int(cfg.seed),
        "map_size": list(cfg.map_size),
        "max_steps_per_episode": int(cfg.max_steps_per_episode),
        "num_episodes": int(cfg.num_episodes),
        "num_agents": int(cfg.num_agents),
        "num_casualties": int(cfg.num_casualties),
        "buffer_size": int(cfg.buffer_size),
        "batch_size": int(cfg.batch_size),
        "gamma": float(cfg.gamma),
        "learning_rate": float(cfg.learning_rate),
        "eps_decay_steps": int(cfg.eps_decay_steps),
        "functional_mask": bool(effective_functional_mask),
        "mask_mode": resolved_mask_mode,
        "max_env_steps": int(max_env_steps) if max_env_steps is not None else None,
        "checkpoint_interval_steps": (
            int(checkpoint_interval_steps)
            if checkpoint_interval_steps is not None else None
        ),
        "fix_share_reward": bool(fix_share_reward),
        "fairness_alpha": float(fairness_alpha),
        "fairness_mode": str(fairness_mode),
        "egt_mode": str(egt_mode),
        "final_phase_only": bool(final_phase_only),
        "curriculum_mode": "final_phase_only" if final_phase_only else "full_curriculum",
        "effective_curriculum": [dict(p) for p in curriculum],
        "initial_network_seed": int(cfg.seed),
        "initialization": (
            "fresh MARLLayer and ReplayBuffer at episode 0 after set_seed(run seed)"
            if final_phase_only else
            "fresh MARLLayer and ReplayBuffer at each agent-count phase switch; "
            "set_seed(run seed) is called before each rebuild"
        ),
    }

    def get_curriculum_phase(ep):
        """返回当前课程阶段配置。"""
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
            fix_share_reward=fix_share_reward,
        )

    # 1. 环境 + EGT + MARL
    init_phase = get_curriculum_phase(0)
    env = create_env(init_phase)
    cur_num_agents = init_phase.get("num_agents", cfg.num_agents)

    egt = EGTLayer(EGTConfig(
        ema_alpha=cfg.ema_alpha,
        lambda_anchor=init_phase.get("lambda_anchor", cfg.lambda_anchor),
        lambda_anchor_blend=cfg.lambda_anchor_blend,
    ))

    # QMIX：共享 agent Q 网络 + mixing network
    marl_cfg_obj = MARLConfig(
        hidden_dim=cfg.hidden_dim,
        learning_rate=cfg.learning_rate * init_phase.get("lr_mult", 1.0),
        gamma=cfg.gamma,
        eps_start=init_phase.get("eps_start", cfg.eps_start),
        eps_end=init_phase.get("eps_end", cfg.eps_end),
        eps_decay_steps=cfg.eps_decay_steps,
        grad_clip=cfg.grad_clip,
        target_update_interval=cfg.target_update_interval,
        # 方向 C: 启用功能分化掩码（基于 agent 类型和资源状态）
        use_functional_mask=effective_functional_mask,
        mask_mode=resolved_mask_mode,
    )
    marl = MARLLayer(
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        num_agents=cur_num_agents,
        config=marl_cfg_obj,
        state_dim=STATE_DIM,   # QMIX mixing network
        seed=cfg.seed,
    )

    # 把 env 的 egt 钩子接到 egt 实例上
    env.egt_signal_fn = egt.get_signal
    env.egt_lambda_fn = egt.get_lambda

    # 2. Replay buffer（带全局状态）
    buffer = ReplayBuffer(
        capacity=cfg.buffer_size,
        num_agents=cur_num_agents,
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        state_dim=STATE_DIM,
        seed=cfg.seed,
    )

    # 3. 恢复（可选）
    start_ep = 0
    if resume:
        start_ep = load_checkpoint(marl, egt, Path(resume))

    # 4. 日志 JSONL + 运行元数据
    log_path = save_dir / "training.jsonl"
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "run_meta.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log_f = open(log_path, "a", encoding="utf-8")

    best_rescue_rate = 0.0
    # v21: EMA 平滑 best 选择，避免单次高 RR 噪声
    # α=0.1：新 RR 占 10%，历史 EMA 占 90%，平滑短期波动
    ema_rr = 0.0
    best_ema_rr = 0.0
    cum_env_steps = 0
    cum_td_updates = 0
    episodes_completed = 0
    next_ckpt_step = (
        int(checkpoint_interval_steps)
        if checkpoint_interval_steps and checkpoint_interval_steps > 0 else None
    )
    t0 = time.time()

    # 5. 主循环
    cur_phase = get_curriculum_phase(start_ep)
    cur_casualties = cur_phase.get("num_casualties", cfg.num_casualties)
    cur_num_agents = cur_phase.get("num_agents", cfg.num_agents)
    for ep in range(start_ep, cfg.num_episodes):
        # Curriculum 切换：检测是否进入新阶段
        new_phase = get_curriculum_phase(ep)
        if new_phase is not cur_phase:
            cur_phase = new_phase
            cur_casualties = cur_phase.get("num_casualties", cfg.num_casualties)
            new_num_agents = cur_phase.get("num_agents", cfg.num_agents)

            # 重建环境
            env = create_env(cur_phase)
            env.egt_signal_fn = egt.get_signal
            env.egt_lambda_fn = egt.get_lambda

            # 更新 EGT lambda_anchor（课程层 → EGT 层耦合）
            egt.cfg.lambda_anchor = cur_phase.get("lambda_anchor", cfg.lambda_anchor)
            egt.cfg.lambda_anchor_blend = 0.3  # 让 anchor 对 EGT λ 有 30% 引导力

            # 动态调整学习率和探索率
            lr_mult = cur_phase.get("lr_mult", 1.0)
            marl.set_learning_rate(cfg.learning_rate * lr_mult)
            marl.cfg.eps_start = cur_phase.get("eps_start", marl.cfg.eps_start)
            marl.cfg.eps_end = cur_phase.get("eps_end", marl.cfg.eps_end)
            marl.eps = marl.cfg.eps_start  # 新阶段重置探索率

            # 如果 agent 数量变化，重建 buffer 和 MARL
            if new_num_agents != cur_num_agents:
                cur_num_agents = new_num_agents
                logger.info(
                    f"Curriculum switch @ ep={ep}: agents={cur_num_agents} "
                    f"casualties={cur_casualties} lr_mult={lr_mult} "
                    f"eps={marl.cfg.eps_start}->{marl.cfg.eps_end} "
                    f"lambda_anchor={egt.cfg.lambda_anchor}"
                )
                # 重建 MARL（新 agent 数量）
                # 显式按 run seed 重置全局 RNG，使同 seed、不同 mask 的运行
                # 在该阶段获得相同的初始网络权重。
                set_seed(cfg.seed)
                marl_cfg_obj = MARLConfig(
                    hidden_dim=cfg.hidden_dim,
                    learning_rate=cfg.learning_rate * lr_mult,
                    gamma=cfg.gamma,
                    eps_start=marl.cfg.eps_start,
                    eps_end=marl.cfg.eps_end,
                    eps_decay_steps=cfg.eps_decay_steps,
                    grad_clip=cfg.grad_clip,
                    target_update_interval=cfg.target_update_interval,
                    # 方向 C: 启用功能分化掩码（基于 agent 类型和资源状态）
                    use_functional_mask=effective_functional_mask,
                    mask_mode=resolved_mask_mode,
                )
                marl = MARLLayer(
                    obs_dim=DEFAULT_OBS_SPEC.dim,
                    action_dim=ACTION_DIM,
                    num_agents=cur_num_agents,
                    config=marl_cfg_obj,
                    state_dim=STATE_DIM,
                    seed=cfg.seed,
                )
                buffer = ReplayBuffer(
                    capacity=cfg.buffer_size,
                    num_agents=cur_num_agents,
                    obs_dim=DEFAULT_OBS_SPEC.dim,
                    action_dim=ACTION_DIM,
                    state_dim=STATE_DIM,
                    seed=cfg.seed,
                )
            else:
                logger.info(
                    f"Curriculum switch @ ep={ep}: casualties={cur_casualties} "
                    f"lr_mult={lr_mult} eps={marl.cfg.eps_start}->{marl.cfg.eps_end} "
                    f"lambda_anchor={egt.cfg.lambda_anchor}"
                )

        # 修复：先 reset EGT，再 reset 环境，使 episode 首个观测也使用
        # uniform p 与当前阶段 lambda_anchor，而不是上一集演化后的 p/λ。
        obs_dict, info = reset_episode(env, egt)

        ep_reward_sum = 0.0
        ep_steps = 0
        td_updates_this_ep = 0
        last_obs_dict = obs_dict
        last_state = env.get_global_state()
        rescued_this_ep = 0
        deaths_this_ep = 0
        rescue_rate = 0.0
        death_rate = 0.0

        for step in range(cfg.max_steps_per_episode):
            # 选动作
            actions = marl.select_actions(obs_dict, eps=marl.eps)
            # step
            next_obs_dict, reward_dict, terminated, truncated, info = env.step(actions)
            ep_steps += 1
            cum_env_steps += 1
            next_state = env.get_global_state()

            # per-agent 个体奖励
            per_agent_reward = np.zeros(cur_num_agents, dtype=np.float32)
            for aid in range(cur_num_agents):
                per_agent_reward[aid] = reward_dict.get(aid, 0.0)

            # Reward shaping: per-step 注入 α·λ·Fairness(s)（I1 风格）
            # Fairness(s) = 1 - Gini(跨区域救援率)
            # 注入到所有 agent 的 reward（团队级信号）
            if fairness_mode == "per_step" and fairness_alpha > 0.0:
                lam = float(egt.get_lambda())
                gini = env._compute_area_gini()
                fairness_s = 1.0 - gini  # Fairness ∈ [0, 1]
                fairness_bonus = fairness_alpha * lam * fairness_s
                per_agent_reward += fairness_bonus

            ep_reward_sum += float(np.mean(per_agent_reward))

            # 入 buffer（存 per-agent 个体奖励 + 全局状态）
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

            # EGT 信号每 step 更新到 env（让 fairness_reward 用到最新 λ）
            env.egt_signal_fn = egt.get_signal
            env.egt_lambda_fn = egt.get_lambda

            # TD 更新（每 10 步 + buffer 足够）
            if (len(buffer) >= cfg.batch_size and
                step % 10 == 0):
                batch = buffer.sample(cfg.batch_size)
                # P1-2: PER 重要性采样权重
                is_weights = batch.get("is_weights", None)
                loss_val, td_errors = marl.compute_td_loss(
                    batch["obs"], batch["actions"], batch["rewards"],
                    batch["next_obs"], batch["dones"],
                    state_batch=batch.get("states"),
                    next_state_batch=batch.get("next_states"),
                    is_weights=is_weights,
                )
                # P1-2: 更新 PER 优先级
                if "indices" in batch and hasattr(buffer, 'update_priorities'):
                    buffer.update_priorities(batch["indices"], td_errors)
                td_updates_this_ep += 1
                cum_td_updates += 1

            last_obs_dict = next_obs_dict
            last_state = next_state
            obs_dict = next_obs_dict

            if terminated or truncated:
                rescued_this_ep = env.statistics["total_rescued"]
                deaths_this_ep = env.statistics["total_deaths"]
                break

        # 6. 集末日志
        elapsed = time.time() - t0
        rescue_rate = rescued_this_ep / max(1, cur_casualties)
        death_rate = deaths_this_ep / max(1, cur_casualties)

        # I4: EGT 每 episode 更新一次（§5.3 慢时间尺度）
        # 用 episode 级 rescue_rate + gini 计算 fitness，避免旧版 step 级更新导致的 p 坍缩
        ep_gini = env._compute_area_gini()
        egt.update_episode(rescue_rate=rescue_rate, gini=ep_gini)

        # Reward shaping: episode_end 注入 α·λ·Fairness(s)（I2/I3 风格）
        # 对最后一个 transition 的 reward 加 fairness bonus
        # 注意：由于 buffer 已在 step 循环中 add，episode_end 模式下 fairness bonus
        # 只影响 EGT log 和 reward_sum 统计，不直接进入 TD learning。
        # 为了让 episode_end shaping 真正影响学习，需在 buffer.add 时预留存位，
        # 但这会改变 buffer 接口。当前实现为：episode_end bonus 仅记录到日志，
        # 用于对照 per_step 模式的 reward 量级（论文 §6.5 I2/I3 风格）。
        if fairness_mode == "episode_end" and fairness_alpha > 0.0:
            lam = float(egt.get_lambda())
            fairness_s = 1.0 - ep_gini
            fairness_bonus = fairness_alpha * lam * fairness_s
            ep_reward_sum += fairness_bonus  # 记录到日志，反映 reward 量级

        # EGT 消融模式覆盖（仅影响观测信号，不影响 EGT 内部状态记录）
        if egt_mode == "fixed":
            # 固定 p=[1/3,1/3,1/3], lambda=0.5
            egt.p = np.array([1/3, 1/3, 1/3], dtype=np.float32)
            egt.lambda_history[-1] = 0.5
        elif egt_mode == "off":
            # 完全移除 EGT 信号
            egt.p = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            egt.lambda_history[-1] = 0.0

        lam = egt.get_lambda()
        dom_strat = egt.get_dominant_strategy()

        record = {
            "episode": ep,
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
            "td_updates": td_updates_this_ep,
            "cum_env_steps": cum_env_steps,
            "cum_td_updates": cum_td_updates,
            "seed": int(cfg.seed),
            "map_size": list(cfg.map_size),
            "max_steps": int(cfg.max_steps_per_episode),
            "fix_share_reward": bool(fix_share_reward),
            "functional_mask": bool(effective_functional_mask),
            "mask_mode": resolved_mask_mode,
            "max_env_steps": max_env_steps,
        }
        log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_f.flush()
        episodes_completed = ep + 1

        if (ep + 1) % cfg.log_every == 0:
            logger.info(
                f"ep={ep+1}/{cfg.num_episodes} RR={rescue_rate:.2%} "
                f"DR={death_rate:.2%} lam={lam:.3f} dom={dom_strat} "
                f"eps={marl.eps:.3f} rew={ep_reward_sum:.1f} "
                f"buf={len(buffer)} t={elapsed:.0f}s"
            )

        if next_ckpt_step is not None:
            do_checkpoint = False
            while cum_env_steps >= next_ckpt_step:
                do_checkpoint = True
                next_ckpt_step += int(checkpoint_interval_steps)
        else:
            do_checkpoint = (ep + 1) % checkpoint_interval == 0
        if do_checkpoint:
            save_checkpoint(marl, egt, ep + 1, save_dir, record, run_meta)
            # v21: EMA 平滑 best 选择
            # 只在最终阶段（全量伤员）跟踪 best 模型
            if cur_casualties >= cfg.num_casualties:
                # 更新 EMA（首次直接赋值，避免冷启动慢）
                if ema_rr == 0.0:
                    ema_rr = rescue_rate
                else:
                    ema_rr = 0.1 * rescue_rate + 0.9 * ema_rr
                # 用 EMA 作为 best 判据，过滤单次噪声
                if ema_rr > best_ema_rr:
                    best_ema_rr = ema_rr
                    best_rescue_rate = rescue_rate  # 记录对应单次 RR 供日志
                    import torch
                    best_path = save_dir / "best.pt"
                    torch.save({
                        "marl_state": marl.state_dict(),
                        "egt_state": egt.get_state_dict(),
                        "episode": ep + 1,
                        "rescue_rate": rescue_rate,
                        "ema_rescue_rate": ema_rr,
                        "run_meta": run_meta,
                    }, best_path)
                    logger.info(f"new best EMA-RR={ema_rr:.2%} (raw={rescue_rate:.2%}) -> {best_path}")

        if max_env_steps is not None and cum_env_steps >= max_env_steps:
            logger.info(
                f"reached max_env_steps={max_env_steps} at ep={ep+1} "
                f"(actual cum_env_steps={cum_env_steps})"
            )
            break

    log_f.close()
    # 终态 checkpoint（固定预算提前停止时使用实际完成的 episode 数）
    final_rescue_rate = locals().get("rescue_rate", best_rescue_rate)
    save_checkpoint(marl, egt, episodes_completed or cfg.num_episodes, save_dir,
                   {"final": True, "rescue_rate": final_rescue_rate}, run_meta)
    logger.info(f"training done. best_rescue_rate={best_rescue_rate:.2%}")

    # 自动生成 dashboard.png + summary.png
    try:
        from v2.utils.training_curve import load_records, plot_dashboard, plot_summary
        recs = load_records(save_dir / "training.jsonl")
        dash = save_dir / "dashboard.png"
        sm = save_dir / "summary.png"
        plot_dashboard(recs, dash, window=10, title="EGT-MARL v2 (auto)")
        plot_summary(recs, sm, window=10)
        logger.info(f"saved {dash}")
        logger.info(f"saved {sm}")
    except Exception as e:
        logger.warning(f"visualization skipped: {e}")

    return best_rescue_rate


def main():
    p = argparse.ArgumentParser()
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
    p.add_argument("--ema_alpha", type=float, default=None, help="EGT lambda EMA平滑系数，越小越稳定")
    p.add_argument("--max_steps_per_episode", type=int, default=None)
    p.add_argument("--checkpoint_interval", type=int, default=25)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--save_dir", type=str, default="./train_v2_out")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--egt_mode", type=str, default="dynamic",
                   choices=["dynamic", "fixed", "off"],
                   help="EGT 消融模式: dynamic=动态演化(默认), fixed=固定p=[1/3,1/3,1/3]λ=0.5, off=信号置零")
    # E1: α 系统扫描（reward shaping 通路）
    p.add_argument("--fairness_alpha", type=float, default=0.0,
                   help="团队级公平性奖励权重 α（0=无 shaping，>0 启用 shaping）")
    p.add_argument("--fairness_mode", type=str, default="none",
                   choices=["none", "per_step", "episode_end"],
                   help="fairness reward 注入方式: none=不注入, per_step=每步注入(I1风格), episode_end=集末注入(I2/I3风格)")
    # E2: FDM controlled ablation
    p.add_argument("--functional_mask", type=int, default=1, choices=[0, 1],
                   help="功能分化掩码开关: 1=启用(默认), 0=禁用(用于 controlled ablation)")
    p.add_argument("--fix_share_reward", action="store_true", default=False,
                   help="修补版 SHARE 奖励：仅在接收方缺该资源时给分，防止来回倒物资刷分")
    p.add_argument("--final_phase_only", action="store_true", default=False,
                   help="只训练最终课程阶段（15 agents/50 casualties），从 episode 0 "
                        "以 run seed 全新初始化网络与 buffer")
    p.add_argument("--mask_mode", type=str, default=None, choices=list(MASK_MODES),
                   help="显式 mask 模式（覆盖 --functional_mask）：base/base_noshare/"
                        "fdm/fdm_no_rescond/fdm_no_type")
    p.add_argument("--max_env_steps", type=int, default=None,
                   help="固定环境步数预算（达到后在 episode 边界停止）")
    p.add_argument("--checkpoint_interval_steps", type=int, default=None,
                   help="按环境步数网格保存 checkpoint/更新 EMA-best（固定预算公平对照用）")
    args = p.parse_args()

    # 训练脚本自己的参数（不在 TrainingConfig）
    script_args = {
        "checkpoint_interval": args.checkpoint_interval,
        "log_every": args.log_every,
    }

    # 算法超参（传到 TrainingConfig）
    algo_args = {
        k: v for k, v in vars(args).items()
        if v is not None
        and k not in ("save_dir", "resume", "checkpoint_interval", "log_every",
                       "egt_mode", "fairness_alpha", "fairness_mode",
                       "functional_mask", "fix_share_reward", "final_phase_only",
                       "mask_mode", "max_env_steps", "checkpoint_interval_steps")
    }
    cfg = TrainingConfig(**algo_args)
    save_dir = Path(args.save_dir)

    logger.info("=" * 60)
    logger.info("Training v2 (DisasterSim v2 + EGT v2 + MARL v2)")
    logger.info(f"  num_episodes={cfg.num_episodes}  num_agents={cfg.num_agents}  "
                f"num_casualties={cfg.num_casualties}")
    logger.info(f"  obs_dim={DEFAULT_OBS_SPEC.dim}  action_dim={ACTION_DIM}")
    logger.info(f"  save_dir={save_dir}")
    logger.info(f"  checkpoint_interval={args.checkpoint_interval}")
    logger.info(f"  egt_mode={args.egt_mode}")
    logger.info(f"  fairness_alpha={args.fairness_alpha}  fairness_mode={args.fairness_mode}")
    logger.info(f"  functional_mask={bool(args.functional_mask)}  mask_mode={args.mask_mode}")
    logger.info(f"  final_phase_only={bool(args.final_phase_only)}")
    logger.info(f"  max_env_steps={args.max_env_steps}  "
                f"checkpoint_interval_steps={args.checkpoint_interval_steps}")
    logger.info("=" * 60)

    train(cfg, save_dir, resume=args.resume,
          checkpoint_interval=args.checkpoint_interval,
          log_every=args.log_every,
          egt_mode=args.egt_mode,
          fairness_alpha=args.fairness_alpha,
          fairness_mode=args.fairness_mode,
          functional_mask=bool(args.functional_mask),
          fix_share_reward=args.fix_share_reward,
          final_phase_only=args.final_phase_only,
          mask_mode=args.mask_mode,
          max_env_steps=args.max_env_steps,
          checkpoint_interval_steps=args.checkpoint_interval_steps)


if __name__ == "__main__":
    main()