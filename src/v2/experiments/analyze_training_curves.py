"""分析各算法训练曲线，提取收敛速度、样本效率、最终性能指标。

只读取 training.jsonl，不加载模型，不竞争 CPU。
用于对比 QMIX / WQMIX / QPLEX 的训练动态。
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def load_records(jsonl_path: Path):
    """加载 training.jsonl 的所有记录。"""
    records = []
    if not jsonl_path.exists():
        return records
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def smooth(values, window=10):
    """移动平均平滑。"""
    if len(values) < window:
        return values
    arr = np.array(values, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid").tolist()


def find_convergence_episode(records, threshold=0.8, window=10, min_eps=5):
    """找到首次连续 window 个 episode 平滑 RR >= threshold 的 episode。

    Args:
        records: 训练记录列表
        threshold: 收敛阈值（RR）
        window: 连续达标窗口
        min_eps: 至少评估这么多 episode 才算
    Returns:
        episode 索引（1-based），未收敛返回 None
    """
    if len(records) < min_eps:
        return None
    rrs = [r.get("rescue_rate", 0.0) for r in records]
    smoothed = smooth(rrs, window)
    if len(smoothed) < window:
        return None
    # smoothed[i] 对应原 records[i + window - 1]（窗口右端）
    consecutive = 0
    for i, srr in enumerate(smoothed):
        if srr >= threshold:
            consecutive += 1
            if consecutive >= window:
                return i + 1  # 1-based episode index（窗口右端）
        else:
            consecutive = 0
    return None


def compute_metrics(records, algo_name):
    """计算训练曲线指标。"""
    if not records:
        return {"algo": algo_name, "error": "no records"}

    rrs = [r.get("rescue_rate", 0.0) for r in records]
    rewards = [r.get("reward_sum", 0.0) for r in records]
    losses = [r.get("loss", None) for r in records if r.get("loss") is not None]

    # 过滤掉课程切换前的阶段（只看最终阶段 num_agents=15, num_casualties=50）
    final_phase = [r for r in records
                   if r.get("num_agents", 0) == 15 and r.get("num_casualties", 0) == 50]
    if final_phase:
        final_rrs = [r.get("rescue_rate", 0.0) for r in final_phase]
        final_rewards = [r.get("reward_sum", 0.0) for r in final_phase]
    else:
        final_rrs = rrs
        final_rewards = rewards

    # 收敛速度：在 final_phase 上找首次达到 RR>=阈值（平滑后），避免课程切换干扰
    # 用 final_phase 的记录序号作为 episode 索引基础
    conv_ep_08 = find_convergence_episode(final_phase, threshold=0.8, window=10)
    conv_ep_06 = find_convergence_episode(final_phase, threshold=0.6, window=10)

    # 样本效率：达到 RR=0.8 所需的总步数（含 final_phase 前的累计步数）
    conv_steps_08 = None
    if conv_ep_08 is not None and final_phase:
        # final_phase 是 records 的连续尾段，找到起始索引
        start_idx = 0
        for i, r in enumerate(records):
            if r is final_phase[0]:
                start_idx = i
                break
        pre_phase_steps = sum(r.get("steps", 0) for r in records[:start_idx])
        # final_phase 内到达收敛点的步数（conv_ep_08 是 1-based 窗口右端）
        conv_idx = min(conv_ep_08, len(final_phase))
        conv_steps_08 = pre_phase_steps + sum(r.get("steps", 0) for r in final_phase[:conv_idx])

    # 最终性能：最后 50ep 平均
    last_n = min(50, len(final_rrs))
    final_rr_mean = float(np.mean(final_rrs[-last_n:])) if final_rrs else 0.0
    final_rr_std = float(np.std(final_rrs[-last_n:])) if final_rrs else 0.0
    final_rew_mean = float(np.mean(final_rewards[-last_n:])) if final_rewards else 0.0

    # 峰值
    peak_rr = float(max(rrs)) if rrs else 0.0
    peak_ep = rrs.index(max(rrs)) + 1 if rrs else 0

    # 总训练步数（样本效率）
    total_steps = sum(r.get("steps", 0) for r in records)
    total_episodes = len(records)

    # 第一阶段（warmup）结束时的 RR
    warmup_end_rr = None
    for r in records:
        if r.get("num_agents", 0) == 5:
            continue
        warmup_end_rr = r.get("rescue_rate", 0.0)
        break  # 第一个非 warmup 记录

    return {
        "algo": algo_name,
        "total_episodes": total_episodes,
        "total_steps": total_steps,
        "peak_rr": round(peak_rr, 4),
        "peak_episode": peak_ep,
        "conv_ep_rr06": conv_ep_06,
        "conv_ep_rr08": conv_ep_08,
        "conv_steps_rr08": conv_steps_08,
        "final_rr_mean": round(final_rr_mean, 4),
        "final_rr_std": round(final_rr_std, 4),
        "final_rew_mean": round(final_rew_mean, 2),
        "warmup_end_rr": round(warmup_end_rr, 4) if warmup_end_rr is not None else None,
    }


def main():
    # 项目根目录：脚本位于 <root>/src/experiments/，需上溯两级
    base = Path(__file__).resolve().parents[3]

    # 实验组定义
    groups = [
        # QMIX (v36 dynamic EGT) 三种子
        ("QMIX_dyn", "train_v2_v36_s42", "qmix"),
        ("QMIX_dyn", "train_v2_v36_s43", "qmix"),
        ("QMIX_dyn", "train_v2_v36_s44", "qmix"),
        # QMIX (v36 fixed EGT) 三种子
        ("QMIX_fix", "train_v2_v36_fixed_s42", "qmix"),
        ("QMIX_fix", "train_v2_v36_fixed_s43", "qmix"),
        ("QMIX_fix", "train_v2_v36_fixed_s44", "qmix"),
        # QMIX (v36 off EGT) 三种子
        ("QMIX_off", "train_v2_v36_off_s42", "qmix"),
        ("QMIX_off", "train_v2_v36_off_s43", "qmix"),
        ("QMIX_off", "train_v2_v36_off_s44", "qmix"),
        # WQMIX 三种子
        ("WQMIX", "train_v2_wqmix_s42", "wqmix"),
        ("WQMIX", "train_v2_wqmix_s43", "wqmix"),
        ("WQMIX", "train_v2_wqmix_s44", "wqmix"),
        # QPLEX 三种子
        ("QPLEX", "train_v2_qplex_s42", "qplex"),
        ("QPLEX", "train_v2_qplex_s43", "qplex"),
        ("QPLEX", "train_v2_qplex_s44", "qplex"),
    ]

    all_metrics = []
    for group, dirname, algo in groups:
        jsonl = base / dirname / "training.jsonl"
        records = load_records(jsonl)
        if not records:
            print(f"[SKIP] {dirname}: no records")
            continue
        m = compute_metrics(records, f"{group}/{dirname}")
        m["group"] = group
        m["dirname"] = dirname
        all_metrics.append(m)

    # 按 group 聚合
    print("\n" + "=" * 120)
    print("训练曲线分析（按算法分组，三种子均值 ± 标准差；Conv 仅统计 final_phase=15agents/50casualties）")
    print("=" * 120)
    print(f"{'Group':<12} {'N':<4} {'Episodes':<12} {'Peak RR':<12} {'Peak Ep':<10} "
          f"{'Conv@0.6':<12} {'Conv@0.8':<12} {'ConvSteps@0.8':<16} {'Final RR':<14} {'Final Rew':<10}")
    print("-" * 120)

    group_agg = defaultdict(list)
    for m in all_metrics:
        if "error" in m:
            continue
        group_agg[m["group"]].append(m)

    summary_agg = []
    for group in ["QMIX_dyn", "QMIX_fix", "QMIX_off", "WQMIX", "QPLEX"]:
        items = group_agg.get(group, [])
        if not items:
            print(f"{group:<12} (no data)")
            continue
        n = len(items)
        conv06 = [m["conv_ep_rr06"] for m in items if m["conv_ep_rr06"]]
        conv08 = [m["conv_ep_rr08"] for m in items if m["conv_ep_rr08"]]
        conv_steps = [m["conv_steps_rr08"] for m in items if m["conv_steps_rr08"] is not None]
        final_rrs = [m["final_rr_mean"] for m in items]
        final_rews = [m["final_rew_mean"] for m in items]
        peak_rrs = [m["peak_rr"] for m in items]
        peak_eps = [m["peak_episode"] for m in items]
        total_eps = [m["total_episodes"] for m in items]

        def fmt_mean_std(vals):
            if not vals:
                return "N/A"
            if len(vals) == 1:
                return f"{vals[0]:.4f}"
            return f"{np.mean(vals):.4f}±{np.std(vals):.4f}"

        def fmt_int(vals):
            if not vals:
                return "N/A"
            if len(vals) == 1:
                return f"{vals[0]}"
            return f"{np.mean(vals):.0f}±{np.std(vals):.0f}"

        conv06_str = f"{np.mean(conv06):.0f}±{np.std(conv06):.0f}" if conv06 else "N/A"
        conv08_str = f"{np.mean(conv08):.0f}±{np.std(conv08):.0f}" if conv08 else "N/A"
        conv_steps_str = f"{np.mean(conv_steps):.0f}±{np.std(conv_steps):.0f}" if conv_steps else "N/A"

        print(f"{group:<12} {n:<4} "
              f"{fmt_int(total_eps):<12} "
              f"{fmt_mean_std(peak_rrs):<12} "
              f"{fmt_int(peak_eps):<10} "
              f"{conv06_str:<12} "
              f"{conv08_str:<12} "
              f"{conv_steps_str:<16} "
              f"{fmt_mean_std(final_rrs):<14} "
              f"{fmt_mean_std(final_rews):<10}")

        summary_agg.append({
            "group": group,
            "n_seeds": n,
            "peak_rr_mean": float(np.mean(peak_rrs)) if peak_rrs else None,
            "peak_rr_std": float(np.std(peak_rrs)) if peak_rrs else None,
            "conv_ep_rr08_mean": float(np.mean(conv08)) if conv08 else None,
            "conv_ep_rr08_std": float(np.std(conv08)) if conv08 else None,
            "conv_steps_rr08_mean": float(np.mean(conv_steps)) if conv_steps else None,
            "conv_steps_rr08_std": float(np.std(conv_steps)) if conv_steps else None,
            "final_rr_mean": float(np.mean(final_rrs)) if final_rrs else None,
            "final_rr_std": float(np.std(final_rrs)) if final_rrs else None,
            "converged_seeds": len(conv08),
            "total_seeds": n,
        })

    # 保存详细结果 + 聚合 summary
    out_path = base / "analysis_action_dist" / "training_curves_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_agg, "details": all_metrics}, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果保存至: {out_path}")

    # 打印每个模型的详细数据
    print("\n" + "=" * 110)
    print("各模型详细数据")
    print("=" * 110)
    print(f"{'Dirname':<30} {'Group':<12} {'Ep':<6} {'Peak':<8} {'Conv@0.6':<10} "
          f"{'Conv@0.8':<10} {'ConvSteps':<12} {'Final RR':<10} {'Final Rew':<10}")
    print("-" * 110)
    for m in all_metrics:
        if "error" in m:
            print(f"{m.get('algo','?'):<30} ERROR")
            continue
        print(f"{m['dirname']:<30} {m['group']:<12} {m['total_episodes']:<6} "
              f"{m['peak_rr']:<8.4f} "
              f"{str(m['conv_ep_rr06']):<10} "
              f"{str(m['conv_ep_rr08']):<10} "
              f"{str(m.get('conv_steps_rr08')):<12} "
              f"{m['final_rr_mean']:<10.4f} "
              f"{m['final_rew_mean']:<10.2f}")


if __name__ == "__main__":
    main()
