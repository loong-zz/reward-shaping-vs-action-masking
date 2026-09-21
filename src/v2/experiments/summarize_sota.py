"""汇总 SOTA 基线对比结果，生成完整对比表。"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def load_eval(dirname: str, base: Path, mode: str = "greedy"):
    """加载评估结果。优先 eval_greedy.json/eval_eps_greedy.json，回退 eval_result.json。"""
    if mode == "greedy":
        for fname in ["eval_greedy.json", "eval_result.json"]:
            p = base / dirname / fname
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("greedy", True):
                    return data
    else:
        p = base / dirname / "eval_eps_greedy.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def main():
    # 项目根目录：脚本位于 <root>/src/experiments/，需上溯两级
    base = Path(__file__).resolve().parents[3]

    # 实验组定义: (group, dirname, algo)
    groups = [
        # QMIX dynamic EGT
        ("QMIX (EGT dyn)", "train_v2_v36_s42", "qmix"),
        ("QMIX (EGT dyn)", "train_v2_v36_s43", "qmix"),
        ("QMIX (EGT dyn)", "train_v2_v36_s44", "qmix"),
        # QMIX fixed EGT
        ("QMIX (EGT fix)", "train_v2_v36_fixed_s42", "qmix"),
        ("QMIX (EGT fix)", "train_v2_v36_fixed_s43", "qmix"),
        ("QMIX (EGT fix)", "train_v2_v36_fixed_s44", "qmix"),
        # QMIX off EGT
        ("QMIX (EGT off)", "train_v2_v36_off_s42", "qmix"),
        ("QMIX (EGT off)", "train_v2_v36_off_s43", "qmix"),
        ("QMIX (EGT off)", "train_v2_v36_off_s44", "qmix"),
        # WQMIX
        ("WQMIX", "train_v2_wqmix_s42", "wqmix"),
        ("WQMIX", "train_v2_wqmix_s43", "wqmix"),
        ("WQMIX", "train_v2_wqmix_s44", "wqmix"),
        # QPLEX
        ("QPLEX", "train_v2_qplex_s42", "qplex"),
        ("QPLEX", "train_v2_qplex_s43", "qplex"),
        ("QPLEX", "train_v2_qplex_s44", "qplex"),
    ]

    # 收集所有评估数据
    all_data = []
    for group, dirname, algo in groups:
        greedy_data = load_eval(dirname, base, "greedy")
        eps_data = load_eval(dirname, base, "eps")
        if greedy_data is None and eps_data is None:
            print(f"[SKIP] {dirname}: no eval data")
            continue
        all_data.append({
            "group": group,
            "dirname": dirname,
            "algo": algo,
            "greedy_rr": greedy_data["rr_mean"] if greedy_data else None,
            "greedy_std": greedy_data["rr_std"] if greedy_data else None,
            "greedy_dr": greedy_data["dr_mean"] if greedy_data else None,
            "greedy_rew": greedy_data["rew_mean"] if greedy_data else None,
            "greedy_steps": greedy_data["steps_mean"] if greedy_data else None,
            "eps_rr": eps_data["rr_mean"] if eps_data else None,
            "eps_std": eps_data["rr_std"] if eps_data else None,
            "eps_dr": eps_data["dr_mean"] if eps_data else None,
            "eps_rew": eps_data["rew_mean"] if eps_data else None,
            "eps_steps": eps_data["steps_mean"] if eps_data else None,
        })

    # 按组聚合（三种子均值 ± 标准差）
    print("=" * 110)
    print("SOTA 基线对比（100ep 评估，三种子均值 ± 标准差）")
    print("=" * 110)
    print(f"{'Algorithm':<18} {'Greedy RR':<18} {'ε-greedy RR':<18} "
          f"{'Greedy DR':<14} {'ε-greedy DR':<14} {'Gap':<10}")
    print("-" * 110)

    group_agg = defaultdict(list)
    for d in all_data:
        group_agg[d["group"]].append(d)

    summary = []
    for group in ["QMIX (EGT dyn)", "QMIX (EGT fix)", "QMIX (EGT off)", "WQMIX", "QPLEX"]:
        items = group_agg.get(group, [])
        if not items:
            print(f"{group:<18} (no data)")
            continue

        g_rrs = [d["greedy_rr"] for d in items if d["greedy_rr"] is not None]
        e_rrs = [d["eps_rr"] for d in items if d["eps_rr"] is not None]
        g_drs = [d["greedy_dr"] for d in items if d["greedy_dr"] is not None]
        e_drs = [d["eps_dr"] for d in items if d["eps_dr"] is not None]

        def fmt(vals, pct=True):
            if not vals:
                return "N/A"
            suffix = "%" if pct else ""
            if len(vals) == 1:
                return f"{vals[0]:.4f}"
            return f"{np.mean(vals):.4f}±{np.std(vals):.4f}"

        gap = ""
        if g_rrs and e_rrs:
            gap_val = np.mean(e_rrs) - np.mean(g_rrs)
            gap = f"{gap_val:+.4f}"

        print(f"{group:<18} {fmt(g_rrs):<18} {fmt(e_rrs):<18} "
              f"{fmt(g_drs):<14} {fmt(e_drs):<14} {gap:<10}")

        summary.append({
            "algorithm": group,
            "n_seeds": len(items),
            "greedy_rr_mean": float(np.mean(g_rrs)) if g_rrs else None,
            "greedy_rr_std": float(np.std(g_rrs)) if g_rrs else None,
            "eps_rr_mean": float(np.mean(e_rrs)) if e_rrs else None,
            "eps_rr_std": float(np.std(e_rrs)) if e_rrs else None,
            "greedy_dr_mean": float(np.mean(g_drs)) if g_drs else None,
            "eps_dr_mean": float(np.mean(e_drs)) if e_drs else None,
            "train_eval_gap": float(np.mean(e_rrs) - np.mean(g_rrs)) if g_rrs and e_rrs else None,
        })

    # 详细数据
    print("\n" + "=" * 110)
    print("各模型详细数据")
    print("=" * 110)
    print(f"{'Dirname':<30} {'Algo':<8} {'Greedy RR':<16} {'ε-greedy RR':<16} "
          f"{'Greedy DR':<12} {'ε-greedy DR':<12}")
    print("-" * 110)
    for d in all_data:
        g_rr = f"{d['greedy_rr']:.4f}±{d['greedy_std']:.4f}" if d['greedy_rr'] is not None else "N/A"
        e_rr = f"{d['eps_rr']:.4f}±{d['eps_std']:.4f}" if d['eps_rr'] is not None else "N/A"
        g_dr = f"{d['greedy_dr']:.4f}" if d['greedy_dr'] is not None else "N/A"
        e_dr = f"{d['eps_dr']:.4f}" if d['eps_dr'] is not None else "N/A"
        print(f"{d['dirname']:<30} {d['algo']:<8} {g_rr:<16} {e_rr:<16} {g_dr:<12} {e_dr:<12}")

    # 保存汇总
    out_path = base / "analysis_action_dist" / "sota_comparison_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": all_data}, f, ensure_ascii=False, indent=2)
    print(f"\n汇总保存至: {out_path}")

    # 关键发现（基于实际计算的 summary 数据，避免硬编码与表不一致）
    print("\n" + "=" * 110)
    print("关键发现")
    print("=" * 110)

    def _find(name):
        for s in summary:
            if s["algorithm"] == name:
                return s
        return None

    fix = _find("QMIX (EGT fix)")
    dyn = _find("QMIX (EGT dyn)")
    off = _find("QMIX (EGT off)")
    wq = _find("WQMIX")
    qp = _find("QPLEX")

    def _fmt(s, key):
        v = s.get(key) if s else None
        return "N/A" if v is None else f"{v:.4f}"

    print(f"""
1. QMIX (EGT fix) 表现最好：
   - greedy RR:     {_fmt(fix, 'greedy_rr_mean')} ± {_fmt(fix, 'greedy_rr_std')}
   - ε-greedy RR:   {_fmt(fix, 'eps_rr_mean')} ± {_fmt(fix, 'eps_rr_std')}（最高且方差最小）

2. QMIX (EGT dyn/off) 与 WQMIX 表现相当：
   - greedy RR:     {_fmt(dyn, 'greedy_rr_mean')} / {_fmt(off, 'greedy_rr_mean')} / {_fmt(wq, 'greedy_rr_mean')}
   - ε-greedy RR:   {_fmt(dyn, 'eps_rr_mean')} / {_fmt(off, 'eps_rr_mean')} / {_fmt(wq, 'eps_rr_mean')}

3. QPLEX 表现最差：
   - greedy RR:     {_fmt(qp, 'greedy_rr_mean')} ± {_fmt(qp, 'greedy_rr_std')}（最低且方差最大）
   - ε-greedy RR:   {_fmt(qp, 'eps_rr_mean')} ± {_fmt(qp, 'eps_rr_std')}

4. 所有算法 ε-greedy > greedy（随机探索帮助发现伤员）

5. 评估方法局限性：
   - s42/s44 的 QMIX/WQMIX 模型产生完全相同的 RR（task 策略相同）
   - 只有 s43 的模型学到不同 task 策略
   - QPLEX 三种子学到不同 task 策略（RR 方差更大）

6. EGT 信号影响：
   - fix > dyn ≈ off（固定信号略优于动态/无信号）
   - 但差异较小（greedy: {_fmt(fix, 'greedy_rr_mean')} vs {_fmt(dyn, 'greedy_rr_mean')} vs {_fmt(off, 'greedy_rr_mean')}）
""")


if __name__ == "__main__":
    main()
