"""对 SOTA 基线对比做 seed 级配对统计检验。

参考：
- Henderson et al., "Deep RL That Matters", AAAI 2018 —— 推荐 seed 级配对 t-test。
- n=3 seeds 配对 t-test + Bonferroni 校正 + Cohen's d 效应量。

输出：
  - analysis_action_dist/statistical_tests.json   机器可读
  - analysis_action_dist/statistical_tests.txt    人类可读表格
"""
from __future__ import annotations
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy import stats


BASE = Path(__file__).resolve().parents[3]
OUT_DIR = BASE / "analysis_action_dist"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 算法 -> {seed: rr}，数据来源 sota_comparison_summary.json 的 details
ALGO_DATA = {
    "QMIX (EGT dyn)": {
        42: {"greedy": 0.6176, "eps": 0.7900},
        43: {"greedy": 0.7172, "eps": 0.8350},
        44: {"greedy": 0.6242, "eps": 0.8066},
    },
    "QMIX (EGT fix)": {
        42: {"greedy": 0.7642, "eps": 0.8380},
        43: {"greedy": 0.7326, "eps": 0.8516},
        44: {"greedy": 0.7256, "eps": 0.8376},
    },
    "QMIX (EGT off)": {
        42: {"greedy": 0.6176, "eps": 0.7900},
        43: {"greedy": 0.7130, "eps": 0.8222},
        44: {"greedy": 0.6176, "eps": 0.7900},
    },
    "WQMIX": {
        42: {"greedy": 0.6176, "eps": 0.7900},
        43: {"greedy": 0.6506, "eps": 0.8048},
        44: {"greedy": 0.6176, "eps": 0.7900},
    },
    "QPLEX": {
        42: {"greedy": 0.5958, "eps": 0.6688},
        43: {"greedy": 0.3870, "eps": 0.5946},
        44: {"greedy": 0.6012, "eps": 0.7506},
    },
}

# 启发式基线（单次评估，无 seed 配对，仅作参考阈值，不参与配对检验）
HEURISTIC = {
    "Random": 0.5532,
    "strict_treat": 0.5648,
}

SEEDS = [42, 43, 44]
ALPHA = 0.05

# 以 QMIX (EGT fix) 为参照（论文主推方法），与其它算法做配对检验
REFERENCE = "QMIX (EGT fix)"
COMPARISONS = [
    ("QMIX (EGT fix)", "QMIX (EGT dyn)"),
    ("QMIX (EGT fix)", "QMIX (EGT off)"),
    ("QMIX (EGT fix)", "WQMIX"),
    ("QMIX (EGT fix)", "QPLEX"),
    # 额外探索性比较（EGT 消融内部）
    ("QMIX (EGT dyn)", "QMIX (EGT off)"),
    ("WQMIX", "QPLEX"),
]


def cohens_d_paired(x, y):
    """配对样本 Cohen's d：d = mean(diff) / std(diff, ddof=1)。"""
    diff = np.array(x) - np.array(y)
    sd = diff.std(ddof=1)
    if sd == 0:
        return float("inf") if diff.mean() != 0 else 0.0
    return float(diff.mean() / sd)


def effect_size_label(d):
    """Cohen's d 效应量标签（绝对值）。"""
    a = abs(d)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


def paired_test(a_vals, b_vals):
    """返回配对 t-test + Wilcoxon + Cohen's d。"""
    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    diff = a - b
    n = len(diff)

    # 配对 t-test
    if diff.std(ddof=1) == 0:
        # 所有差值为 0 或常数
        if diff.mean() == 0:
            t_stat, p_t = float("nan"), 1.0
        else:
            t_stat, p_t = float("inf"), 0.0
    else:
        t_stat, p_t = stats.ttest_rel(a, b)

    # Wilcoxon signed-rank（n>=3 可用，但 n=3 时 precision 很低）
    try:
        if np.all(diff == 0):
            w_stat, p_w = float("nan"), 1.0
        else:
            w_stat, p_w = stats.wilcoxon(a, b, alternative="two-sided")
    except ValueError:
        w_stat, p_w = float("nan"), float("nan")

    d = cohens_d_paired(a, b)
    return {
        "n": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)),
        "t_stat": float(t_stat) if not np.isnan(t_stat) else None,
        "p_ttest": float(p_t),
        "wilcoxon_w": float(w_stat) if not np.isnan(w_stat) else None,
        "p_wilcoxon": float(p_w) if not np.isnan(p_w) else None,
        "cohens_d": d,
        "effect_size": effect_size_label(d),
    }


def main():
    n_comparisons = len(COMPARISONS) * 2  # greedy + eps
    bonferroni_alpha = ALPHA / n_comparisons

    results = {}
    for policy in ["greedy", "eps"]:
        results[policy] = {}
        for algo_a, algo_b in COMPARISONS:
            a_vals = [ALGO_DATA[algo_a][s][policy] for s in SEEDS]
            b_vals = [ALGO_DATA[algo_b][s][policy] for s in SEEDS]
            r = paired_test(a_vals, b_vals)
            r["algo_a"] = algo_a
            r["algo_b"] = algo_b
            r["policy"] = policy
            r["significant_after_bonferroni"] = (
                r["p_ttest"] < bonferroni_alpha if r["p_ttest"] is not None else False
            )
            results[policy][f"{algo_a} vs {algo_b}"] = r

    # ===== 保存 JSON =====
    out_json = OUT_DIR / "statistical_tests.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "method": "paired t-test (scipy.stats.ttest_rel) + Wilcoxon signed-rank + Cohen's d",
            "n_seeds": 3,
            "seeds": SEEDS,
            "reference": REFERENCE,
            "alpha": ALPHA,
            "n_comparisons": n_comparisons,
            "bonferroni_alpha": bonferroni_alpha,
            "results": results,
            "heuristic_baselines_single_run": HEURISTIC,
        }, f, ensure_ascii=False, indent=2)
    print(f"[JSON] {out_json}")

    # ===== 打印人类可读表格 =====
    lines = []
    lines.append("=" * 110)
    lines.append("Statistical Significance Tests (seed-level paired, n=3 seeds)")
    lines.append("Method: paired t-test + Wilcoxon signed-rank + Cohen's d")
    lines.append(f"Bonferroni-corrected alpha = {bonferroni_alpha:.4f} "
                 f"({n_comparisons} comparisons, original alpha={ALPHA})")
    lines.append("=" * 110)

    for policy, label in [("greedy", "Greedy RR"), ("eps", "ε-greedy RR")]:
        lines.append(f"\n--- {label} ---")
        lines.append(f"{'Comparison':<42} {'Δmean':>8} {'t':>8} {'p(t)':>10} "
                     f"{'p(Wilcox)':>10} {'Cohen d':>9} {'Effect':>11} {'Sig( Bonf)':>10}")
        lines.append("-" * 110)
        for key, r in results[policy].items():
            t_str = f"{r['t_stat']:.3f}" if r['t_stat'] is not None else "N/A"
            pw_str = f"{r['p_wilcoxon']:.4f}" if r['p_wilcoxon'] is not None else "N/A"
            sig = "YES" if r["significant_after_bonferroni"] else "no"
            lines.append(
                f"{key:<42} {r['mean_diff']:>+8.4f} {t_str:>8} "
                f"{r['p_ttest']:>10.4f} {pw_str:>10} {r['cohens_d']:>+9.3f} "
                f"{r['effect_size']:>11} {sig:>10}"
            )

    lines.append("\n" + "=" * 110)
    lines.append("Notes:")
    lines.append("1. Δmean = mean(A - B) across 3 seeds (positive: A > B).")
    lines.append("2. Cohen's d: |d|<0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >=0.8 large.")
    lines.append("3. Wilcoxon p-value with n=3 has very low power; t-test is the primary test.")
    lines.append("4. 'Sig(Bonf)' = p(t-test) < Bonferroni-corrected alpha.")
    lines.append("5. Heuristic baselines (single run, no seeds) are NOT included in paired tests:")
    for name, rr in HEURISTIC.items():
        lines.append(f"   - {name}: greedy RR = {rr:.4f}")
    lines.append("=" * 110)

    text = "\n".join(lines)
    print(text)
    out_txt = OUT_DIR / "statistical_tests.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\n[TXT] {out_txt}")


if __name__ == "__main__":
    main()
