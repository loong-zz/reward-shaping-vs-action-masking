"""
statistical_tests_e1_e2.py —— E1/E2 统计显著性检验（论文 v2 P0-1）

方法（与 v1 框架一致）：
- 配对 t-test (scipy.stats.ttest_rel，按 seed 配对)
- Wilcoxon signed-rank（n=3 时最小 p=0.25，仅作参考）
- Paired Cohen's d_z = mean(diff) / std(diff)
- Bonferroni 分族校正

检验族设计：
- 族 1（H1, E1 greedy）: α=0 基线 vs 其余 9 个 α → 9 对比，α_Bon = 0.05/9
- 族 2（H1, E1 ε-greedy）: 同上 → 9 对比
- 族 3（H2, E2 greedy）: FDM on vs off × 3 EGT + pooled(n=9) → 4 对比，α_Bon = 0.05/4
- 族 4（H2, E2 ε-greedy）: 同上 → 4 对比
- 族 5（探索性, E2 FDM on 内 EGT 序）: off vs fixed / off vs dyn / fixed vs dyn → 3 对比，不做校正（明确标记探索性）

数据来源：train_v2_e1_a{α}_s{seed} 与 train_v2_e2_{fdm|fdmoff}_{egt}_s{seed} 的
eval_greedy.json / eval_eps_greedy.json 中的 rr_mean（每 seed 100 回合均值）。

用法:
    python -m experiments.statistical_tests_e1_e2
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
SEEDS = [42, 43, 44]
E1_ALPHAS = ["0.0", "0.05", "0.1", "0.3", "0.5", "1.0", "2.0", "3.0", "4.0", "5.0"]
E2_GROUPS = ["fdmon", "fdmoff"]
E2_EGTS = ["dynamic", "fixed", "off"]
MODES = {"greedy": "eval_greedy.json", "eps": "eval_eps_greedy.json"}


# ============================================================
# 数据收集
# ============================================================
def load_rr(run_dir: Path, mode_file: str) -> float:
    with open(run_dir / mode_file, "r", encoding="utf-8") as f:
        return json.load(f)["rr_mean"]


def collect_e1(mode_file: str) -> dict[str, list[float]]:
    """E1: {alpha_str: [rr_s42, rr_s43, rr_s44]}"""
    data = {}
    for a in E1_ALPHAS:
        vals = []
        for s in SEEDS:
            d = ROOT / f"train_v2_e1_a{a}_s{s}"
            vals.append(load_rr(d, mode_file))
        data[a] = vals
    return data


def collect_e2(mode_file: str) -> dict[str, list[float]]:
    """E2: {'fdmon_dynamic': [...], ...}"""
    data = {}
    for g in E2_GROUPS:
        for e in E2_EGTS:
            vals = []
            for s in SEEDS:
                d = ROOT / f"train_v2_e2_{g}_{e}_s{s}"
                vals.append(load_rr(d, mode_file))
            data[f"{g}_{e}"] = vals
    return data


# ============================================================
# 检验工具
# ============================================================
def paired_test(x: list[float], y: list[float]) -> dict:
    """x vs y 按 seed 配对。返回 Δmean、t-test p、Wilcoxon p、Cohen's d_z。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    diff = x - y
    n = len(diff)
    out = {"n": n, "mean_x": float(np.mean(x)), "mean_y": float(np.mean(y)),
           "delta_mean": float(np.mean(diff))}

    # 配对 t-test
    if np.allclose(diff.std(ddof=1), 0.0):
        out["p_ttest"] = 1.0 if np.allclose(diff, 0.0) else 0.0
    else:
        out["p_ttest"] = float(stats.ttest_rel(x, y).pvalue)

    # Wilcoxon（n=3 最小双侧 p=0.25；差值全零时无法计算）
    try:
        if np.allclose(diff, 0.0):
            out["p_wilcoxon"] = 1.0
        else:
            out["p_wilcoxon"] = float(stats.wilcoxon(x, y).pvalue)
    except Exception:
        out["p_wilcoxon"] = None

    # Paired Cohen's d_z
    sd = float(diff.std(ddof=1))
    out["cohen_dz"] = float(np.mean(diff) / sd) if sd > 1e-12 else float("inf") if abs(np.mean(diff)) > 1e-12 else 0.0
    return out


def fmt_row(label: str, r: dict, bonf: float) -> dict:
    sig = "YES" if r["p_ttest"] < bonf else "no"
    d = r["cohen_dz"]
    d_str = "inf" if np.isinf(d) else f"{d:+.2f}"
    return {
        "comparison": label, "delta_mean": round(r["delta_mean"], 4),
        "p_ttest": round(r["p_ttest"], 4),
        "p_wilcoxon": None if r["p_wilcoxon"] is None else round(r["p_wilcoxon"], 3),
        "cohen_dz": d_str, "sig_bonferroni": sig,
    }


# ============================================================
# 主流程
# ============================================================
def main():
    results = {"raw_data": {}, "families": []}

    for mode, mode_file in MODES.items():
        # ---------- E1 ----------
        e1 = collect_e1(mode_file)
        results["raw_data"][f"e1_{mode}"] = e1
        base = e1["0.0"]
        rows = []
        for a in E1_ALPHAS[1:]:
            r = paired_test(e1[a], base)
            rows.append(fmt_row(f"α={a} vs α=0.0", r, bonf=0.05 / 9))
        # 补充坍缩区关键对比
        r = paired_test(e1["5.0"], e1["4.0"])
        rows.append(fmt_row("α=5.0 vs α=4.0", r, bonf=0.05 / 9))
        results["families"].append({
            "family": f"族1/2-{'E1_'+mode}", "description": "α=0 基线 vs 各 α（Bonferroni α=0.05/9=0.0056）",
            "rows": rows})

        # ---------- E2 ----------
        e2 = collect_e2(mode_file)
        results["raw_data"][f"e2_{mode}"] = e2
        rows = []
        for e in E2_EGTS:
            r = paired_test(e2[f"fdmon_{e}"], e2[f"fdmoff_{e}"])
            rows.append(fmt_row(f"FDM on vs off (EGT {e}, n=3)", r, bonf=0.05 / 4))
        # pooled：合并 3 EGT × 3 seeds = 9 配对
        on_pool = [v for e in E2_EGTS for v in e2[f"fdmon_{e}"]]
        off_pool = [v for e in E2_EGTS for v in e2[f"fdmoff_{e}"]]
        r = paired_test(on_pool, off_pool)
        rows.append(fmt_row("FDM on vs off (pooled, n=9)", r, bonf=0.05 / 4))
        results["families"].append({
            "family": f"族3/4-{'E2_'+mode}", "description": "FDM on vs off（Bonferroni α=0.05/4=0.0125）",
            "rows": rows})

        # ---------- 族5：EGT 序（仅 greedy，探索性）----------
        if mode == "greedy":
            rows = []
            for a, b in [("off", "fixed"), ("off", "dynamic"), ("fixed", "dynamic")]:
                r = paired_test(e2[f"fdmon_{a}"], e2[f"fdmon_{b}"])
                rows.append(fmt_row(f"EGT {a} vs {b} (FDM on)", r, bonf=1.0))  # 探索性，不校正
            results["families"].append({
                "family": "族5-EGT_ordering_exploratory",
                "description": "FDM on 内 EGT 排序（探索性，未校正）", "rows": rows})

    # 保存
    out_path = ROOT / "statistical_tests_e1_e2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"saved: {out_path}\n")

    # 打印
    for fam in results["families"]:
        print(f"=== {fam['family']} === {fam['description']}")
        print(f"{'对比':<32} {'Δmean':>8} {'p(t)':>7} {'p(W)':>6} {'d_z':>6} {'显著':>4}")
        for row in fam["rows"]:
            pw = "-" if row["p_wilcoxon"] is None else row["p_wilcoxon"]
            print(f"{row['comparison']:<32} {row['delta_mean']:>+8.4f} {row['p_ttest']:>7.4f} "
                  f"{pw!s:>6} {row['cohen_dz']:>6} {row['sig_bonferroni']:>4}")
        print()

    # Seed 级原始数据打印（供核查）
    print("=== Seed 级原始数据（greedy RR）===")
    for k, v in results["raw_data"].items():
        if k.endswith("greedy") or "e2_greedy" in k:
            print(f"--- {k} ---")
            for cfg, vals in v.items():
                print(f"  {cfg:<16} {[f'{x:.4f}' for x in vals]}")


if __name__ == "__main__":
    main()
