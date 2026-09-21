"""
statistical_tests_e3.py —— E3 扩种子统计检验（n=3 → n=5）

目的：
1. 验证 H2（FDM on vs off, EGT fixed）在 n=5 下的稳健性
2. 验证 H1 不稳定区假设：α=4 / α=5 相对 α=0 的均值与方差差异
   （Levene 检验方差爆炸；配对 t 检验均值下降）
3. 更新合并检验：E2 pooled（EGT fixed n=5 + dynamic/off n=3 = n=11）

方法：
- 配对 t-test (scipy.stats.ttest_rel，按 seed 配对，仅用双方共有的 seed)
- Wilcoxon signed-rank（小样本参考）
- Paired Cohen's d_z
- Levene（center='median'，即 Brown-Forsythe，对非正态更稳健）检验组间方差
- Bonferroni 分族校正

数据来源：train_v2_* 目录的 eval_greedy.json / eval_eps_greedy.json 的 rr_mean，
seed 集合按目录自动发现（E1 仅 α∈{0,4,5} 与 E2 fixed 格子扩至 s45/s46）。

用法:
    python -m experiments.statistical_tests_e3
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
MODES = {"greedy": "eval_greedy.json", "eps": "eval_eps_greedy.json"}

# 扩种子的配置（其余配置仍为 n=3，见 statistical_tests_e1_e2.py）
E1_ALPHAS_EXT = ["0.0", "4.0", "5.0"]          # E1 扩展格子
E2_EGTS = ["dynamic", "fixed", "off"]           # E2：fixed 扩至 n=5


# ============================================================
# 数据收集（seed 自动发现）
# ============================================================
def discover_seeds(prefix: str) -> list[int]:
    """prefix 如 'train_v2_e1_a4.0'，返回存在 run 目录的 seed 列表。"""
    seeds = []
    for d in ROOT.glob(f"{prefix}_s*"):
        if d.is_dir() and (d / "eval_greedy.json").exists():
            seeds.append(int(d.name.rsplit("_s", 1)[1]))
    return sorted(seeds)


def load_rr_map(prefix: str, mode_file: str) -> dict[int, float]:
    """{seed: rr_mean}，仅含有评估文件的 run。"""
    out = {}
    for s in discover_seeds(prefix):
        p = ROOT / f"{prefix}_s{s}" / mode_file
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                out[s] = json.load(f)["rr_mean"]
    return out


def paired_on_common(x_map: dict[int, float], y_map: dict[int, float]):
    """按共有 seed 配对。"""
    common = sorted(set(x_map) & set(y_map))
    return [x_map[s] for s in common], [y_map[s] for s in common], common


# ============================================================
# 检验工具（与 statistical_tests_e1_e2.py 一致）
# ============================================================
def paired_test(x: list[float], y: list[float]) -> dict:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    diff = x - y
    out = {"n": len(diff), "mean_x": float(np.mean(x)), "mean_y": float(np.mean(y)),
           "delta_mean": float(np.mean(diff))}

    if np.allclose(diff.std(ddof=1), 0.0):
        out["p_ttest"] = 1.0 if np.allclose(diff, 0.0) else 0.0
    else:
        out["p_ttest"] = float(stats.ttest_rel(x, y).pvalue)

    try:
        out["p_wilcoxon"] = 1.0 if np.allclose(diff, 0.0) else float(stats.wilcoxon(x, y).pvalue)
    except Exception:
        out["p_wilcoxon"] = None

    sd = float(diff.std(ddof=1))
    out["cohen_dz"] = (float(np.mean(diff)) / sd) if sd > 1e-12 else (
        float("inf") if abs(np.mean(diff)) > 1e-12 else 0.0)
    return out


def variance_test(x: list[float], y: list[float]) -> dict:
    """Brown-Forsythe（Levene, center='median'）方差齐性检验。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    stat_v, p = stats.levene(x, y, center="median")
    return {"n_x": len(x), "n_y": len(y),
            "var_x": float(x.var(ddof=1)), "var_y": float(y.var(ddof=1)),
            "var_ratio": float(x.var(ddof=1) / y.var(ddof=1)) if y.var(ddof=1) > 1e-12 else float("inf"),
            "F_levene": float(stat_v), "p_levene": float(p)}


def fmt_row(label: str, r: dict, bonf: float) -> dict:
    d = r["cohen_dz"]
    return {
        "comparison": label, "n": r["n"],
        "delta_mean": round(r["delta_mean"], 4),
        "p_ttest": round(r["p_ttest"], 4),
        "p_wilcoxon": None if r["p_wilcoxon"] is None else round(r["p_wilcoxon"], 3),
        "cohen_dz": "inf" if np.isinf(d) else f"{d:+.2f}",
        "sig_bonferroni": "YES" if r["p_ttest"] < bonf else "no",
    }


# ============================================================
# 主流程
# ============================================================
def main():
    results = {"raw_data": {}, "families": []}

    for mode, mode_file in MODES.items():
        # ---------- E1 原始数据（扩展格子） ----------
        e1 = {a: load_rr_map(f"train_v2_e1_a{a}", mode_file) for a in E1_ALPHAS_EXT}
        results["raw_data"][f"e1_{mode}"] = {a: {str(s): v for s, v in m.items()} for a, m in e1.items()}

        # ---- 族 A：E1 均值检验（α=4/5 vs α=0，n=5）----
        rows = []
        for a in ["4.0", "5.0"]:
            x, y, common = paired_on_common(e1[a], e1["0.0"])
            r = paired_test(x, y)
            rows.append(fmt_row(f"α={a} vs α=0.0 (n={r['n']})", r, bonf=0.05 / 2))
        x, y, _ = paired_on_common(e1["5.0"], e1["4.0"])
        r = paired_test(x, y)
        rows.append(fmt_row(f"α=5.0 vs α=4.0 (n={r['n']})", r, bonf=0.05 / 2))
        results["families"].append({
            "family": f"族A-E1_mean_{mode}",
            "description": "E1 均值检验（Bonferroni α=0.05/3=0.0167）", "rows": rows})

        # ---- 族 B：E1 方差检验（Levene/Brown-Forsythe）----
        rows = []
        for a in ["4.0", "5.0"]:
            x = list(e1[a].values())
            y = list(e1["0.0"].values())
            v = variance_test(x, y)
            rows.append({
                "comparison": f"var(α={a}) vs var(α=0.0)",
                "n_x": v["n_x"], "n_y": v["n_y"],
                "var_x": round(v["var_x"], 6), "var_y": round(v["var_y"], 6),
                "var_ratio": round(v["var_ratio"], 2) if not np.isinf(v["var_ratio"]) else "inf",
                "F_levene": round(v["F_levene"], 3), "p_levene": round(v["p_levene"], 4),
                "sig": "YES" if v["p_levene"] < 0.05 / 2 else "no",
            })
        results["families"].append({
            "family": f"族B-E1_variance_{mode}",
            "description": "E1 方差齐性 Brown-Forsythe（Bonferroni α=0.05/2=0.025）", "rows": rows})

        # ---------- E2 ----------
        e2 = {f"{g}_{e}": load_rr_map(f"train_v2_e2_{g}_{e}", mode_file)
              for g in ["fdmon", "fdmoff"] for e in E2_EGTS}
        results["raw_data"][f"e2_{mode}"] = {k: {str(s): v for s, v in m.items()} for k, m in e2.items()}

        # ---- 族 C：E2 FDM on vs off（fixed n=5；pooled n=11）----
        rows = []
        x, y, _ = paired_on_common(e2["fdmon_fixed"], e2["fdmoff_fixed"])
        r = paired_test(x, y)
        rows.append(fmt_row(f"FDM on vs off (EGT fixed, n={r['n']})", r, bonf=0.05 / 2))
        # pooled：所有格子共有 seed 并集配对（fixed 5 + dynamic 3 + off 3 = 11 对）
        on_pool, off_pool = [], []
        for e in E2_EGTS:
            x, y, common = paired_on_common(e2[f"fdmon_{e}"], e2[f"fdmoff_{e}"])
            on_pool += x
            off_pool += y
        r = paired_test(on_pool, off_pool)
        rows.append(fmt_row(f"FDM on vs off (pooled, n={r['n']})", r, bonf=0.05 / 2))
        results["families"].append({
            "family": f"族C-E2_fdm_{mode}",
            "description": "E2 FDM on vs off（Bonferroni α=0.05/2=0.025）", "rows": rows})

        # ---------- 族 D：E1 坍缩频率（Fisher 精确检验，仅 greedy） ----------
        if mode == "greedy":
            # 坍缩阈值 0.45（α≤3 的全局最小值为 0.56，留有间隔）
            # α≤3: 8 个 α × 3 种子 + α=0 扩展 2 = 26 runs；α≥4: 2 个 α × 5 种子 = 10 runs
            collapse_th = 0.45
            n_le3, col_le3 = 0, 0
            for a in ["0.0", "0.05", "0.1", "0.3", "0.5", "1.0", "2.0", "3.0"]:
                for d in ROOT.glob(f"train_v2_e1_a{a}_s*"):
                    if (d / "eval_greedy.json").exists():
                        n_le3 += 1
                        with open(d / "eval_greedy.json", encoding="utf-8") as f:
                            if json.load(f)["rr_mean"] < collapse_th:
                                col_le3 += 1
            n_ge4, col_ge4 = 0, 0
            for a in ["4.0", "5.0"]:
                for d in ROOT.glob(f"train_v2_e1_a{a}_s*"):
                    if (d / "eval_greedy.json").exists():
                        n_ge4 += 1
                        with open(d / "eval_greedy.json", encoding="utf-8") as f:
                            if json.load(f)["rr_mean"] < collapse_th:
                                col_ge4 += 1
            _, p_fisher = stats.fisher_exact([[col_ge4, n_ge4 - col_ge4],
                                               [col_le3, n_le3 - col_le3]])
            # 阈值敏感性（0.35–0.50 均远低于 α≤3 最小值 0.5602，分组稳健）
            sens = []
            for th in (0.35, 0.40, 0.45, 0.50):
                c4 = sum(1 for v in (list(e1["4.0"].values()) + list(e1["5.0"].values())) if v < th)
                c3 = sum(1 for v in (list(e1["0.0"].values())
                                     + [rr for a in ["0.05", "0.1", "0.3", "0.5", "1.0", "2.0", "3.0"]
                                        for rr in [json.load(open(ROOT / f"train_v2_e1_a{a}_s{s}" / mode_file,
                                                                  encoding="utf-8"))["rr_mean"]
                                                   for s in [42, 43, 44]]]) if v < th)
                _, p_s = stats.fisher_exact([[c4, 10 - c4], [c3, 26 - c3]])
                sens.append({"threshold": th, "collapse_ge4": f"{c4}/10",
                             "collapse_le3": f"{c3}/26", "p_fisher": round(float(p_s), 4)})
            results["families"].append({
                "family": "族D-E1_collapse_freq_greedy",
                "description": f"坍缩频率（RR<{collapse_th}）：α≥4 vs α≤3，Fisher 精确检验",
                "rows": [{
                    "comparison": f"α≥4 ({col_ge4}/{n_ge4}) vs α≤3 ({col_le3}/{n_le3})",
                    "threshold": collapse_th,
                    "odds_ratio": "inf" if col_le3 == 0 else None,
                    "p_fisher": round(float(p_fisher), 4),
                    "sig": "YES" if p_fisher < 0.05 else "no",
                    "threshold_sensitivity": sens,
                }]})

    # 保存
    out_path = ROOT / "statistical_tests_e3.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"saved: {out_path}\n")

    # 打印
    for fam in results["families"]:
        print(f"=== {fam['family']} === {fam['description']}")
        if "p_levene" in fam["rows"][0]:
            print(f"{'对比':<34} {'var_x':>9} {'var_y':>9} {'比率':>6} {'F':>7} {'p':>7} {'显著':>4}")
            for row in fam["rows"]:
                print(f"{row['comparison']:<34} {row['var_x']:>9.6f} {row['var_y']:>9.6f} "
                      f"{row['var_ratio']!s:>6} {row['F_levene']:>7.3f} {row['p_levene']:>7.4f} {row['sig']:>4}")
        elif "p_fisher" in fam["rows"][0]:
            for row in fam["rows"]:
                print(f"{row['comparison']:<44} p={row['p_fisher']:.4f}  显著={row['sig']}")
        else:
            print(f"{'对比':<34} {'n':>3} {'Δmean':>8} {'p(t)':>7} {'p(W)':>6} {'d_z':>6} {'显著':>4}")
            for row in fam["rows"]:
                pw = "-" if row["p_wilcoxon"] is None else row["p_wilcoxon"]
                print(f"{row['comparison']:<34} {row['n']:>3} {row['delta_mean']:>+8.4f} "
                      f"{row['p_ttest']:>7.4f} {pw!s:>6} {row['cohen_dz']:>6} {row['sig_bonferroni']:>4}")
        print()

    # Seed 级原始数据打印（供核查）
    print("=== Seed 级原始数据（rr_mean, 按 seed 排序）===")
    for k, cfgs in results["raw_data"].items():
        print(f"--- {k} ---")
        for cfg, m in cfgs.items():
            seeds = sorted(m, key=int)
            print(f"  {cfg:<16} seeds={seeds} vals={[round(m[s], 4) for s in seeds]}")


if __name__ == "__main__":
    main()
