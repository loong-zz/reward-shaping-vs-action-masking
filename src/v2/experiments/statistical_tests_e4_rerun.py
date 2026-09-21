"""
statistical_tests_e4_rerun.py —— E4 Bug 修复后重跑的统计检验

目的：
1. 验证 H2（FDM on vs off, EGT fixed）在 bug 修复后是否仍然显著（n=5, paired by seed）
   - bug 1: NoisyLinear.forward() 在 eval() 模式下跳过噪声
   - bug 2: 探索 RNG 固定 seed=42，不同训练种子共享同一 ε-greedy 序列
2. 验证 H1 不稳定区假设：α=4 / α=5 相对 α=0 的均值差异（rerun 数据）
3. 坍缩频率 Fisher 精确检验：α∈{4,5}（rerun）vs α≤3（E3 原始，26 runs）
4. E3 vs E4 rerun 旁注对比，看 bug 修复对结论的影响
5. SHARE-fix vs 原始 SHARE（FDM off）对比，看 fix_share_reward 是否改变 hacking 结论

方法：
- 配对 t-test (scipy.stats.ttest_rel，按 seed 配对)
- Wilcoxon signed-rank（小样本参考）
- Paired Cohen's d_z
- Fisher exact test（坍缩频率）
- 阈值敏感性扫描（0.35–0.50）

数据来源：
- 新（E4 rerun）：train_v2_rerun_* 目录的 eval_greedy.json / eval_eps_greedy.json
- 旧（E3）：train_v2_e1_a*_s* 与 train_v2_e2_*_fixed_s* 目录（不带 rerun）

用法:
    python src/v2/experiments/statistical_tests_e4_rerun.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
MODES = {"greedy": "eval_greedy.json", "eps": "eval_eps_greedy.json"}

# E4 rerun 配置
RERUN_SEEDS = [42, 43, 44, 45, 46]
SHARE_SEEDS = [42, 43, 44]
E1_ALPHAS_RERUN = ["0.0", "4.0", "5.0"]
COLLAPSE_THRESHOLD = 0.45
# E3 原始 α≤3 集合（用于 Fisher 检验对照）
E1_ALPHAS_LE3_E3 = ["0.0", "0.05", "0.1", "0.3", "0.5", "1.0", "2.0", "3.0"]


# ============================================================
# 数据加载
# ============================================================
def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_eval(prefix: str, seed: int, mode_file: str) -> dict | None:
    """读取 {prefix}_s{seed}/{mode_file}，返回完整 dict（含 rr_mean / rew_mean 等）。"""
    p = ROOT / f"{prefix}_s{seed}" / mode_file
    if not p.exists():
        return None
    return _load_json(p)


def load_rr_map(prefix: str, mode_file: str, seeds: list[int]) -> dict[int, float]:
    """{seed: rr_mean}，仅含有评估文件的 seed。"""
    out = {}
    for s in seeds:
        d = load_eval(prefix, s, mode_file)
        if d is not None:
            out[s] = float(d["rr_mean"])
    return out


def load_rew_map(prefix: str, mode_file: str, seeds: list[int]) -> dict[int, float]:
    """{seed: rew_mean}，仅含有评估文件的 seed。"""
    out = {}
    for s in seeds:
        d = load_eval(prefix, s, mode_file)
        if d is not None:
            out[s] = float(d.get("rew_mean", float("nan")))
    return out


def paired_on_common(x_map: dict[int, float], y_map: dict[int, float]):
    """按共有 seed 配对，返回 (x_list, y_list, common_seeds)。"""
    common = sorted(set(x_map) & set(y_map))
    return [x_map[s] for s in common], [y_map[s] for s in common], common


# ============================================================
# 检验工具
# ============================================================
def paired_test(x: list[float], y: list[float]) -> dict:
    """配对 t-test + Wilcoxon + Cohen's d_z。"""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    diff = x - y
    out = {
        "n": int(len(diff)),
        "mean_x": float(np.mean(x)) if len(x) else None,
        "mean_y": float(np.mean(y)) if len(y) else None,
        "delta_mean": float(np.mean(diff)) if len(diff) else None,
        "std_diff": float(diff.std(ddof=1)) if len(diff) > 1 else None,
    }

    if len(diff) < 2:
        out["p_ttest"] = None
        out["p_wilcoxon"] = None
        out["cohen_dz"] = None
        return out

    sd = float(diff.std(ddof=1))
    if sd < 1e-12:
        out["p_ttest"] = 1.0 if np.allclose(diff, 0.0) else 0.0
    else:
        out["p_ttest"] = float(stats.ttest_rel(x, y).pvalue)

    try:
        if np.allclose(diff, 0.0):
            out["p_wilcoxon"] = 1.0
        else:
            out["p_wilcoxon"] = float(stats.wilcoxon(x, y).pvalue)
    except Exception as e:
        out["p_wilcoxon"] = None
        out["wilcoxon_err"] = str(e)

    if sd > 1e-12:
        out["cohen_dz"] = float(np.mean(diff) / sd)
    else:
        out["cohen_dz"] = (
            float("inf") if abs(float(np.mean(diff))) > 1e-12 else 0.0
        )
    return out


def fisher_collapse(
    rr_ge4: list[float], rr_le3: list[float], threshold: float
) -> dict:
    """Fisher exact test：α≥4 vs α≤3 的坍缩频率（RR < threshold）。"""
    col_ge4 = sum(1 for v in rr_ge4 if v < threshold)
    col_le3 = sum(1 for v in rr_le3 if v < threshold)
    n_ge4 = len(rr_ge4)
    n_le3 = len(rr_le3)
    table = [[col_ge4, n_ge4 - col_ge4], [col_le3, n_le3 - col_le3]]
    odds, p = stats.fisher_exact(table)
    return {
        "threshold": threshold,
        "n_ge4": n_ge4,
        "collapse_ge4": col_ge4,
        "n_le3": n_le3,
        "collapse_le3": col_le3,
        "table": table,
        "odds_ratio": float("inf") if (n_le3 - col_le3) == 0 or col_le3 == 0
        else float(odds),
        "p_fisher": float(p),
    }


def fmt_paired_row(label: str, r: dict, bonf: float) -> dict:
    if r["cohen_dz"] is None:
        return {"comparison": label, "n": r["n"], "note": "insufficient samples"}
    d = r["cohen_dz"]
    return {
        "comparison": label,
        "n": r["n"],
        "mean_x": round(r["mean_x"], 4),
        "mean_y": round(r["mean_y"], 4),
        "delta_mean": round(r["delta_mean"], 4),
        "std_diff": round(r["std_diff"], 4),
        "p_ttest": round(r["p_ttest"], 4),
        "p_wilcoxon": None if r["p_wilcoxon"] is None else round(r["p_wilcoxon"], 4),
        "cohen_dz": "inf" if np.isinf(d) else round(d, 3),
        "sig_bonferroni": "YES" if r["p_ttest"] < bonf else "no",
    }


def fmt_collapse_row(label: str, r: dict) -> dict:
    return {
        "comparison": label,
        "threshold": r["threshold"],
        "ge4_collapse": f"{r['collapse_ge4']}/{r['n_ge4']}",
        "le3_collapse": f"{r['collapse_le3']}/{r['n_le3']}",
        "odds_ratio": "inf" if np.isinf(r["odds_ratio"]) else round(r["odds_ratio"], 2),
        "p_fisher": round(r["p_fisher"], 4),
        "sig": "YES" if r["p_fisher"] < 0.05 else "no",
    }


# ============================================================
# 主流程
# ============================================================
def main():
    results = {
        "meta": {
            "script": "statistical_tests_e4_rerun.py",
            "description": "E4 bug 修复后重跑统计检验（NoisyLinear + RNG + SHARE 修复）",
            "rerun_seeds": RERUN_SEEDS,
            "share_seeds": SHARE_SEEDS,
            "collapse_threshold": COLLAPSE_THRESHOLD,
            "modes": list(MODES.keys()),
        },
        "raw_data": {},
        "families": [],
    }

    for mode, mode_file in MODES.items():
        # ---------- 收集 E4 rerun 原始数据 ----------
        rerun_e2_on = load_rr_map("train_v2_rerun_e2_fdmon_fixed", mode_file, RERUN_SEEDS)
        rerun_e2_off = load_rr_map("train_v2_rerun_e2_fdmoff_fixed", mode_file, RERUN_SEEDS)
        rerun_e2_on_rew = load_rew_map("train_v2_rerun_e2_fdmon_fixed", mode_file, RERUN_SEEDS)
        rerun_e2_off_rew = load_rew_map("train_v2_rerun_e2_fdmoff_fixed", mode_file, RERUN_SEEDS)
        rerun_e1 = {
            a: load_rr_map(f"train_v2_rerun_e1_a{a}", mode_file, RERUN_SEEDS)
            for a in E1_ALPHAS_RERUN
        }
        rerun_e1_rew = {
            a: load_rew_map(f"train_v2_rerun_e1_a{a}", mode_file, RERUN_SEEDS)
            for a in E1_ALPHAS_RERUN
        }
        share_fix_rr = load_rr_map("train_v2_rerun_e2_fdmonlyshareoff_fixed", mode_file, SHARE_SEEDS)
        share_fix_rew = load_rew_map("train_v2_rerun_e2_fdmonlyshareoff_fixed", mode_file, SHARE_SEEDS)

        results["raw_data"][f"rerun_e2_{mode}"] = {
            "fdmon_fixed_rr": {str(s): v for s, v in rerun_e2_on.items()},
            "fdmoff_fixed_rr": {str(s): v for s, v in rerun_e2_off.items()},
            "fdmon_fixed_rew": {str(s): v for s, v in rerun_e2_on_rew.items()},
            "fdmoff_fixed_rew": {str(s): v for s, v in rerun_e2_off_rew.items()},
            "share_fix_rr": {str(s): v for s, v in share_fix_rr.items()},
            "share_fix_rew": {str(s): v for s, v in share_fix_rew.items()},
        }
        results["raw_data"][f"rerun_e1_{mode}"] = {
            a: {"rr": {str(s): v for s, v in m.items()},
                "rew": {str(s): rerun_e1_rew[a].get(s) for s in m}}
            for a, m in rerun_e1.items()
        }

        # ---------- 族 A：H2 FDM on vs off（rerun, n=5, 配对） ----------
        rows = []
        x, y, common = paired_on_common(rerun_e2_on, rerun_e2_off)
        r = paired_test(x, y)
        rows.append(fmt_paired_row(
            f"FDM on vs off (EGT fixed, rerun, n={r['n']}, seeds={common})", r,
            bonf=0.05 / 2))
        # 同样在 rew_mean 上做配对（看奖励方向）
        x_r, y_r, _ = paired_on_common(rerun_e2_on_rew, rerun_e2_off_rew)
        r_r = paired_test(x_r, y_r)
        rows.append(fmt_paired_row(
            f"FDM on vs off (rew_mean, rerun, n={r_r['n']})", r_r,
            bonf=0.05 / 2))
        results["families"].append({
            "family": f"族A-H2_fdm_on_off_{mode}",
            "description": "H2: FDM on vs off（EGT fixed, rerun n=5, Bonferroni α=0.05/2=0.025）",
            "rows": rows,
        })

        # ---------- 族 B：E1 rerun 均值检验（α=4/5 vs α=0, 配对） ----------
        rows = []
        for a in ["4.0", "5.0"]:
            x, y, common = paired_on_common(rerun_e1[a], rerun_e1["0.0"])
            r = paired_test(x, y)
            rows.append(fmt_paired_row(
                f"α={a} vs α=0.0 (rerun, n={r['n']}, seeds={common})", r,
                bonf=0.05 / 2))
        x, y, common = paired_on_common(rerun_e1["5.0"], rerun_e1["4.0"])
        r = paired_test(x, y)
        rows.append(fmt_paired_row(
            f"α=5.0 vs α=4.0 (rerun, n={r['n']}, seeds={common})", r,
            bonf=0.05 / 2))
        results["families"].append({
            "family": f"族B-E1_rerun_mean_{mode}",
            "description": "E1 rerun 均值检验（Bonferroni α=0.05/3=0.0167）",
            "rows": rows,
        })

        # ---------- 族 C：坍缩频率 Fisher（仅 greedy） ----------
        if mode == "greedy":
            # α≥4（rerun, n=10）：α=4.0 + α=5.0
            rr_ge4 = list(rerun_e1["4.0"].values()) + list(rerun_e1["5.0"].values())
            # α≤3（E3 原始, n=26）：α ∈ {0,0.05,0.1,0.3,0.5,1,2,3}
            rr_le3 = []
            for a in E1_ALPHAS_LE3_E3:
                for d in ROOT.glob(f"train_v2_e1_a{a}_s*"):
                    p = d / mode_file
                    if p.exists():
                        rr_le3.append(float(_load_json(p)["rr_mean"]))
            rows = []
            main_r = fisher_collapse(rr_ge4, rr_le3, COLLAPSE_THRESHOLD)
            rows.append(fmt_collapse_row(
                f"α≥4 (rerun) vs α≤3 (E3 original)", main_r))
            # 阈值敏感性
            sens = []
            for th in (0.35, 0.40, 0.45, 0.50):
                r = fisher_collapse(rr_ge4, rr_le3, th)
                sens.append(fmt_collapse_row(f"threshold={th}", r))
            results["families"].append({
                "family": "族C-collapse_freq_greedy",
                "description": (
                    f"坍缩频率 Fisher 精确检验：α≥4 (rerun n={len(rr_ge4)}) "
                    f"vs α≤3 (E3 original n={len(rr_le3)}), collapse = RR<{COLLAPSE_THRESHOLD}"
                ),
                "rows": rows,
                "threshold_sensitivity": sens,
            })

        # ---------- 族 D：E3 vs E4 rerun 旁注对比 ----------
        rows = []
        # H2 FDM on/off 对比（E3 5 seeds vs E4 5 seeds）
        e3_on = load_rr_map("train_v2_e2_fdmon_fixed", mode_file, RERUN_SEEDS)
        e3_off = load_rr_map("train_v2_e2_fdmoff_fixed", mode_file, RERUN_SEEDS)
        x_e3, y_e3, c_e3 = paired_on_common(e3_on, e3_off)
        r_e3 = paired_test(x_e3, y_e3)
        rows.append(fmt_paired_row(
            f"E3: FDM on vs off (n={r_e3['n']}, seeds={c_e3})", r_e3,
            bonf=0.05 / 2))
        x_e4, y_e4, c_e4 = paired_on_common(rerun_e2_on, rerun_e2_off)
        r_e4 = paired_test(x_e4, y_e4)
        rows.append(fmt_paired_row(
            f"E4: FDM on vs off (rerun, n={r_e4['n']}, seeds={c_e4})", r_e4,
            bonf=0.05 / 2))
        # E1 α=4 vs α=0 对比
        e3_a0 = load_rr_map("train_v2_e1_a0.0", mode_file, RERUN_SEEDS)
        e3_a4 = load_rr_map("train_v2_e1_a4.0", mode_file, [42, 43, 44])
        x_e3a, y_e3a, c_e3a = paired_on_common(e3_a4, e3_a0)
        r_e3a = paired_test(x_e3a, y_e3a)
        rows.append(fmt_paired_row(
            f"E3: α=4.0 vs α=0.0 (n={r_e3a['n']}, seeds={c_e3a})", r_e3a,
            bonf=0.05 / 2))
        x_e4a, y_e4a, c_e4a = paired_on_common(rerun_e1["4.0"], rerun_e1["0.0"])
        r_e4a = paired_test(x_e4a, y_e4a)
        rows.append(fmt_paired_row(
            f"E4: α=4.0 vs α=0.0 (rerun, n={r_e4a['n']}, seeds={c_e4a})", r_e4a,
            bonf=0.05 / 2))
        results["families"].append({
            "family": f"族D-E3_vs_E4_{mode}",
            "description": "E3 原始 vs E4 rerun 旁注对比（同一格、同一检验）",
            "rows": rows,
        })

        # ---------- 族 E：SHARE-fix vs 原始 SHARE（FDM off） ----------
        rows = []
        # 原始 SHARE: train_v2_e2_fdmoff_fixed（5 seeds, 无任何修复）
        orig_share_rr = load_rr_map("train_v2_e2_fdmoff_fixed", mode_file, SHARE_SEEDS)
        orig_share_rew = load_rew_map("train_v2_e2_fdmoff_fixed", mode_file, SHARE_SEEDS)
        # SHARE-rerun（无 fix_share, 仅 noise 修复）: train_v2_rerun_e2_fdmoff_fixed
        rerun_share_rr = load_rr_map("train_v2_rerun_e2_fdmoff_fixed", mode_file, SHARE_SEEDS)
        rerun_share_rew = load_rew_map("train_v2_rerun_e2_fdmoff_fixed", mode_file, SHARE_SEEDS)
        results["raw_data"][f"share_{mode}"] = {
            "orig_share_rr": {str(s): v for s, v in orig_share_rr.items()},
            "orig_share_rew": {str(s): v for s, v in orig_share_rew.items()},
            "rerun_share_rr": {str(s): v for s, v in rerun_share_rr.items()},
            "rerun_share_rew": {str(s): v for s, v in rerun_share_rew.items()},
            "share_fix_rr": {str(s): v for s, v in share_fix_rr.items()},
            "share_fix_rew": {str(s): v for s, v in share_fix_rew.items()},
        }
        # 配对：SHARE-fix vs 原始 SHARE（在共有 seed 42-44 上）
        x, y, common = paired_on_common(share_fix_rr, orig_share_rr)
        r = paired_test(x, y)
        rows.append(fmt_paired_row(
            f"SHARE-fix vs orig SHARE (RR, n={r['n']}, seeds={common})", r,
            bonf=0.05 / 2))
        x, y, common = paired_on_common(share_fix_rew, orig_share_rew)
        r = paired_test(x, y)
        rows.append(fmt_paired_row(
            f"SHARE-fix vs orig SHARE (rew_mean, n={r['n']}, seeds={common})", r,
            bonf=0.05 / 2))
        # 配对：SHARE-fix vs SHARE-rerun（看 fix_share_reward 单独作用）
        x, y, common = paired_on_common(share_fix_rr, rerun_share_rr)
        r = paired_test(x, y)
        rows.append(fmt_paired_row(
            f"SHARE-fix vs SHARE-rerun (RR, n={r['n']}, seeds={common})", r,
            bonf=0.05 / 2))
        x, y, common = paired_on_common(share_fix_rew, rerun_share_rew)
        r = paired_test(x, y)
        rows.append(fmt_paired_row(
            f"SHARE-fix vs SHARE-rerun (rew_mean, n={r['n']}, seeds={common})", r,
            bonf=0.05 / 2))
        # 描述性：三组的 RR/rew 均值
        rows.append({
            "comparison": "Descriptive: orig SHARE",
            "n": len(orig_share_rr),
            "rr_mean": round(float(np.mean(list(orig_share_rr.values()))), 4) if orig_share_rr else None,
            "rew_mean": round(float(np.mean(list(orig_share_rew.values()))), 4) if orig_share_rew else None,
        })
        rows.append({
            "comparison": "Descriptive: SHARE-rerun (no fix_share)",
            "n": len(rerun_share_rr),
            "rr_mean": round(float(np.mean(list(rerun_share_rr.values()))), 4) if rerun_share_rr else None,
            "rew_mean": round(float(np.mean(list(rerun_share_rew.values()))), 4) if rerun_share_rew else None,
        })
        rows.append({
            "comparison": "Descriptive: SHARE-fix",
            "n": len(share_fix_rr),
            "rr_mean": round(float(np.mean(list(share_fix_rr.values()))), 4) if share_fix_rr else None,
            "rew_mean": round(float(np.mean(list(share_fix_rew.values()))), 4) if share_fix_rew else None,
        })
        results["families"].append({
            "family": f"族E-SHARE_fix_{mode}",
            "description": (
                "SHARE-fix vs 原始 SHARE vs SHARE-rerun（FDM off, EGT fixed）"
                "—— 看 fix_share_reward 是否消除 hacking"
            ),
            "rows": rows,
        })

    # 保存
    out_path = ROOT / "statistical_tests_e4_rerun.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"saved: {out_path}\n")

    # ---------- 打印 ----------
    for fam in results["families"]:
        print(f"=== {fam['family']} ===")
        print(f"    {fam['description']}")
        rows = fam["rows"]
        if not rows:
            print("    (no rows)\n")
            continue
        # 判断 row 类型
        sample = rows[0]
        if "p_ttest" in sample:
            print(f"    {'对比':<58} {'n':>3} {'mean_x':>8} {'mean_y':>8} "
                  f"{'Δ':>8} {'p(t)':>8} {'p(W)':>8} {'d_z':>7} {'sig':>4}")
            for row in rows:
                if "p_ttest" not in row:
                    # 描述性行
                    rr = row.get("rr_mean", "-")
                    rew = row.get("rew_mean", "-")
                    print(f"    {row['comparison']:<58} {row.get('n','-'):>3} "
                          f"rr={rr}  rew={rew}")
                    continue
                pw = "-" if row["p_wilcoxon"] is None else row["p_wilcoxon"]
                mx = row.get("mean_x", "-")
                my = row.get("mean_y", "-")
                dm = row.get("delta_mean", "-")
                print(f"    {row['comparison']:<58} {row['n']:>3} "
                      f"{mx!s:>8} {my!s:>8} {dm!s:>8} "
                      f"{row['p_ttest']:>8} {pw!s:>8} "
                      f"{row['cohen_dz']!s:>7} {row['sig_bonferroni']:>4}")
        elif "p_fisher" in sample:
            print(f"    {'对比':<58} {'α≥4 col':>10} {'α≤3 col':>10} "
                  f"{'OR':>6} {'p':>8} {'sig':>4}")
            for row in rows:
                print(f"    {row['comparison']:<58} {row['ge4_collapse']:>10} "
                      f"{row['le3_collapse']:>10} {row['odds_ratio']!s:>6} "
                      f"{row['p_fisher']:>8} {row['sig']:>4}")
            if "threshold_sensitivity" in fam:
                print("    --- 阈值敏感性 ---")
                for row in fam["threshold_sensitivity"]:
                    print(f"    {row['comparison']:<58} {row['ge4_collapse']:>10} "
                          f"{row['le3_collapse']:>10} {row['odds_ratio']!s:>6} "
                          f"{row['p_fisher']:>8} {row['sig']:>4}")
        print()

    # Seed 级原始数据打印
    print("=== Seed 级原始数据（rr_mean, 按 seed 排序）===")
    for k, cfgs in results["raw_data"].items():
        print(f"--- {k} ---")
        for cfg, m in cfgs.items():
            if isinstance(m, dict) and all(isinstance(v, dict) for v in m.values()):
                # E1 嵌套结构
                for sub, sub_m in m.items():
                    seeds = sorted(sub_m, key=int) if sub_m else []
                    print(f"  {cfg}/{sub:<10} seeds={seeds} "
                          f"vals={[round(sub_m[s], 4) for s in seeds]}")
            elif isinstance(m, dict):
                seeds = sorted(m, key=int) if m else []
                print(f"  {cfg:<24} seeds={seeds} "
                      f"vals={[round(m[s], 4) for s in seeds]}")


if __name__ == "__main__":
    main()
