"""
generate_paper_figures_v2.py —— 论文 v2 核心图表生成脚本（方向 A：Reward Shaping vs Action Masking）

生成 4 张图表，数据来源：experiment_summary.md §9（E1+E2）、§11（E3 扩种子, n=5）
- fig1_alpha_sweep.pdf/png: E1 α 扫描曲线（平坦区→不稳定区, α∈{0,4,5} 为 n=5 种子级）
- fig2_fdm_ablation.pdf/png: E2 FDM controlled ablation 柱状图（EGT fixed 格子 n=5）
- fig3_train_eval_gap.pdf/png: Train-Eval Gap 散点图（含 E3 α=5 s46 极端案例）
- fig4_reward_hacking.pdf/png: Reward hacking 散点图（seed 级 eval reward vs greedy RR）

用法:
    python -m experiments.generate_paper_figures_v2
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt

# ============================================================
# 数据：来自 experiment_summary.md §9（E1+E2）与 §11（E3 扩种子, 2026-09-08）
# α ∈ {0, 4, 5} 与 FDM × EGT fixed 已扩展至 n=5（种子 42–46）
# ============================================================

# E1: Reward Shaping α 扫描（QMIX + FDM on + EGT dynamic; α∈{0,4,5} n=5, 其余 n=3）
E1_ALPHA = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
E1_GREEDY_RR = [0.6174, 0.6027, 0.6519, 0.6004, 0.5857, 0.5861, 0.6171, 0.6107, 0.4872, 0.4702]
E1_GREEDY_STD = [0.0351, 0.0241, 0.0564, 0.0285, 0.0226, 0.0253, 0.0007, 0.0350, 0.1219, 0.2654]
E1_EPS_RR = [0.7801, 0.7859, 0.7976, 0.7771, 0.7579, 0.7675, 0.7933, 0.7876, 0.6765, 0.6579]
E1_EPS_STD = [0.0191, 0.0175, 0.0241, 0.0284, 0.0182, 0.0245, 0.0046, 0.0324, 0.1165, 0.2241]

# E1 seed 级 greedy RR（α∈{0,4,5} n=5 种子 42–46; 其余 α n=3 种子 42–44）
E1_SEED_RR = {
    0.0: [0.6176, 0.5672, 0.6176, 0.6184, 0.6664],
    0.05: [0.6176, 0.6218, 0.5686],
    0.1: [0.7314, 0.6070, 0.6172],
    0.3: [0.5602, 0.6176, 0.6234],
    0.5: [0.5648, 0.5752, 0.6170],
    1.0: [0.6218, 0.5712, 0.5654],
    2.0: [0.6176, 0.6162, 0.6176],
    3.0: [0.5648, 0.6496, 0.6176],
    4.0: [0.3022, 0.5648, 0.5132, 0.6150, 0.4408],
    5.0: [0.5648, 0.5654, 0.5706, 0.6504, 0.0000],
}

# E2: FDM Controlled Ablation（2 FDM × 3 EGT; EGT fixed 格子 n=5, 其余 n=3）
E2_LABELS = [
    "FDM on\nEGT dyn",
    "FDM on\nEGT fix\n(n=5)",
    "FDM on\nEGT off",
    "FDM off\nEGT dyn",
    "FDM off\nEGT fix\n(n=5)",
    "FDM off\nEGT off",
]
E2_GREEDY_RR = [0.5235, 0.6034, 0.6064, 0.2043, 0.0464, 0.2459]
E2_GREEDY_STD = [0.0984, 0.0874, 0.0158, 0.1742, 0.0717, 0.1739]
E2_EPS_RR = [0.6981, 0.7832, 0.7796, 0.2947, 0.1317, 0.3580]
E2_EPS_STD = [0.0967, 0.0534, 0.0147, 0.1774, 0.0855, 0.1264]

# Train-Eval Gap（E1/E2/E3 数据; α=5 s46 为 E3 新增极端案例）
GAP_LABELS = ["α=0.0 (n=5)", "α=4.0 (n=5)", "FDM on\nEGT off", "FDM off\nEGT fix (n=5)", "α=5.0, s46 (E3)"]
GAP_TRAIN_RR = [0.9567, 0.8493, 0.96, 0.42, 0.99]
GAP_EVAL_GREEDY = [0.6174, 0.4872, 0.6064, 0.0464, 0.0000]

# Reward hacking：seed 级评估数据（eval_greedy.json 的 rew_mean × rr_mean, 11 runs）
# (rew_mean, greedy RR)；FDM on 共 11 种子，FDM off 共 11 种子
RH_FDM_ON_POINTS = [   # (reward, RR)
    (-10.74, 0.3876), (25.90, 0.6176), (17.08, 0.5652),          # dynamic, n=3
    (7.31, 0.4846), (27.64, 0.6274), (25.90, 0.6176),             # fixed, n=3
    (28.93, 0.7226), (15.92, 0.5648),                              # fixed, n=5 新增 (s45, s46)
    (17.57, 0.5840), (25.90, 0.6176), (25.90, 0.6176),            # off, n=3
]
RH_FDM_OFF_POINTS = [
    (197.58, 0.0000), (81.54, 0.1872), (146.51, 0.4256),          # dynamic, n=3
    (218.57, 0.0000), (141.90, 0.0690), (226.11, 0.1630),         # fixed, n=3
    (111.12, 0.0000), (230.03, 0.0000),                            # fixed, n=5 新增 (s45, s46)
    (91.48, 0.3688), (226.75, 0.0000), (225.02, 0.3690),          # off, n=3
]

# ============================================================
# 全局样式
# ============================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 输出目录
OUT_DIR = Path(__file__).resolve().parents[3] / "doc" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str):
    """同时保存 PDF 和 PNG。"""
    pdf_path = OUT_DIR / f"{name}.pdf"
    png_path = OUT_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {pdf_path.name}, {png_path.name}")


# ============================================================
# Figure 1: α 扫描曲线（平坦区 → 不稳定区）
# ============================================================
def plot_alpha_sweep():
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # 平坦区与不稳定区背景
    ax.axvspan(-0.3, 3.5, color="#a8d5a8", alpha=0.25, label="Flat zone (α≤3)")
    ax.axvspan(3.5, 5.5, color="#f4a0a0", alpha=0.25, label="Instability zone (α≥4)")
    ax.axvline(x=3.5, color="red", linestyle="--", linewidth=1.2, alpha=0.7)

    # Greedy RR
    ax.plot(E1_ALPHA, E1_GREEDY_RR, "o-", color="#1f77b4", linewidth=2,
            markersize=7, label="Greedy RR (mean)", zorder=3)
    g_lower = [m - s for m, s in zip(E1_GREEDY_RR, E1_GREEDY_STD)]
    g_upper = [m + s for m, s in zip(E1_GREEDY_RR, E1_GREEDY_STD)]
    ax.fill_between(E1_ALPHA, g_lower, g_upper, color="#1f77b4", alpha=0.15)

    # ε-greedy RR
    ax.plot(E1_ALPHA, E1_EPS_RR, "s-", color="#ff7f0e", linewidth=2,
            markersize=7, label="ε-greedy RR (mean)", zorder=3)
    e_lower = [m - s for m, s in zip(E1_EPS_RR, E1_EPS_STD)]
    e_upper = [m + s for m, s in zip(E1_EPS_RR, E1_EPS_STD)]
    ax.fill_between(E1_ALPHA, e_lower, e_upper, color="#ff7f0e", alpha=0.15)

    # Seed 级散点（greedy，展示 α≥4 的种子依赖坍缩；α∈{0,4,5} n=5, 其余 n=3）
    seed_markers = ["^", "v", "x", "P", "*"]   # s42..s46
    for si in range(5):
        xs, ys = [], []
        for a, seeds in E1_SEED_RR.items():
            if si < len(seeds):
                xs.append(a)
                ys.append(seeds[si])
        ax.scatter(xs, ys, marker=seed_markers[si], s=30 if si < 3 else 45,
                   color="#1f77b4", alpha=0.45, zorder=2,
                   label="Greedy RR (individual seeds)" if si == 0 else None)

    # 标注 α=4 的种子依赖坍缩（s42=0.30, s46=0.44）
    ax.annotate("α=4 seed-dependent collapse:\ns42=0.30, s46=0.44\n(vs flat-zone min 0.56)",
                xy=(4.0, 0.3022), xytext=(2.2, 0.06), fontsize=9, color="darkred",
                arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2))

    # 标注 α=5 s46 完全坍缩（证伪 n=3 "稳定恢复"）
    ax.annotate("α=5, s46: RR=0.0 (total collapse)\n— falsifies the n=3\n'stable recovery' reading",
                xy=(5.0, 0.0), xytext=(3.6, 0.13), fontsize=9, color="darkred",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="darkred", lw=1.4))

    ax.set_xlabel("α (Reward Shaping Weight)")
    ax.set_ylabel("Rescue Rate (RR)")
    ax.set_title("Figure 1. Reward Shaping α Sweep (n=5 at α ∈ {0,4,5}): Flat Zone (α≤3) vs Instability Zone (α≥4)")
    ax.set_xlim(-0.3, 5.3)
    ax.set_ylim(-0.05, 0.95)
    # 精选刻度并旋转 45°，避免低 α 区（0.0/0.05/0.1）标签重叠
    ax.set_xticks([0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    ax.set_xticklabels(["0.0", "0.1", "0.3", "0.5", "1.0", "2.0", "3.0", "4.0", "5.0"],
                       rotation=45, ha="right", fontsize=9)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, "fig1_alpha_sweep")


# ============================================================
# Figure 2: FDM Controlled Ablation 柱状图
# ============================================================
def plot_fdm_ablation():
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(E2_LABELS))
    width = 0.35

    # Greedy RR
    bars1 = ax.bar(x - width / 2, E2_GREEDY_RR, width, yerr=E2_GREEDY_STD,
                   color="#4c72b0", alpha=0.85, label="Greedy RR",
                   capsize=4, edgecolor="white", linewidth=0.8)
    # ε-greedy RR
    bars2 = ax.bar(x + width / 2, E2_EPS_RR, width, yerr=E2_EPS_STD,
                   color="#dd8452", alpha=0.85, label="ε-greedy RR",
                   capsize=4, edgecolor="white", linewidth=0.8)

    # 标注 FDM on vs off 分界
    ax.axvline(x=2.5, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(1.0, 0.92, "FDM on", ha="center", fontsize=11, fontweight="bold", color="#2c5f8c")
    ax.text(4.0, 0.92, "FDM off", ha="center", fontsize=11, fontweight="bold", color="#a04020")

    # 标注 FDM 贡献 +55.7 pp（EGT fix, greedy, n=5）
    ax.annotate("", xy=(1 - width / 2, 0.6034), xytext=(4 - width / 2, 0.0464),
                arrowprops=dict(arrowstyle="<->", color="red", lw=1.5))
    ax.text(2.5, 0.45, "+55.7 pp (n=5)\npaired t-test p=0.0003\nd_z=+5.36 (Bonferroni ✓)",
            ha="center", fontsize=10, color="red", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="red", alpha=0.9))

    # 数值标签
    for bar, val in zip(bars1, E2_GREEDY_RR):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8, color="#2c3e50")
    for bar, val in zip(bars2, E2_EPS_RR):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8, color="#2c3e50")

    ax.set_xticks(x)
    ax.set_xticklabels(E2_LABELS, fontsize=9)
    ax.set_ylabel("Rescue Rate (RR)")
    ax.set_title("Figure 2. FDM Controlled Ablation: Action Masking Contributes +55.7 pp (EGT fixed, Greedy, n=5)")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    _save(fig, "fig2_fdm_ablation")


# ============================================================
# Figure 3: Train-Eval Gap 散点图
# ============================================================
def plot_train_eval_gap():
    fig, ax = plt.subplots(figsize=(8, 6))

    # 对角线（理想情况 train = eval）
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Ideal (train = eval)")

    # 各配置点
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#e6550d"]
    markers = ["o", "s", "^", "D", "*"]
    for i, (label, tr, ev) in enumerate(zip(GAP_LABELS, GAP_TRAIN_RR, GAP_EVAL_GREEDY)):
        gap = tr - ev
        size = 300 if i == 4 else 180   # 极端案例放大
        ax.scatter([tr], [ev], c=colors[i], marker=markers[i], s=size,
                   edgecolors="black", linewidths=1, zorder=3, label=f"{label} (gap={gap:.3f})")
        if i == 4:
            ax.annotate(label + "\ntrain RR≈1.0, eval RR=0.0\n(all casualties dead)",
                        xy=(tr, ev), xytext=(tr - 0.33, ev + 0.08),
                        fontsize=9, fontweight="bold", color="#e6550d",
                        arrowprops=dict(arrowstyle="->", color="#e6550d", lw=1.4))
        else:
            ax.annotate(label, xy=(tr, ev), xytext=(tr + 0.015, ev - 0.045),
                        fontsize=9, fontweight="bold")

    # Gap 区域阴影
    ax.fill_between([0, 1], [0, 1], [0, 0.7], color="red", alpha=0.05, label="Gap region (train > eval)")

    ax.set_xlabel("Training Rescue Rate (RR)")
    ax.set_ylabel("Evaluation Greedy Rescue Rate (RR)")
    ax.set_title("Figure 3. Train-Eval Gap: Training RR Saturates but Evaluation Degradates (up to Gap≈1.0)")
    ax.set_xlim(0.3, 1.05)
    ax.set_ylim(-0.06, 0.78)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, "fig3_train_eval_gap")


# ============================================================
# Figure 4: Reward Hacking 现象（seed 级 eval reward vs greedy RR 散点）
# ============================================================
def plot_reward_hacking():
    fig, ax = plt.subplots(figsize=(9, 5.5))

    on_x = [p[0] for p in RH_FDM_ON_POINTS]
    on_y = [p[1] for p in RH_FDM_ON_POINTS]
    off_x = [p[0] for p in RH_FDM_OFF_POINTS]
    off_y = [p[1] for p in RH_FDM_OFF_POINTS]

    # FDM on：低奖励、高 RR（左上聚集）
    ax.scatter(on_x, on_y, marker="o", s=90, color="#4c72b0", alpha=0.85,
               edgecolors="black", linewidths=0.6, zorder=3,
               label="FDM on (11 seeds): low reward, high RR")
    # FDM off：高奖励、低 RR（右下聚集）
    ax.scatter(off_x, off_y, marker="X", s=110, color="#c44e52", alpha=0.85,
               edgecolors="black", linewidths=0.6, zorder=3,
               label="FDM off (11 seeds): high reward, low RR")

    # 高亮 s45 案例：reward=+111.12 且 RR=0.0（奖励与任务完全脱钩）
    ax.annotate("FDM off, EGT fixed, s45:\nreward=+111.1, RR=0.0\n(zero rescues, all dead)",
                xy=(111.12, 0.0), xytext=(30, 0.10), fontsize=9, color="darkred",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="darkred", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3cd", edgecolor="darkred"))

    # 奖励与绩效脱钩的说明
    ax.annotate("Reward hacking:\nFDM off inflates reward 3–10×\nwhile RR collapses",
                xy=(200, 0.35), xytext=(210, 0.55), fontsize=10, color="darkred",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="darkred", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="darkred", alpha=0.9))

    # 参考分区（示意）
    ax.axhline(y=0.56, color="gray", linestyle=":", linewidth=1, alpha=0.6)
    ax.text(-5, 0.575, "flat-zone minimum RR = 0.56", fontsize=8, color="gray")

    ax.set_xlabel("Evaluation Cumulative Reward (rew_mean, greedy, 100 episodes)")
    ax.set_ylabel("Evaluation Greedy Rescue Rate (RR)")
    ax.set_title("Figure 4. Reward Hacking: FDM off Collects High Reward while Rescue Rate Collapses")
    ax.set_xlim(-30, 260)
    ax.set_ylim(-0.06, 0.85)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, "fig4_reward_hacking")


# ============================================================
# 主函数
# ============================================================
def main():
    print(f"Generating paper v2 figures to: {OUT_DIR}")
    plot_alpha_sweep()
    plot_fdm_ablation()
    plot_train_eval_gap()
    plot_reward_hacking()
    print("\nAll 4 figures generated successfully.")
    print(f"Output directory: {OUT_DIR}")
    # 列出生成的文件
    for f in sorted(OUT_DIR.glob("fig*_*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
