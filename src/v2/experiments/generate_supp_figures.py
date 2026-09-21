"""生成论文图表（IEEE T-ASE 风格）。

输出 4 张图到 doc/figures/：
  fig1_training_curves.pdf/png   - 5 算法训练曲线（final_phase，3种子均值±std）
  fig2_action_dist.pdf/png        - 动作分布对比（v22 vs v36，全局 + DRONE）
  fig3_train_eval_gap.pdf/png     - Train-Eval Gap 散点图
  fig4_drone_behavior.pdf/png     - DRONE 行为对比（v22 vs v36 三种子）
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parents[3]
FIG_DIR = BASE / "doc" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# IEEE 风格
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "QMIX_dyn": "#1f77b4",
    "QMIX_fix": "#d62728",
    "QMIX_off": "#2ca02c",
    "WQMIX": "#ff7f0e",
    "QPLEX": "#9467bd",
}
LABELS = {
    "QMIX_dyn": "QMIX (EGT dyn)",
    "QMIX_fix": "QMIX (EGT fix)",
    "QMIX_off": "QMIX (EGT off)",
    "WQMIX": "WQMIX",
    "QPLEX": "QPLEX",
}

GROUPS = {
    "QMIX_dyn": ["train_v2_v36_s42", "train_v2_v36_s43", "train_v2_v36_s44"],
    "QMIX_fix": ["train_v2_v36_fixed_s42", "train_v2_v36_fixed_s43", "train_v2_v36_fixed_s44"],
    "QMIX_off": ["train_v2_v36_off_s42", "train_v2_v36_off_s43", "train_v2_v36_off_s44"],
    "WQMIX": ["train_v2_wqmix_s42", "train_v2_wqmix_s43", "train_v2_wqmix_s44"],
    "QPLEX": ["train_v2_qplex_s42", "train_v2_qplex_s43", "train_v2_qplex_s44"],
}


def load_jsonl(path: Path):
    records = []
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def load_final_phase_rr(jsonl_path: Path):
    records = load_jsonl(jsonl_path)
    final = [r for r in records
             if r.get("num_agents") == 15 and r.get("num_casualties") == 50]
    return [r.get("rescue_rate", 0.0) for r in final]


def smooth(arr, w=10):
    arr = np.array(arr, dtype=float)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print(f"[OK] {name}.pdf / .png")


# =====================================================================
# Figure 1: Training curves (final phase, 5 algorithms)
# =====================================================================
def fig1_training_curves():
    W = 10
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for grp, dirs in GROUPS.items():
        all_smoothed = []
        for d in dirs:
            rrs = load_final_phase_rr(BASE / d / "training.jsonl")
            if rrs:
                all_smoothed.append(smooth(rrs, W))
        if not all_smoothed:
            continue
        min_len = min(len(a) for a in all_smoothed)
        arr = np.array([a[:min_len] for a in all_smoothed])
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        x = np.arange(W, W + len(mean))  # window right edge, 1-based
        ax.plot(x, mean, label=LABELS[grp], color=COLORS[grp], linewidth=1.6)
        ax.fill_between(x, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1),
                        alpha=0.18, color=COLORS[grp], linewidth=0)
    ax.set_xlabel("Episode (final phase: 15 agents / 50 casualties)")
    ax.set_ylabel("Rescue Rate (RR)")
    ax.set_title("Training Curves (3 seeds, smoothed window=10)")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(10, None)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "fig1_training_curves")


# =====================================================================
# Figure 2: Action distribution (v22 vs v36 global + DRONE)
# =====================================================================
def fig2_action_dist():
    with open(BASE / "analysis_action_dist" / "batch_action_dist_summary.json",
              encoding="utf-8") as f:
        data = json.load(f)

    by_tag = {d["tag"]: d for d in data}
    tasks = ["FIND_CASUALTY", "TREAT_CASUALTY", "SHARE_RESOURCES", "REFILL_RESOURCES"]
    task_labels = ["FIND", "TREAT", "SHARE", "REFILL"]

    # 三组：v22, v36_dyn(3种子均值), v36_fix(3种子均值)
    def mean_global(tags):
        vecs = []
        for t in tags:
            if t in by_tag:
                vecs.append([by_tag[t]["global_dist"][tk]["pct"] for tk in tasks])
        return np.mean(vecs, axis=0) if vecs else np.zeros(len(tasks))

    v22 = mean_global(["v22_s42"])
    v36_dyn = mean_global(["v36_dyn_s42", "v36_dyn_s43", "v36_dyn_s44"])
    v36_fix = mean_global(["v36_fix_s42", "v36_fix_s43", "v36_fix_s44"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    x = np.arange(len(tasks))
    w = 0.27
    bars1 = ax1.bar(x - w, v22 * 100, w, label="v22 (no FDM)", color="#888888", edgecolor="black", linewidth=0.4)
    bars2 = ax1.bar(x, v36_dyn * 100, w, label="v36 dyn (FDM)", color="#1f77b4", edgecolor="black", linewidth=0.4)
    bars3 = ax1.bar(x + w, v36_fix * 100, w, label="v36 fix (FDM)", color="#d62728", edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(task_labels)
    ax1.set_ylabel("Action proportion (%)")
    ax1.set_title("(a) Global action distribution")
    ax1.legend(loc="upper right", fontsize=7)
    ax1.grid(True, alpha=0.3, axis="y")
    ax1.set_ylim(0, 100)
    for b in list(bars1) + list(bars2) + list(bars3):
        h = b.get_height()
        if h > 1:
            ax1.text(b.get_x() + b.get_width() / 2, h + 1, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=6.5)

    # (b) DRONE action distribution
    def mean_drone(tags):
        vecs = []
        for t in tags:
            if t in by_tag and "DRONE" in by_tag[t]["by_agent_type"]:
                dr = by_tag[t]["by_agent_type"]["DRONE"]
                vecs.append([dr[tk]["pct"] for tk in tasks])
        return np.mean(vecs, axis=0) if vecs else np.zeros(len(tasks))

    v22_d = mean_drone(["v22_s42"])
    v36_dyn_d = mean_drone(["v36_dyn_s42", "v36_dyn_s43", "v36_dyn_s44"])
    v36_fix_d = mean_drone(["v36_fix_s42", "v36_fix_s43", "v36_fix_s44"])

    b1 = ax2.bar(x - w, v22_d * 100, w, label="v22 (no FDM)", color="#888888", edgecolor="black", linewidth=0.4)
    b2 = ax2.bar(x, v36_dyn_d * 100, w, label="v36 dyn (FDM)", color="#1f77b4", edgecolor="black", linewidth=0.4)
    b3 = ax2.bar(x + w, v36_fix_d * 100, w, label="v36 fix (FDM)", color="#d62728", edgecolor="black", linewidth=0.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(task_labels)
    ax2.set_ylabel("DRONE action proportion (%)")
    ax2.set_title("(b) DRONE action distribution")
    ax2.legend(loc="upper right", fontsize=7)
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_ylim(0, 105)
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        if h > 1:
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=6.5)

    fig.tight_layout()
    save(fig, "fig2_action_dist")


# =====================================================================
# Figure 3: Train-Eval Gap scatter
# =====================================================================
def fig3_train_eval_gap():
    with open(BASE / "analysis_action_dist" / "training_curves_summary.json",
              encoding="utf-8") as f:
        tc = json.load(f)
    with open(BASE / "analysis_action_dist" / "sota_comparison_summary.json",
              encoding="utf-8") as f:
        sota = json.load(f)

    # train final RR by dirname
    train_rr = {d["dirname"]: d["final_rr_mean"] for d in tc["details"]}
    # eval RR by dirname
    eval_greedy = {d["dirname"]: d["greedy_rr"] for d in sota["details"]}
    eval_eps = {d["dirname"]: d["eps_rr"] for d in sota["details"]}

    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    plotted = False
    for grp, dirs in GROUPS.items():
        tx, ty_g, ty_e = [], [], []
        for d in dirs:
            if d in train_rr and d in eval_greedy:
                tx.append(train_rr[d])
                ty_g.append(eval_greedy[d])
                ty_e.append(eval_eps[d])
        if not tx:
            continue
        ax.scatter(tx, ty_g, s=55, color=COLORS[grp], marker="o",
                   edgecolor="black", linewidth=0.5, label=f"{LABELS[grp]} (greedy)")
        ax.scatter(tx, ty_e, s=40, color=COLORS[grp], marker="^",
                   edgecolor="black", linewidth=0.5, alpha=0.7)
        plotted = True

    # y=x 参考线
    lim = [0.4, 1.05]
    ax.plot(lim, lim, "k--", linewidth=0.8, alpha=0.5, label="y = x (no gap)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Training final-phase RR (last 50 ep mean)")
    ax.set_ylabel("Evaluation RR (100 episodes)")
    ax.set_title("Train-Eval Gap: Training vs. Deployment Performance")
    # 图例说明 marker
    ax.plot([], [], "o", color="gray", markeredgecolor="black", markersize=7, label="greedy eval")
    ax.plot([], [], "^", color="gray", markeredgecolor="black", markersize=7, label="ε-greedy eval")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9, ncol=1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "fig3_train_eval_gap")


# =====================================================================
# Figure 4: DRONE behavior comparison (v22 vs v36, per agent type)
# =====================================================================
def fig4_drone_behavior():
    with open(BASE / "analysis_action_dist" / "batch_action_dist_summary.json",
              encoding="utf-8") as f:
        data = json.load(f)
    by_tag = {d["tag"]: d for d in data}
    tasks = ["FIND_CASUALTY", "TREAT_CASUALTY", "SHARE_RESOURCES", "REFILL_RESOURCES"]
    task_labels = ["FIND", "TREAT", "SHARE", "REFILL"]
    agent_types = ["DRONE", "VEHICLE", "PERSONNEL"]

    v22 = by_tag.get("v22_s42")
    # v36 fix 三种子均值
    v36_tags = ["v36_fix_s42", "v36_fix_s43", "v36_fix_s44"]

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2), sharey=True)
    x = np.arange(len(tasks))
    w = 0.38
    for i, at in enumerate(agent_types):
        ax = axes[i]
        v22_vec = []
        v36_vecs = []
        if v22 and at in v22["by_agent_type"]:
            v22_vec = [v22["by_agent_type"][at][tk]["pct"] for tk in tasks]
        for t in v36_tags:
            if t in by_tag and at in by_tag[t]["by_agent_type"]:
                v36_vecs.append([by_tag[t]["by_agent_type"][at][tk]["pct"] for tk in tasks])
        v36_vec = np.mean(v36_vecs, axis=0) if v36_vecs else np.zeros(len(tasks))

        b1 = ax.bar(x - w / 2, np.array(v22_vec) * 100, w, label="v22 (no FDM)",
                    color="#888888", edgecolor="black", linewidth=0.4)
        b2 = ax.bar(x + w / 2, v36_vec * 100, w, label="v36 fix (FDM)",
                    color="#d62728", edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels)
        ax.set_title(at)
        if i == 0:
            ax.set_ylabel("Action proportion (%)")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_ylim(0, 105)
        if i == 2:
            ax.legend(loc="upper right", fontsize=7)

    fig.suptitle("Per-agent-type action distribution (v22 vs. v36 fix)", fontsize=10, y=1.02)
    fig.tight_layout()
    save(fig, "fig4_drone_behavior")


def main():
    print(f"Output directory: {FIG_DIR}")
    fig1_training_curves()
    fig2_action_dist()
    fig3_train_eval_gap()
    fig4_drone_behavior()
    print("\nAll figures generated.")


if __name__ == "__main__":
    main()
