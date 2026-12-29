"""Reproduce the seed-level statistics and figures reported in the manuscript.

Inputs (all under ``analysis/data``):
  reeval/<run>__greedy.json, reeval/<run>__eps.json
      Per-run evaluation results (100 fixed episodes, original reward,
      fix_share_reward=False for every condition).
  training_summary.json
      Per-run training summaries (phase-3 rescue rate, realised env steps,
      derived gradient-update counts, end-of-phase epsilon).
  baseline_results.json
      Heuristic baseline evaluations under the same 100-episode protocol.
  determinism.json
      Duplicate seed-42 comparison summary.

Outputs (under ``analysis/results`` and ``analysis/figures``):
  corrected_stats.json
  fig1_fdm_ablation_corrected.png
  fig2_reward_hacking_corrected.png
  fig3_train_eval_gap_corrected.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REEVAL = DATA / "reeval"
OUT = HERE / "results"
FIG = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.dpi": 300})

CELLS = {
    "fdmon": [f"fdmon_s{s}" for s in range(42, 52)],
    "fdmoff": [f"fdmoff_s{s}" for s in range(42, 52)],
    "sharefix": [f"sharefix_s{s}" for s in range(42, 47)],
}


def load_run(name: str, train_summary: dict) -> dict:
    rec = {"dir": name, "seed": name.split("_s")[-1]}
    for proto, suffix in (("greedy", "greedy"), ("eps", "eps")):
        fp = REEVAL / f"{name}__{suffix}.json"
        if not fp.exists():
            rec[proto] = None
            continue
        j = json.loads(fp.read_text(encoding="utf-8"))
        rec[proto] = {
            "rr": j["rr_mean"],
            "rr_std": j.get("rr_std"),
            "dr": j["dr_mean"],
            "rew": j["rew_mean"],
            "steps": j["steps_mean"],
            "reward_per_step": j.get("reward_per_step_mean"),
            "shares": j.get("shares_mean"),
            "unnecessary_shares": j.get("unnecessary_shares_mean"),
            "share_reward": j.get("share_reward_mean"),
            "action_fractions": j.get("action_fractions"),
            "fix_share_reward": j.get("fix_share_reward"),
            "seed": j.get("seed"),
            "eval_rng_seed": j.get("eval_rng_seed", j.get("model_seed")),
            "run_seed": j.get("run_seed"),
            "released_checkpoint": j.get("released_checkpoint"),
        }
    ts = train_summary.get(name, {})
    rec["train_phase3_rr"] = ts.get("train_phase3_rr")
    rec["train_last100_rr"] = ts.get("train_last100_rr")
    rec["exposure"] = ts.get("exposure")
    return rec


def summarize(vals) -> dict:
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        h = float(stats.t.interval(0.95, n - 1, loc=mean, scale=sd / np.sqrt(n))[1] - mean)
    else:
        h = float("nan")
    return {"n": n, "mean": mean, "sd": sd, "ci95_half": h, "vals": vals.tolist()}


def paired(a, b) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    n = len(diff)
    out = {"n": n, "delta": float(diff.mean()), "diffs": diff.tolist()}
    if n < 2:
        out.update({"sd_diff": 0.0, "ci95_half": float("nan"), "t": float("nan"),
                    "p": float("nan"), "dz": float("nan"), "wilcoxon_p": float("nan")})
        return out
    t_res = stats.ttest_rel(a, b)
    sd = float(diff.std(ddof=1))
    out.update({
        "sd_diff": sd,
        "ci95_half": float(stats.t.interval(0.95, n - 1, loc=diff.mean(),
                                            scale=sd / np.sqrt(n))[1] - diff.mean()),
        "t": float(t_res.statistic),
        "p": float(t_res.pvalue),
        "dz": float(diff.mean() / sd) if sd > 0 else float("nan"),
    })
    try:
        w = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="exact")
        out["wilcoxon_p"] = float(w.pvalue)
    except Exception:
        out["wilcoxon_p"] = float("nan")
    return out


def main():
    train_summary = json.loads((DATA / "training_summary.json").read_text(encoding="utf-8"))
    runs = {}
    for cell, names in CELLS.items():
        loaded = [load_run(n, train_summary) for n in names]
        runs[cell] = [r for r in loaded
                      if r["greedy"] is not None and r["eps"] is not None
                      and r.get("train_phase3_rr") is not None]
        if len(runs[cell]) != len(loaded):
            print(f"WARNING {cell}: {len(runs[cell])}/{len(loaded)} complete")

    stats_out = {
        "definitions": {
            "reward_per_step_table1": "ratio of cell mean episode reward to cell mean episode steps",
            "reward_per_step_baselines": "mean episode reward divided by mean episode steps",
        },
        "cells": {},
        "contrasts": {},
        "runs": runs,
    }

    for cell, rs in runs.items():
        def agg(proto, key):
            vals = [r[proto][key] for r in rs if r[proto].get(key) is not None]
            return summarize(vals)
        stats_out["cells"][cell] = {
            "n": len(rs),
            "greedy_rr": summarize([r["greedy"]["rr"] for r in rs]),
            "eps_rr": summarize([r["eps"]["rr"] for r in rs]),
            "greedy_dr": summarize([r["greedy"]["dr"] for r in rs]),
            "greedy_rew": summarize([r["greedy"]["rew"] for r in rs]),
            "eps_rew": summarize([r["eps"]["rew"] for r in rs]),
            "greedy_steps": agg("greedy", "steps"),
            "greedy_reward_per_step_mean_of_runs": agg("greedy", "reward_per_step"),
            "greedy_shares": agg("greedy", "shares"),
            "greedy_unnecessary_shares": agg("greedy", "unnecessary_shares"),
            "greedy_share_reward": agg("greedy", "share_reward"),
            "train_phase3_rr": summarize([r["train_phase3_rr"] for r in rs]),
            "train_last100_rr": summarize([r["train_last100_rr"] for r in rs
                                           if r.get("train_last100_rr") is not None]),
            "collapse_count_greedy_lt045": int(sum(r["greedy"]["rr"] < 0.45 for r in rs)),
        }
        stats_out["cells"][cell]["train_minus_eval"] = summarize(
            np.array([r["train_phase3_rr"] for r in rs]) - np.array([r["greedy"]["rr"] for r in rs])
        )
        # Table 1 reward/step uses the ratio of cell means (not the mean of
        # per-run ratios), matching the reward and steps columns of the table.
        _rew = stats_out["cells"][cell]["greedy_rew"]["mean"]
        _steps = stats_out["cells"][cell]["greedy_steps"]["mean"]
        stats_out["cells"][cell]["greedy_reward_per_step_ratio"] = (
            float(_rew / _steps) if _steps > 0 else 0.0
        )
        # realized training exposure (final-phase-only 200-episode runs)
        exp = [r["exposure"] for r in rs if r.get("exposure")]
        if exp:
            stats_out["cells"][cell]["exposure"] = {
                k: summarize([e[k] for e in exp if e.get(k) is not None])
                for k in ("total_steps", "td_updates", "eps_start", "eps_end",
                          "eps_min", "eps_max", "mean_steps")
            }
        # action fractions (mean across runs)
        af_keys = ("find", "treat", "share", "refill")
        stats_out["cells"][cell]["greedy_action_fractions"] = {
            k: summarize([r["greedy"]["action_fractions"][k] for r in rs
                          if r["greedy"].get("action_fractions")]) for k in af_keys
        }

    on, off, share = runs["fdmon"], runs["fdmoff"], runs["sharefix"]
    on_by_seed = {r["seed"]: r for r in on}
    off_by_seed = {r["seed"]: r for r in off}
    common = sorted(set(on_by_seed) & set(off_by_seed))
    on_m = [on_by_seed[s] for s in common]
    off_m = [off_by_seed[s] for s in common]
    for proto in ("greedy", "eps"):
        for metric in ("rr", "rew"):
            stats_out["contrasts"][f"fdmon_vs_fdmoff_{proto}_{metric}"] = paired(
                [r[proto][metric] for r in on_m], [r[proto][metric] for r in off_m]
            )
    stats_out["contrasts"]["fdmon_vs_fdmoff_n"] = len(common)

    share_seeds = {r["seed"] for r in share}
    off3 = [off_by_seed[s] for s in sorted(share_seeds) if s in off_by_seed]
    on3 = [on_by_seed[s] for s in sorted(share_seeds) if s in on_by_seed]
    for ref_name, ref_runs in (("fdmoff", off3), ("fdmon", on3)):
        for metric in ("rr", "rew"):
            stats_out["contrasts"][f"sharefix_vs_{ref_name}_greedy_{metric}"] = paired(
                [r["greedy"][metric] for r in share], [r["greedy"][metric] for r in ref_runs]
            )
    # process-count contrasts (original reward evaluation)
    for metric, key in (("shares", "shares"), ("unnecessary_shares", "unnecessary_shares"),
                        ("share_reward", "share_reward")):
        stats_out["contrasts"][f"sharefix_vs_fdmoff_greedy_{metric}"] = paired(
            [r["greedy"][key] for r in share], [r["greedy"][key] for r in off3]
        )
        stats_out["contrasts"][f"sharefix_vs_fdmon_greedy_{metric}"] = paired(
            [r["greedy"][key] for r in share], [r["greedy"][key] for r in on3]
        )

    # heuristic baselines
    bpath = DATA / "baseline_results.json"
    if bpath.exists():
        stats_out["baselines"] = json.loads(bpath.read_text(encoding="utf-8"))
    dpath = DATA / "determinism.json"
    if dpath.exists():
        stats_out["determinism"] = json.loads(dpath.read_text(encoding="utf-8"))

    (OUT / "corrected_stats.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    # ---------------- figures
    COLORS = {"fdmon": "#2b6cb0", "fdmoff": "#c53030", "sharefix": "#2f855a"}
    LABELS = {
        "fdmon": f"FDM on (n={len(on)})",
        "fdmoff": f"FDM off (n={len(off)})",
        "sharefix": f"FDM off + SHARE-fix (n={len(share)})",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax, title in ((axes[0], "Greedy rescue rate"),
                      (axes[1], "ε-greedy rescue rate (ε=0.05)"),
                      (axes[2], "Greedy evaluation reward (original reward)")):
        for i, (cell, rs) in enumerate(runs.items()):
            if title.startswith("Greedy evaluation"):
                vals = [r["greedy"]["rew"] for r in rs]
            elif title.startswith("Greedy rescue"):
                vals = [r["greedy"]["rr"] for r in rs]
            else:
                vals = [r["eps"]["rr"] for r in rs]
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.bar(i, m, yerr=sd, capsize=4, color=COLORS[cell], alpha=0.75, width=0.65)
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals,
                       color="black", s=18, zorder=3)
        ax.set_xticks(np.arange(len(runs)))
        ax.set_xticklabels([LABELS[c].replace(" (", "\n(") for c in runs], fontsize=8)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_fdm_ablation_corrected.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for cell, rs in runs.items():
        xs = [r["greedy"]["rew"] for r in rs]
        ys = [r["greedy"]["rr"] for r in rs]
        ax.scatter(xs, ys, color=COLORS[cell], label=LABELS[cell], s=55,
                   alpha=0.85, edgecolor="white")
    ax.set_xlabel("Greedy evaluation cumulative reward (original reward)")
    ax.set_ylabel("Greedy rescue rate")
    ax.set_title("Reward–rescue signature (corrected runs, original reward)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_reward_hacking_corrected.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for cell, rs in runs.items():
        xs = [r["greedy"]["rr"] for r in rs]
        ys = [r["train_phase3_rr"] for r in rs]
        ax.scatter(xs, ys, color=COLORS[cell], label=LABELS[cell], s=55,
                   alpha=0.85, edgecolor="white")
    lim = max(1.0, max(r["train_phase3_rr"] for rs in runs.values() for r in rs))
    ax.plot([0, lim], [0, lim], "k--", linewidth=1, alpha=0.6)
    ax.set_xlabel("Greedy evaluation rescue rate")
    ax.set_ylabel("Training phase-3 rescue rate")
    ax.set_title("Train–eval gap (corrected runs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_train_eval_gap_corrected.png")
    plt.close(fig)

    print("wrote", OUT / "corrected_stats.json")


if __name__ == "__main__":
    main()
