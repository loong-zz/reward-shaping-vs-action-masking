"""E1 + E2 评估结果完整汇总"""
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[3]

def load(model_dir, mode):
    f = model_dir / f"eval_{mode}.json"
    if not f.exists(): return None
    with open(f, encoding="utf-8") as fh: return json.load(fh)

def fmt(values):
    valid = [v for v in values if v is not None]
    if not valid: return "N/A"
    m = sum(valid)/len(valid)
    s = st.pstdev(valid) if len(valid) > 1 else 0
    return f"{m:.4f} ± {s:.4f}"

# ============ E1: α 扫描 ============
print("=" * 90)
print("E1: Reward Shaping α 扫描（QMIX + FDM on, EGT dynamic, 3 seeds × 100 ep）")
print("=" * 90)
print(f"{'α':>6} | {'Greedy RR':>18} | {'ε-greedy RR':>18} | {'Greedy DR':>18}")
print("-" * 75)
alpha_values = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
for alpha in alpha_values:
    g_rrs, e_rrs, g_drs = [], [], []
    for seed in [42, 43, 44]:
        d = ROOT / f"train_v2_e1_a{alpha}_s{seed}"
        g = load(d, "greedy")
        e = load(d, "eps_greedy")
        if g:
            g_rrs.append(g.get("rr_mean", 0))
            g_drs.append(g.get("dr_mean", 0))
        if e:
            e_rrs.append(e.get("rr_mean", 0))
    print(f"{alpha:>6} | {fmt(g_rrs):>18} | {fmt(e_rrs):>18} | {fmt(g_drs):>18}")

# ============ E2: FDM Ablation ============
print("\n" + "=" * 90)
print("E2: FDM Controlled Ablation（相同训练配置, 仅切换 FDM on/off, 3 seeds × 100 ep）")
print("=" * 90)
print(f"{'FDM':>8} {'EGT':>10} | {'Greedy RR':>18} | {'ε-greedy RR':>18} | {'Greedy DR':>18}")
print("-" * 85)
for fdm in ["fdmon", "fdmoff"]:
    for egt in ["dynamic", "fixed", "off"]:
        g_rrs, e_rrs, g_drs = [], [], []
        for seed in [42, 43, 44]:
            d = ROOT / f"train_v2_e2_{fdm}_{egt}_s{seed}"
            g = load(d, "greedy")
            e = load(d, "eps_greedy")
            if g:
                g_rrs.append(g.get("rr_mean", 0))
                g_drs.append(g.get("dr_mean", 0))
            if e:
                e_rrs.append(e.get("rr_mean", 0))
        fdm_label = "FDM on" if fdm == "fdmon" else "FDM off"
        print(f"{fdm_label:>8} {egt:>10} | {fmt(g_rrs):>18} | {fmt(e_rrs):>18} | {fmt(g_drs):>18}")

# ============ 关键对比 ============
print("\n" + "=" * 90)
print("关键对比")
print("=" * 90)
# FDM on vs off（EGT fixed，最优配置）
fdm_on_fixed = []
fdm_off_fixed = []
for seed in [42, 43, 44]:
    d_on = ROOT / f"train_v2_e2_fdmon_fixed_s{seed}"
    d_off = ROOT / f"train_v2_e2_fdmoff_fixed_s{seed}"
    g_on = load(d_on, "greedy")
    g_off = load(d_off, "greedy")
    if g_on: fdm_on_fixed.append(g_on.get("rr_mean", 0))
    if g_off: fdm_off_fixed.append(g_off.get("rr_mean", 0))
if fdm_on_fixed and fdm_off_fixed:
    diff = sum(fdm_on_fixed)/len(fdm_on_fixed) - sum(fdm_off_fixed)/len(fdm_off_fixed)
    print(f"FDM on vs off (EGT fixed, greedy): {fmt(fdm_on_fixed)} vs {fmt(fdm_off_fixed)}")
    print(f"  FDM 贡献: +{diff:.4f} ({diff*100:.1f}%)")

# α=0 vs α=4（reward shaping 相变）
a0 = []
a4 = []
for seed in [42, 43, 44]:
    d0 = ROOT / f"train_v2_e1_a0.0_s{seed}"
    d4 = ROOT / f"train_v2_e1_a4.0_s{seed}"
    g0 = load(d0, "greedy")
    g4 = load(d4, "greedy")
    if g0: a0.append(g0.get("rr_mean", 0))
    if g4: a4.append(g4.get("rr_mean", 0))
if a0 and a4:
    diff = sum(a4)/len(a4) - sum(a0)/len(a0)
    print(f"α=0.0 vs α=4.0 (greedy): {fmt(a0)} vs {fmt(a4)}")
    print(f"  Reward shaping 相变: {diff:.4f} ({diff*100:.1f}%)")
