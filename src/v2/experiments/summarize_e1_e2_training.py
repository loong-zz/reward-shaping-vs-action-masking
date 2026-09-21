"""
快速汇总 E1 (α 扫描) 和 E2 (FDM ablation) 训练结果。
提取 final_phase (num_agents=15) 最后 10 条记录的 RR 和 reward_sum 均值。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

def extract_final_phase_stats(jsonl_path):
    """提取 final_phase (num_agents=15) 最后 10 条记录的 RR 和 reward_sum 均值。"""
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("num_agents") == 15:
                    records.append(rec)
            except json.JSONDecodeError:
                continue
    if not records:
        return None, None, 0
    last10 = records[-10:]
    rr = sum(r.get("rescue_rate", 0) for r in last10) / len(last10)
    rew = sum(r.get("reward_sum", 0) for r in last10) / len(last10)
    return rr, rew, len(records)

# ===== E1: α 扫描 =====
print("=" * 90)
print("E1: α 扫描训练结果汇总 (final_phase 最后 10 条 RR/rew 均值)")
print("=" * 90)
alpha_values = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
seeds = [42, 43, 44]
print(f"\n{'α':>6} | {'s42 RR':>8} {'s42 Rew':>10} | {'s43 RR':>8} {'s43 Rew':>10} | {'s44 RR':>8} {'s44 Rew':>10} | {'Mean RR':>8} {'Mean Rew':>10}")
print("-" * 90)
e1_data = {}
for alpha in alpha_values:
    rrs, rews = [], []
    row = f"{alpha:>6} |"
    for seed in seeds:
        d = ROOT / f"train_v2_e1_a{alpha}_s{seed}"
        rr, rew, n = extract_final_phase_stats(d / "training.jsonl")
        rrs.append(rr or 0)
        rews.append(rew or 0)
        row += f" {rr or 0:>8.4f} {rew or 0:>10.2f} |"
    mean_rr = sum(rrs) / 3
    mean_rew = sum(rews) / 3
    e1_data[alpha] = (mean_rr, mean_rew)
    row += f" {mean_rr:>8.4f} {mean_rew:>10.2f}"
    print(row)

# ===== E2: FDM ablation =====
print("\n" + "=" * 90)
print("E2: FDM ablation 训练结果汇总 (final_phase 最后 10 条 RR/rew 均值)")
print("=" * 90)
fdm_states = [("on", 1), ("off", 0)]
egt_modes = ["dynamic", "fixed", "off"]
print(f"\n{'FDM':>6} | {'EGT':>8} | {'s42 RR':>8} | {'s43 RR':>8} | {'s44 RR':>8} | {'Mean RR':>8} | {'Mean Rew':>10}")
print("-" * 80)
e2_data = {}
for fdm_label, _ in fdm_states:
    for egt in egt_modes:
        rrs, rews = [], []
        row = f"{fdm_label:>6} | {egt:>8} |"
        for seed in seeds:
            d = ROOT / f"train_v2_e2_fdm{fdm_label}_{egt}_s{seed}"
            rr, rew, n = extract_final_phase_stats(d / "training.jsonl")
            rrs.append(rr or 0)
            rews.append(rew or 0)
            row += f" {rr or 0:>8.4f} |"
        mean_rr = sum(rrs) / 3
        mean_rew = sum(rews) / 3
        e2_data[(fdm_label, egt)] = (mean_rr, mean_rew)
        row += f" {mean_rr:>8.4f} | {mean_rew:>10.2f}"
        print(row)

# ===== 关键观察 =====
print("\n" + "=" * 90)
print("关键观察")
print("=" * 90)

# E1: reward_sum 放大效应
print("\nE1 reward_sum 放大效应 (vs α=0.0 基线):")
base_rew = e1_data[0.0][1]
for alpha in alpha_values:
    rr, rew = e1_data[alpha]
    ratio = rew / base_rew if base_rew > 0 else 0
    print(f"  α={alpha:>5}: RR={rr:.4f}, Rew={rew:.2f}, 放大{ratio:.1f}x")

# E2: FDM on vs off
print("\nE2 FDM on vs off (Mean RR):")
for egt in egt_modes:
    on_rr = e2_data[("on", egt)][0]
    off_rr = e2_data[("off", egt)][0]
    diff = on_rr - off_rr
    print(f"  EGT={egt:>8}: on={on_rr:.4f}, off={off_rr:.4f}, diff={diff:+.4f}")
