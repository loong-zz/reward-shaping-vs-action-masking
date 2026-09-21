"""直接重新评估两个模型，验证评估结果是否真的相同。"""
from __future__ import annotations
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from v2.experiments.evaluate import evaluate

base = Path("..")

print("=== 重新评估 v36_s42 (greedy, 10 ep) ===")
res_a = evaluate(
    checkpoint_path=base / "train_v2_v36_s42" / "best.pt",
    num_episodes=10, num_agents=15, num_casualties=50,
    max_steps=1200, seed=1000, greedy=True, eval_eps=0.0,
    functional_mask=True, no_noise=True,
)
print(f"v36_s42: RR={res_a['rr_mean']:.4f} std={res_a['rr_std']:.4f} "
      f"rew={res_a['rew_mean']:.2f} steps={res_a['steps_mean']:.1f} "
      f"best={res_a['best_rr']:.4f} worst={res_a['worst_rr']:.4f}")
print(f"  RR list detail: {res_a.get('rr_mean', '?')}")

print("\n=== 重新评估 wqmix_s42 (greedy, 10 ep) ===")
res_b = evaluate(
    checkpoint_path=base / "train_v2_wqmix_s42" / "best.pt",
    num_episodes=10, num_agents=15, num_casualties=50,
    max_steps=1200, seed=1000, greedy=True, eval_eps=0.0,
    functional_mask=True, no_noise=True,
)
print(f"wqmix_s42: RR={res_b['rr_mean']:.4f} std={res_b['rr_std']:.4f} "
      f"rew={res_b['rew_mean']:.2f} steps={res_b['steps_mean']:.1f} "
      f"best={res_b['best_rr']:.4f} worst={res_b['worst_rr']:.4f}")

print("\n=== 对比 ===")
print(f"  RR same? {res_a['rr_mean'] == res_b['rr_mean']}")
print(f"  steps same? {res_a['steps_mean'] == res_b['steps_mean']}")
print(f"  rew same? {res_a['rew_mean'] == res_b['rew_mean']}")
