"""Compute SHA-256 fingerprints of the initial Q-network and mixer weights.

The released runs construct a fresh ``MARLLayer`` immediately after
``set_seed(run_seed)`` (final-phase-only protocol).  This script replays that
construction for each run seed with the release code and hashes the initial
``q_net`` and ``mixer`` state dictionaries.  Same-seed FDM-on and FDM-off
constructions are checked to produce identical fingerprints; this is an
independent check of the paired-initial-weight claim in addition to the
regression test (the released ``best.pt`` files are post-training weights).

Output: analysis/data/initial_weight_fingerprints.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from v2.algorithms.egt_layer import EGTLayer, EGTConfig  # noqa: E402
from v2.algorithms.marl_layer import MARLConfig, MARLLayer  # noqa: E402
from v2.environments.disaster_sim import DisasterSim  # noqa: E402
from v2.experiments.train import STATE_DIM, set_seed  # noqa: E402
from v2.utils.config import TrainingConfig  # noqa: E402
from v2.utils.env_spec import ACTION_DIM, DEFAULT_OBS_SPEC  # noqa: E402


def state_dict_sha256(state_dict: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def build_initial_marl(seed: int, functional_mask: bool) -> MARLLayer:
    cfg = TrainingConfig(seed=seed, num_episodes=200)
    phase = cfg.curriculum[-1]
    set_seed(seed)
    # Mirror the object construction order of train() before MARLLayer.
    DisasterSim(
        seed=seed,
        map_size=cfg.map_size,
        num_agents=phase["num_agents"],
        num_casualties=phase["num_casualties"],
        num_depots=cfg.num_depots,
        disaster_severity=cfg.disaster_severity,
        malicious_ratio=cfg.malicious_ratio,
        max_steps=cfg.max_steps_per_episode,
        fix_share_reward=False,
    )
    EGTLayer(EGTConfig(
        ema_alpha=cfg.ema_alpha,
        lambda_anchor=phase["lambda_anchor"],
        lambda_anchor_blend=cfg.lambda_anchor_blend,
    ))
    marl_cfg = MARLConfig(
        hidden_dim=cfg.hidden_dim,
        learning_rate=cfg.learning_rate * phase["lr_mult"],
        gamma=cfg.gamma,
        eps_start=phase["eps_start"],
        eps_end=phase["eps_end"],
        eps_decay_steps=cfg.eps_decay_steps,
        grad_clip=cfg.grad_clip,
        target_update_interval=cfg.target_update_interval,
        use_functional_mask=functional_mask,
    )
    return MARLLayer(
        obs_dim=DEFAULT_OBS_SPEC.dim,
        action_dim=ACTION_DIM,
        num_agents=phase["num_agents"],
        config=marl_cfg,
        state_dim=STATE_DIM,
        seed=seed,
    )


def main() -> None:
    seeds = list(range(42, 52))
    records = {}
    all_pairs_equal = True
    for seed in seeds:
        on = build_initial_marl(seed, functional_mask=True)
        off = build_initial_marl(seed, functional_mask=False)
        on_q = state_dict_sha256(on.q_net.state_dict())
        on_m = state_dict_sha256(on.mixer.state_dict())
        off_q = state_dict_sha256(off.q_net.state_dict())
        off_m = state_dict_sha256(off.mixer.state_dict())
        pair_equal = (on_q == off_q) and (on_m == off_m)
        all_pairs_equal = all_pairs_equal and pair_equal
        records[str(seed)] = {
            "q_net_sha256": on_q,
            "mixer_sha256": on_m,
            "fdm_on_equals_fdm_off": pair_equal,
        }
        print(seed, "q_net", on_q[:16], "mixer", on_m[:16], "pair_equal", pair_equal)

    out = {
        "description": (
            "SHA-256 fingerprints of the initial q_net and mixer state_dicts "
            "constructed by the released code after set_seed(run_seed) under the "
            "final-phase-only protocol (15 agents, 50 casualties, hidden_dim=64, "
            "state_dim=12). Computed offline by replaying construction; no training."
        ),
        "method": "set_seed(seed); construct DisasterSim, EGTLayer, MARLLayer; "
                  "hash sorted state_dict keys/shapes/dtypes/bytes",
        "all_same_seed_pairs_identical": all_pairs_equal,
        "seeds": seeds,
        "records": records,
    }
    out_path = ROOT / "analysis" / "data" / "initial_weight_fingerprints.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("all same-seed pairs identical:", all_pairs_equal)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
