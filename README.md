# Reward Shaping vs Action Masking (DisasterSim v2 / QMIX)

Code, tests, analysis scripts and per-seed evaluation JSON for a seeded
single-simulator study of a role-based Functional Differentiation Mask (FDM)
in QMIX for disaster medical resource allocation, together with an
implementation audit of the experimental pipeline.

This repository contains **no manuscript files**. It covers three protocols
trained with the released code after the EGT reset-ordering fix: the main
final-phase-only 200-episode comparison (25 reported models plus one duplicate
seed-42 check), a 30-run mask component ablation (10 seeds each for
`base_noshare`, `fdm_no_rescond`, `fdm_no_type`), and a 50-run fixed-budget
comparison (10 seeds each for FDM on/off and the three component arms, 100,000
environment steps, checkpoints on a common 10,000-step grid). Per-run training
logs and best checkpoints (106 `best.pt` files: 105 reported models plus the
duplicate) are tracked in Git under `analysis/models/`.

## Layout

```
src/
  v2/
    algorithms/       QMIX (MARL layer), EGT layer, WQMIX/QPLEX (not used in paper)
    environments/     DisasterSim v2
    experiments/      train.py, evaluate.py, evaluate_baselines.py
    utils/            config, env spec, replay buffer, episode reset helper
    tests/            unit and regression tests (127 tests)
  utils/
    fairness.py       Gini coefficient used by the environment
analysis/
  analyze.py          seed-level statistics and figures from analysis/data
  data/reeval/        per-run evaluation JSON (greedy and eps-greedy; 210 files)
  data/training_summary.json
  data/baseline_results.json
  data/determinism.json
  data/initial_weight_fingerprints.json   SHA-256 of initial Q/mixer weights by seed
  models/<run>/       best.pt, training.jsonl and run_meta.json for each run
  results/            generated corrected_stats.json
  figures/            generated figures (main 3 plus component-ablation, fixed-budget, fixed-budget component)
```

## Environment

Tested with Python 3.10–3.13, PyTorch CPU, NumPy 2.x.

```bash
python -m pip install -r requirements.txt
```

## Quick commands

Run all tests:

```bash
python -m pytest src/v2/tests -q
```

Train one FDM-on run (seed 42, final-phase-only 200 episodes):

```bash
OMP_NUM_THREADS=1 python -m src.v2.experiments.train \
  --final_phase_only --num_episodes 200 --checkpoint_interval 25 \
  --save_dir runs_final_phase/fdmon_s42 --seed 42 \
  --functional_mask 1 --fairness_alpha 0.0 --fairness_mode none --egt_mode dynamic
```

FDM off uses `--functional_mask 0`; SHARE-fix adds `--fix_share_reward`
(training-time reward patch only). `--final_phase_only` runs the final
curriculum phase (15 agents, 50 casualties, lr×1.0, ε 0.2→0.05,
λ_anchor 0.75) from episode 0 with a fresh network and buffer initialized
after `set_seed(run seed)`. Same-seed FDM-on/off runs therefore share identical
initial network weights, environment seeds and exploration RNG state.

Component ablations use `--mask_mode` (200 episodes, same protocol):

```bash
# base strategy mask with SHARE removed, dynamic REFILL retained
--mask_mode base_noshare
# FDM without resource-conditioned TREAT/REFILL switching
--mask_mode fdm_no_rescond
# FDM without agent-type alignment (all agents use the resource-conditioned mask)
--mask_mode fdm_no_type
```

Fixed-budget runs use `--max_env_steps 100000` and
`--checkpoint_interval_steps 10000` (with `--num_episodes 1200` as an upper
bound; training stops at the first episode boundary after 100,000 environment
steps). FDM on (`--mask_mode fdm`), FDM off (`--mask_mode base`) and the three
component arms (`--mask_mode base_noshare`, `fdm_no_rescond`, `fdm_no_type`)
all save checkpoints and update the EMA-best rule on the same 10,000-step grid,
giving 10 candidate checkpoints per run and nearly identical realized exposure
(about 100.1–100.4k steps, 10.0–10.2k TD updates, ε = 0.05).

Evaluate a checkpoint (greedy; ε-greedy adds `--no_greedy --eps 0.05`):

```bash
OMP_NUM_THREADS=1 python -m src.v2.experiments.evaluate \
  --checkpoint runs_final_phase/fdmon_s42/best.pt \
  --num_episodes 100 --seed 1000 --eval_rng_seed 42 \
  --num_agents 15 --num_casualties 50 --max_steps 1200 \
  --map_size 30 30 --disaster_severity medium --num_depots 3 \
  --lambda_anchor 0.75 \
  --out reeval/final_fdmon_s42__greedy.json
```

All models—including SHARE-fix—are evaluated under the **original reward**
(`fix_share_reward=False`); do not pass `--fix_share_reward` at evaluation
time when reproducing the paper's tables. Evaluation JSON records the
environment seed range (1000–1099), the evaluation RNG seed (`eval_rng_seed`),
the trained run's seed (`run_seed`, read from the checkpoint `run_meta`),
grid, max steps, mask flags, reward mode, steps, reward per step (mean
episode reward divided by mean episode steps for that evaluation),
SHARE/unnecessary-transfer counts, SHARE bonus and action fractions.

Evaluate the `strict_treat` rule baseline and other heuristics under the same
protocol:

```bash
OMP_NUM_THREADS=1 python -m src.v2.experiments.evaluate_baselines \
  --baseline all --num_episodes 100 --seed 1000 \
  --map_size 30 30 --disaster_severity medium --num_depots 3 \
  --save_dir baseline_results
```

Reproduce statistics and figures from the archived per-seed JSON:

```bash
python analysis/analyze.py
```

This writes `analysis/results/corrected_stats.json` (main cells and contrasts
under `cells`/`contrasts`, supplementary cells and contrasts under
`supp_cells`/`supp_runs` and prefixed `contrasts` keys) and six figures under
`analysis/figures/`.

## Reported conditions

| Condition | Seeds | Training flag | Protocol | Evaluation reward |
|---|---|---|---|---|
| FDM on | 42–51 | `functional_mask=1` (`mask_mode=fdm`) | 200 episodes | original (`fix_share_reward=False`) |
| FDM off | 42–51 | `functional_mask=0` (`mask_mode=base`) | 200 episodes | original |
| FDM off + SHARE-fix | 42–46 | `functional_mask=0, fix_share_reward=True` | 200 episodes | original |
| base mask − SHARE | 42–51 | `mask_mode=base_noshare` | 200 episodes | original |
| FDM w/o resource conditioning | 42–51 | `mask_mode=fdm_no_rescond` | 200 episodes | original |
| FDM w/o type alignment | 42–51 | `mask_mode=fdm_no_type` | 200 episodes | original |
| FDM on, fixed budget | 42–51 | `mask_mode=fdm` | 100k env steps | original |
| FDM off, fixed budget | 42–51 | `mask_mode=base` | 100k env steps | original |
| base mask − SHARE, fixed budget | 42–51 | `mask_mode=base_noshare` | 100k env steps | original |
| FDM w/o resource conditioning, fixed budget | 42–51 | `mask_mode=fdm_no_rescond` | 100k env steps | original |
| FDM w/o type alignment, fixed budget | 42–51 | `mask_mode=fdm_no_type` | 100k env steps | original |
| Duplicate FDM on seed 42 | 42 | `functional_mask=1` | 200 episodes | determinism check |

All runs use the final curriculum phase (15 agents, 50 casualties, 30×30 grid,
batch size 32, replay capacity 50,000, γ = 0.99), with paired run seeds and
identical fresh initial weights for FDM on/off. In the 200-episode protocol
episode length depends on the mask, so realized environment steps and gradient
updates differ between conditions (and across the 200-episode component arms);
the fixed-budget protocol removes this difference across all five arms (about
100.1–100.4k steps, 10.0–10.2k TD updates, and ε = 0.05 for all). `analysis/data/training_summary.json` records realized
exposure for every run. Earlier 700-episode curriculum runs (in which the
network and buffer were reset at each agent-count phase switch, leaving only
the last 200 episodes for the final model) are superseded and not used in any
reported statistic.

## Implementation notes

- **Mask semantics:** the same mask (`_build_mask_tensor`) is used for
  behaviour selection and for the next-state argmax in the Double-DQN target.
  `base`: strategy mask (FAIR / EFFICIENT / BALANCED) with dynamic REFILL
  below a 20% resource ratio. `base_noshare`: same mask with SHARE removed
  (FAIR {TREAT, REFILL}, EFFICIENT {FIND}, BALANCED {REFILL}) and dynamic
  REFILL retained. `fdm`: DRONE {FIND}; treat-capable agents with resources
  {FIND, TREAT} and without resources {FIND, REFILL}. `fdm_no_rescond`:
  treat-capable agents {FIND, TREAT, REFILL} regardless of resource state,
  DRONE {FIND}. `fdm_no_type`: all agents with resources {FIND, TREAT}, without
  resources {FIND, REFILL}. No variant allows SHARE except `base`.
- **Exploration:** NoisyLinear is instantiated but kept in `eval()` (μ-only)
  in both behaviour selection and TD learning; exploration is ε-greedy.
- **Seeding:** `set_seed` seeds Python, NumPy and PyTorch; the environment,
  exploration RNG and replay sampler are bound to the run seed. Evaluation
  takes an explicit `--eval_rng_seed` (42 in the paper; `--model_seed` is
  accepted as a compatibility alias for the same evaluation action-sampling
  RNG) and records the evaluated model's `run_seed` from the checkpoint.
- **Reset order:** `reset_episode(env, egt)` resets EGT before `env.reset()`
  so the first observation uses uniform `p` and the phase `λ` anchor.
- **SHARE-fix:** `fix_share_reward` changes the training reward so SHARE pays
  only when the recipient lacks the resource. It is a reward-patch
  intervention, not a SHARE-removal component ablation. Evaluation under the
  original reward shows the policy still performs many unnecessary transfers.
- **Metadata:** training logs record seed, grid, max steps, mask/reward flags,
  per-episode and cumulative TD updates; `run_meta.json` and checkpoints carry
  the curriculum mode, effective phase definition and initialisation seed;
  evaluation JSON records the environment seed range, `eval_rng_seed`,
  `run_seed`, reward mode, process counts and the mask flags
  (`use_action_mask`, `use_functional_mask`, `use_dynamic_mask`; the 80
  supplementary runs also record `mask_mode`, while the 25 main runs record the
  equivalent `functional_mask`/`use_functional_mask` flags).
- **Heuristic baselines:** `random` samples uniformly over all 12 actions with
  no mask and no EGT signal; `strict_treat` treats when resourced else refills
  (no SHARE); `fcfs` and `greedy` treat with probability 0.8 and SHARE with
  probability 0.2 when resourced, else refill, with REFILL thresholds of 0%
  and 50% of capacity; `priority` always treats when resourced (no SHARE
  sampling) and refills below 30% of capacity. None of them uses a severity
  ranking; the legacy names `greedy`/`priority` are kept for continuity.
  Targets (nearest casualty/depot) are selected by the environment.

## Known protocol notes

1. The main and component-ablation checkpoints are **final-phase-only
   200-episode runs** trained from a fresh network and buffer at episode 0
   with `set_seed(run seed)`. Same-seed runs therefore share initial network
   weights, environment seeds and exploration RNG state. In the 200-episode
   protocol the FDM on/off contrast is a composite mask effect under the same
   episode budget: realized environment steps and gradient updates differ
   because episode length depends on the mask (about 3.4× more steps for FDM
   off).
2. The fixed-budget protocol trains FDM on/off and the three component arms
   for 100,000 environment steps (stopping at the next episode boundary), saves
   checkpoints and updates the training-EMA best rule every 10,000 steps, and
   therefore matches realized exposure closely across all five arms while
   retaining the same paired seeds, fresh initialization and evaluation
   protocol.
3. Earlier 700-episode curriculum runs are superseded: `train.py` rebuilt the
   network and buffer at the 5→8 and 8→15 agent phase switches, so their final
   model had effectively trained only on the last 200 episodes and did not
   share initial weights across masks.
4. Remaining scope limits: no pure mask-free learned baseline, no second
   algorithm or simulator, n=10 seeds per condition (n=5 for SHARE-fix), and the
   component variants are compared with paired tests rather than equivalence
   tests; no multiplicity correction is applied to the exploratory component
   contrasts. The type-gate arm (`fdm_no_type`) removes only the mask-level
   gate; the environment still blocks DRONE treatment via `CAN_TREAT=False`.

## License

MIT License; see [LICENSE](LICENSE).
