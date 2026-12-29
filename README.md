# Reward Shaping vs Action Masking (DisasterSim v2 / QMIX)

Code, tests, analysis scripts and per-seed evaluation JSON for a seeded
single-simulator study of a role-based Functional Differentiation Mask (FDM)
in QMIX for disaster medical resource allocation, together with an
implementation audit of the experimental pipeline.

This repository contains **no manuscript files**. All reported models are
final-phase-only 200-episode runs (15 agents, 50 casualties, 30×30 grid)
trained with the released code after the EGT reset-ordering fix; per-run
training logs and best checkpoints (26 `best.pt` files: 25 reported models plus
the duplicate seed-42 check) are tracked in Git under `analysis/models/`.

## Layout

```
src/
  v2/
    algorithms/       QMIX (MARL layer), EGT layer, WQMIX/QPLEX (not used in paper)
    environments/     DisasterSim v2
    experiments/      train.py, evaluate.py, evaluate_baselines.py
    utils/            config, env spec, replay buffer, episode reset helper
    tests/            unit and regression tests (124 tests)
  utils/
    fairness.py       Gini coefficient used by the environment
analysis/
  analyze.py          seed-level statistics and figures from analysis/data
  data/reeval/        per-run evaluation JSON (greedy and eps-greedy)
  data/training_summary.json
  data/baseline_results.json
  data/determinism.json
  data/initial_weight_fingerprints.json   SHA-256 of initial Q/mixer weights by seed
  models/<run>/       best.pt, training.jsonl and run_meta.json for each run
  results/            generated corrected_stats.json
  figures/            generated figures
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

This writes `analysis/results/corrected_stats.json` and the three figures
under `analysis/figures/`.

## Reported conditions

| Condition | Seeds | Training flag | Evaluation reward |
|---|---|---|---|
| FDM on | 42–51 | `functional_mask=1` | original (`fix_share_reward=False`) |
| FDM off | 42–51 | `functional_mask=0` | original |
| FDM off + SHARE-fix | 42–46 | `functional_mask=0, fix_share_reward=True` | original |
| Duplicate FDM on seed 42 | 42 | `functional_mask=1` | determinism check |

All runs are **final-phase-only 200 episodes** (15 agents, 50 casualties,
30×30 grid, batch size 32, replay capacity 50,000, γ = 0.99), with paired run
seeds and identical fresh initial weights for FDM on/off. Episode length
depends on the mask, so realised environment steps and gradient updates differ
between FDM on and FDM off; `analysis/data/training_summary.json` records the
realised exposure for each run. Earlier 700-episode curriculum runs (in which
the network and buffer were reset at each agent-count phase switch, leaving
only the last 200 episodes for the final model) are superseded and not used in
any reported statistic.

## Implementation notes

- **Mask semantics:** the same mask (`_build_mask_tensor`) is used for
  behaviour selection and for the next-state argmax in the Double-DQN target.
  FDM excludes SHARE for all types; when FDM is off the base strategy mask
  (FAIR / EFFICIENT / BALANCED) is retained, with dynamic REFILL allowed below
  a 20% resource ratio.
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
  (`use_action_mask`, `use_functional_mask`, `use_dynamic_mask`).
- **Heuristic baselines:** `random` samples uniformly over all 12 actions with
  no mask and no EGT signal; `strict_treat` treats when resourced else refills
  (no SHARE); `fcfs` and `greedy` treat with probability 0.8 and SHARE with
  probability 0.2 when resourced, else refill, with REFILL thresholds of 0%
  and 50% of capacity; `priority` always treats when resourced (no SHARE
  sampling) and refills below 30% of capacity. None of them uses a severity
  ranking; the legacy names `greedy`/`priority` are kept for continuity.
  Targets (nearest casualty/depot) are selected by the environment.

## Known protocol notes

1. All reported checkpoints are **final-phase-only 200-episode runs** trained
   from a fresh network and buffer at episode 0 with `set_seed(run seed)`.
   Same-seed FDM on/off runs therefore share initial network weights,
   environment seeds and exploration RNG state. The contrast is still a
   composite mask effect: realised environment steps and gradient updates
   differ because episode length depends on the mask (about 3.4× more steps
   for FDM off).
2. Earlier 700-episode curriculum runs are superseded: `train.py` rebuilt the
   network and buffer at the 5→8 and 8→15 agent phase switches, so their final
   model had effectively trained only on the last 200 episodes and did not
   share initial weights across masks.
3. No component ablation, fixed-budget sensitivity experiment, pure mask-free
   learned baseline or second algorithm/simulator was run.

## License

MIT License; see [LICENSE](LICENSE).
