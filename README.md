# Reward Shaping vs Action Masking (DisasterSim v2 / QMIX)

Code, tests, analysis scripts and per-seed evaluation JSON for a seeded
single-simulator study of a role-based Functional Differentiation Mask (FDM)
in QMIX for disaster medical resource allocation, together with an
implementation audit of the experimental pipeline.

This repository contains **no manuscript files**. The reported checkpoints
were trained before the EGT reset-ordering fix (see "Known protocol notes");
the released code fixes the ordering and is used for all evaluations reported
in the paper.

## Layout

```
src/
  v2/
    algorithms/       QMIX (MARL layer), EGT layer, WQMIX/QPLEX (not used in paper)
    environments/     DisasterSim v2
    experiments/      train.py, evaluate.py, evaluate_baselines.py
    utils/            config, env spec, replay buffer, episode reset helper
    tests/            unit and regression tests (122 tests)
  utils/
    fairness.py       Gini coefficient used by the environment
analysis/
  analyze.py          seed-level statistics and figures from analysis/data
  data/reeval/        per-run evaluation JSON (greedy and eps-greedy)
  data/training_summary.json
  data/baseline_results.json
  data/determinism.json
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

Train one FDM-on run (seed 42, 700 episodes):

```bash
OMP_NUM_THREADS=1 python -m src.v2.experiments.train \
  --save_dir train_v2_corrected_fdmon_s42 --seed 42 \
  --functional_mask 1 --fairness_alpha 0.0 --fairness_mode none --egt_mode dynamic
```

FDM off uses `--functional_mask 0`; SHARE-fix adds `--fix_share_reward`
(training-time reward patch only).

Evaluate a checkpoint (greedy; ε-greedy adds `--no_greedy --eps 0.05`):

```bash
OMP_NUM_THREADS=1 python -m src.v2.experiments.evaluate \
  --checkpoint train_v2_corrected_fdmon_s42/best.pt \
  --num_episodes 100 --seed 1000 --model_seed 42 \
  --num_agents 15 --num_casualties 50 --max_steps 1200 \
  --map_size 30 30 --disaster_severity medium --num_depots 3 \
  --lambda_anchor 0.75 \
  --out reeval/train_v2_corrected_fdmon_s42__greedy.json
```

All models—including SHARE-fix—are evaluated under the **original reward**
(`fix_share_reward=False`); do not pass `--fix_share_reward` at evaluation
time when reproducing the paper's tables. Evaluation JSON records the seed
range (1000–1099), model seed, grid, max steps, mask flag, reward mode, steps,
reward per step (mean episode reward divided by mean episode steps),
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

All runs use 700 episodes (200/300/200 curriculum), 30×30 grid, 15 agents and
50 casualties in the final phase, batch size 32, replay capacity 50,000,
γ = 0.99, and paired seeds. Episode length depends on the mask, so realised
environment steps and gradient updates differ between FDM on and FDM off;
`analysis/data/training_summary.json` records the realised exposure.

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
  takes an explicit `--model_seed` (42 in the paper).
- **Reset order:** `reset_episode(env, egt)` resets EGT before `env.reset()`
  so the first observation uses uniform `p` and the phase `λ` anchor.
- **SHARE-fix:** `fix_share_reward` changes the training reward so SHARE pays
  only when the recipient lacks the resource. It is a reward-patch
  intervention, not a SHARE-removal component ablation. Evaluation under the
  original reward shows the policy still performs many unnecessary transfers.
- **Metadata:** training logs record seed, grid, max steps, mask/reward flags,
  per-episode and cumulative TD updates; checkpoints carry `run_meta`;
  evaluation JSON records seed/model seed/reward mode/process counts.

## Known protocol notes

1. The 25 reported checkpoints were trained with the earlier reset ordering
   (`env.reset()` before `egt.reset()`); the first observation of each episode
   therefore used the previous episode's evolved EGT state. The released code
   fixes the ordering and all reported evaluations use the corrected ordering,
   but the checkpoints were not retrained.
2. The reported FDM on/off contrast shares the same 700-episode budget and
   paired seeds, but not the same realised environment steps or gradient
   updates (episode length depends on the mask). It is reported as a
   comparative, not a fixed-budget, ablation.
3. No component ablation, fixed-budget sensitivity experiment, pure mask-free
   learned baseline or second algorithm/simulator was run.

## License

MIT License; see [LICENSE](LICENSE).
