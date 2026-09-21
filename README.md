# Reward Shaping vs Action Masking in Monotonic MARL

Source code for the study comparing reward shaping (RS) and action masking (AM) as two routes for injecting inductive bias into monotonic multi-agent reinforcement learning (MARL) for disaster-time medical resource allocation.

> **Note**: The paper draft and figures are not included during the review period. They will be released upon acceptance. For access during review, contact the corresponding author.

## Overview

The study investigates two routes for injecting domain knowledge into a MARL system built on the monotonic value decomposition family (QMIX/WQMIX/QPLEX) augmented with an Evolutionary Game Theory (EGT) observation layer and a Functional Differentiation Mask (FDM):

- **Soft route (Reward Shaping)**: adds a fairness-weighted shaping term `r' = r + a * Fairness(s)` to the reward
- **Hard route (Action Masking)**: zeroes out infeasible action logits at the softmax layer via FDM

Key findings:

1. **Reward shaping is flat across the tested alpha range** -- the initially reported "instability zone" at alpha>=4 was retracted after implementation audit revealed two bugs (NoisyLinear noise never activated; exploration RNG pinned to seed=42).
2. **Action masking dominates reward shaping** -- FDM contributes +53.1 percentage points (n=5, paired t-test p=0.0028, Cohen''s d_z=+2.93), surviving Bonferroni correction and bug correction.
3. **Train-eval gap is intrinsic** -- training RR saturates at 0.85-1.0 but evaluation greedy RR degrades 0.23-0.36 regardless of injection route.
4. **Implementation sensitivity analysis** -- the instability hypothesis survived seed expansion (n=3 to n=5) but not bug correction; the masking dominance hypothesis survived both.

## Repository Structure

```
reward-shaping-vs-action-masking/
|-- README.md
|-- requirements.txt
|-- .gitignore
|
`-- src/
    `-- v2/
        |-- __init__.py
        |-- algorithms/                # Algorithm implementations
        |   |-- marl_layer.py          #   MARL network layer (QMIX/WQMIX/QPLEX)
        |   |-- egt_layer.py           #   EGT observation layer
        |   |-- qplex_layer.py         #   QPLEX duplex dueling network
        |   |-- wqmix_layer.py         #   WQMIX weighted optimizer
        |   `-- anti_spoofing.py       #   Anti-spoofing utilities
        |
        |-- environments/              # Simulation environment
        |   |-- disaster_sim.py        #   DisasterSim v2 environment
        |   |-- behaviors.py           #   Agent behavior definitions
        |   `-- entities/               # Environment entities
        |       |-- agent.py
        |       |-- area.py
        |       |-- casualty.py
        |       `-- depot.py
        |
        |-- experiments/               # Experiment and analysis scripts
        |   |-- train.py               #   Training script
        |   |-- evaluate.py            #   Evaluation script
        |   |-- run_e1_alpha_sweep.py  #   E1: alpha-sweep experiment
        |   |-- run_e2_fdm_ablation.py #   E2: FDM controlled ablation
        |   |-- run_e3_seed_extension.py # E3: Seed extension study
        |   |-- run_e4_rerun.py        #   E4: Bug-correction rerun
        |   |-- statistical_tests_e1_e2.py  # Statistical tests for E1/E2
        |   |-- statistical_tests_e3.py     # Statistical tests for E3
        |   |-- statistical_tests_e4_rerun.py # Statistical tests for E4
        |   |-- generate_paper_figures.py  # Figure generation
        |   `-- ...                    #   Diagnostic and auxiliary scripts
        |
        |-- utils/                     # Utility modules
        |   |-- config.py              #   Configuration management
        |   |-- env_spec.py            #   Environment specifications
        |   |-- replay_buffer.py       #   Experience replay buffer
        |   |-- seeding.py             #   Seeding utilities
        |   |-- movement_policy.py     #   Movement policy
        |   |-- padding.py             #   Padding utilities
        |   `-- training_curve.py      #   Training curve visualization
        |
        `-- tests/                     # Unit tests
            |-- test_anti_spoofing.py
            |-- test_config.py
            |-- test_disaster_sim.py
            |-- test_egt_layer.py
            |-- test_env_spec.py
            |-- test_marl_layer.py
            |-- test_padding.py
            `-- test_replay_buffer.py
```

## Requirements

- Python 3.10+
- PyTorch 1.12+
- NumPy, SciPy, Pandas, Matplotlib
- See `requirements.txt` for full list

## Installation

```bash
git clone https://github.com/<your-username>/reward-shaping-vs-action-masking.git
cd reward-shaping-vs-action-masking
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Run E1: Reward Shaping alpha-Sweep

```bash
python src/v2/experiments/run_e1_alpha_sweep.py --dry_run
python src/v2/experiments/run_e1_alpha_sweep.py
```

### Run E2: FDM Controlled Ablation

```bash
python src/v2/experiments/run_e2_fdm_ablation.py --dry_run
python src/v2/experiments/run_e2_fdm_ablation.py
```

### Run E3: Seed Extension

```bash
python src/v2/experiments/run_e3_seed_extension.py
```

### Run E4: Bug-Correction Rerun

```bash
python src/v2/experiments/run_e4_rerun.py --dry_run
python src/v2/experiments/run_e4_rerun.py
```

### Statistical Tests

```bash
python src/v2/experiments/statistical_tests_e1_e2.py
python src/v2/experiments/statistical_tests_e3.py
python src/v2/experiments/statistical_tests_e4_rerun.py
```

### Evaluate a Trained Model

```bash
python src/v2/experiments/evaluate.py --model_path <path> --mode greedy --episodes 100
```

## Experiment Design

| Experiment | Description | Runs |
|---|---|---|
| E1 | alpha-sweep over 10 values x 3 seeds | 30 |
| E2 | FDM on/off x 3 EGT modes x 3 seeds | 18 |
| E3 | Seed extension: +2 seeds for critical cells | 10 |
| E4 | Bug-correction rerun: NoisyLinear + RNG + SHARE-fix | 28 |
| **Total** | | **86** |

## Key Implementation Details

### Bug Corrections (E4)

Two implementation bugs were identified during implementation audit:

1. **NoisyLinear noise never activated**: The training loss computation path was missing a `train()` mode call, causing NoisyLinear noise parameters to remain fixed.
2. **Exploration RNG pinned**: The exploration RNG was initialized with a fixed seed=42 instead of being bound to the training seed.

**Fixes applied:**
- Added `self.q_net.train()` before forward computation in `compute_td_loss`
- Changed `default_rng(42)` to `default_rng(self.train_seed)`
- Added `fix_share_reward` option: SHARE action gives +2 only when the receiver currently lacks that resource

## Citation

```bibtex
@article{anonymous2026reward,
  title={Reward Shaping vs Action Masking in Monotonic MARL: A Controlled Empirical Study on Disaster Medical Resource Allocation},
  author={Anonymous},
  journal={Under review},
  year={2026}
}
```

## License

This project is licensed for academic research use.

## Contact

For questions about the code or experiments, please open an issue on this repository.
