# Functional Differentiation Masking in QMIX-Based Cooperative MARL: A Controlled Ablation and Implementation Audit for Disaster Medical Resource Allocation

This repository contains the source code, experiment scripts, corrected-rerun evaluation data, and manuscript artifacts for a controlled ablation and implementation audit of a role-based Functional Differentiation Mask (FDM) in QMIX-based cooperative MARL for disaster-time medical resource allocation.

## Scope

- All 86 trained models use QMIX; WQMIX and QPLEX are not evaluated in this study.
- FDM is a role-based action mask conditioned on agent type and resource level (DRONE -> {FIND}; VEHICLE/PERSONNEL with resources -> {TREAT, FIND}; without resources -> {REFILL, FIND}; SHARE excluded for all types).
- When FDM is off, the base EGT-strategy mask remains active (FAIR: TREAT+REFILL; EFFICIENT: FIND+SHARE; BALANCED: SHARE+REFILL). FDM off is therefore not a mask-free baseline.
- The design contains no FDM off x alpha > 0 cell; reward shaping as a replacement for FDM is not tested.

## Key findings

1. **Controlled FDM ablation (EGT fixed, alpha=0, identical training, n=5).** Turning FDM off while retaining the base strategy mask reduces the greedy rescue rate by 53.1 percentage points (p=0.0028, d_z=+2.93; epsilon-greedy p=0.0013, d_z=+3.59), surviving implementation correction.
2. **Implementation-audit case study.** An apparent reward-shaping "instability zone" survived an n=3 to n=5 seed expansion (Fisher p=0.017) but disappeared after correcting two exploration-implementation defects (0/10; Fisher p=1.0; NoisyLinear mode switch, exploration RNG binding).
3. **Shaping sweep under FDM on.** No statistically significant improvement over alpha=0 was detected (all p >= 0.17 before correction); equivalence was not established.
4. **Secondary evidence.** Train-eval gap 0.34-0.37 in non-collapsed corrected configurations (training RR 0.94-0.98); a SHARE reward patch (exploratory n=3) reduces evaluation reward from 229 to 54 (~76%) and raises greedy RR from 0.001 to 0.371 without reaching the FDM-on reference (0.6079 +/- 0.0134, n=5).

## Corrected figures

`doc/ieee_access/regen_figures.py` aggregates per-run `eval_greedy.json`, `eval_eps_greedy.json`, and `training.jsonl` into `doc/ieee_access/rerun_stats.json` and regenerates Figures 1-4 in `doc/ieee_access/figures/`.

## Repository Structure

```
egt-marl-emergency-response/
├── README.md                          # This file
├── .gitignore
├── requirements.txt                   # Python dependencies
├── experiment_summary.md             # Complete experiment results and statistical tests
├── statistical_tests_e4_rerun.json    # E4 bug-correction rerun statistical results
│
├── src/v2/                            # Core source code (v2)
│   ├── algorithms/                    # Algorithm implementations
│   │   ├── marl_layer.py              #   MARL network layer (QMIX/WQMIX/QPLEX)
│   │   ├── egt_layer.py                #   EGT observation layer
│   │   ├── qplex_layer.py             #   QPLEX duplex dueling network
│   │   ├── wqmix_layer.py             #   WQMIX weighted optimizer
│   │   └── anti_spoofing.py            #   Anti-spoofing utilities
│   │
│   ├── environments/                  # Simulation environment
│   │   ├── disaster_sim.py            #   DisasterSim v2 environment
│   │   └── behaviors.py               #   Agent behavior definitions
│   │
│   ├── experiments/                   # Experiment and analysis scripts
│   │   ├── train.py                    #   Training script
│   │   ├── evaluate.py                 #   Evaluation script
│   │   ├── run_e1_alpha_sweep.py      #   E1: α-sweep experiment
│   │   ├── run_e2_fdm_ablation.py     #   E2: FDM controlled ablation
│   │   ├── run_e3_seed_extension.py   #   E3: Seed extension study
│   │   ├── run_e4_rerun.py            #   E4: Bug-correction rerun
│   │   ├── statistical_tests_e1_e2.py #   Statistical tests for E1/E2
│   │   ├── statistical_tests_e3.py    #   Statistical tests for E3
│   │   ├── statistical_tests_e4_rerun.py # Statistical tests for E4
│   │   ├── generate_paper_figures.py  #   Figure generation
│   │   └── ...
│   │
│   ├── utils/                         # Utility modules
│   │   ├── config.py                  #   Configuration management
│   │   ├── env_spec.py                #   Environment specifications
│   │   ├── replay_buffer.py           #   Experience replay buffer
│   │   ├── seeding.py                 #   Seeding utilities
│   │   ├── movement_policy.py        #   Movement policy
│   │   ├── padding.py                 #   Padding utilities
│   │   └── training_curve.py          #   Training curve visualization
│   │
│   └── tests/                         # Unit tests
│
├── doc/                               # Paper and documentation
│   ├── v2/                            # Paper drafts (v2)
│   │   ├── paper_draft_cn_v2.md       #   Chinese paper draft
│   │   ├── paper_draft_v2.md          #   English paper draft
│   │   └── paper_outline_v2.md        #   Paper outline
│   ├── figures/                       # Paper figures
│   │   ├── fig1_alpha_sweep.{pdf,png}
│   │   ├── fig2_fdm_ablation.{pdf,png}
│   │   ├── fig3_train_eval_gap.{pdf,png}
│   │   └── fig4_reward_hacking.{pdf,png}
│   └── latex_v2/                      # LaTeX version (English)
│       ├── main.tex
│       └── references.bib
│
└── tests/                             # Integration tests
```

## Requirements

- Python 3.10+
- PyTorch 1.12+
- NumPy, SciPy, Pandas, Matplotlib
- See `requirements.txt` for full list

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/egt-marl-emergency-response.git
cd egt-marl-emergency-response

# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\Activate.ps1
# Or (Linux/macOS)
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run E1: Reward Shaping α-Sweep

```bash
python src/v2/experiments/run_e1_alpha_sweep.py --dry_run    # Check config
python src/v2/experiments/run_e1_alpha_sweep.py               # Execute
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
# E1/E2 tests
python src/v2/experiments/statistical_tests_e1_e2.py

# E3 tests
python src/v2/experiments/statistical_tests_e3.py

# E4 rerun tests
python src/v2/experiments/statistical_tests_e4_rerun.py
```

### Generate Figures

```bash
python src/v2/experiments/generate_paper_figures.py
```

### Evaluate a Trained Model

```bash
python src/v2/experiments/evaluate.py --model_path <path> --mode greedy --episodes 100
```

## Experiment Design

| Experiment | Description | Runs |
|---|---|---|
| E1 | α-sweep over {0, 0.05, 0.1, 0.3, 0.5, 1, 2, 3, 4, 5} × 3 seeds | 30 |
| E2 | FDM on/off × 3 EGT modes × 3 seeds (controlled ablation) | 18 |
| E3 | Seed extension: +2 seeds for critical cells | 10 |
| E4 | Bug-correction rerun: NoisyLinear + RNG + SHARE-fix | 28 |
| **Total** | | **86** |

## Key Implementation Details

### Bug Corrections (E4)

Two implementation bugs were identified during implementation audit:

1. **NoisyLinear noise never activated**: The training loss computation path was missing a `train()` mode call, causing NoisyLinear noise parameters to remain fixed — exploration effectively relied solely on ε-greedy.

2. **Exploration RNG pinned**: The exploration RNG was initialized with a fixed seed=42 instead of being bound to the training seed, making exploration trajectories highly correlated across different training seeds.

**Fixes applied:**
- Added `self.q_net.train()` before forward computation in `compute_td_loss`
- Changed `default_rng(42)` to `default_rng(self.train_seed)`
- Added `fix_share_reward` option: SHARE action gives +2 only when the receiver currently lacks that resource

## Citation

If you use this code or build upon our work, please cite:

```bibtex
@article{anonymous2026reward,
  title={Reward Shaping vs Action Masking in Monotonic MARL: A Controlled Empirical Study on Disaster Medical Resource Allocation},
  author={Anonymous},
  journal={Under review},
  year={2026}
}
```

## License

This project is licensed for academic research use. See the paper for details.

## Contact

For questions about the code or experiments, please open an issue on this repository.
