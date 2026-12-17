# esm-careless-cleaning

Analysis code, simulation benchmarks, empirical audit outputs, and companion Python diagnostic toolkit for:

> **When Data Cleaning Can Remove Genuine Emotional States: Consequences for Affect Dynamics and Intervention Estimates in Experience-Sampling Research**

## Overview

Data quality in experience-sampling methodology (ESM) is construct- and estimand-dependent: the same careless-responding (C/IER) screen can improve one psychological estimate while systematically distorting another. This repository contains all scripts, summary results, and diagnostic utilities supporting the three studies in the manuscript:

1. **Study 1 (Empirical Scope, Affective Profile, Completion Time, and Fixed-*K* Battery Control):** Codebook-audited analysis across 24 public ESM datasets (23/27 eligible multi-valence openESM archives plus Fried et al., 2022; *N* = 6,323; 302,693 prompts), 20-cohort REML–HKSJ positive-affect elevation meta-analysis, 7-cohort completion-time non-inferiority and TOST equivalence tests, and matched-cohort fixed-total-item (*K* ∈ {4, 5, 6, 8}) battery-composition control experiments.
2. **Study 2 (Construct- and Estimand-Specific Mixed-Emotion Dissociation):** Multi-estimand simulations separating within-person PA–NA correlation from direct mixed-emotion co-activation (`MIN(PA, NA)` intensity and simultaneous high-PA/high-NA prevalence; Larsen et al., 2017) on 1–5 Likert and 0–100 VAS scales, a 36-regime parameter-robustness grid (1,080 cohorts), and empirical validation across 23 real multi-valence cohorts.
3. **Study 3 (Randomized Intervention Sensitivity and Auxiliary Partial Identification):** 1,200 simulated randomized trials across six cross-arm asymmetry regimes, multi-estimand reanalyses of Geschwind et al. (2011) and Rowland & Wenzel (2020), a 2,000-replication pointwise cluster-bootstrap coverage audit, and standalone Python partial-identification diagnostics (`tools/esm_careless_audit.py`).

## Repository Structure

```text
esm-careless-cleaning/
├── tools/
│   └── esm_careless_audit.py          # Standalone partial-identification & breakdown-frontier toolkit
├── scripts/
│   ├── run_v8_1_unified_audit.py      # 24-dataset scale audit, REML-HKSJ meta, 7-study RT & 23-cohort mixed emotions
│   ├── run_v8_4_fixed_k_battery.py    # Matched-cohort fixed-K (K=4,5,6,8) battery-composition control experiment
│   ├── run_v8_3_battery_sensitivity.py# Within-RCT fixed-outcome battery sweeps (Geschwind & Rowland)
│   ├── run_v8_mixed_emotion_sim.py    # Study 2 direct mixed-emotion simulations (1-5 Likert)
│   ├── run_v8_2_vas_sd05_sim.py       # Study 2 published All-item SD <= .05 benchmark (0-100 VAS)
│   ├── run_v8_4_sim_robustness_36.py  # 36-regime parameter-robustness grid (1,080 cohorts)
│   ├── run_v7_locked.py               # Rowland multi-estimand analysis & 5-policy benchmark
│   ├── run_v7_1_contrast_validation.py# Study 3 two-arm contrast simulations & empirical frontiers
│   ├── run_v7_2_rigorous_verification.py # Four-cell DiD Eq. (S5), 2,000-rep coverage & asymmetry tests
│   └── build_v8_*.py                  # Publication figure generation scripts
├── results/                           # Machine-readable JSON & CSV tables backing all manuscript tables and figures
├── figures/                           # Main Figures 1-5 and Supplementary Figures S1-S4 (300 DPI PNG)
├── requirements.txt
└── LICENSE
```

## Quick Start

Install Python dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

Run the automated unit-test suite for `esm_careless_audit.py` (verifies Main Equations 1–6, Supplementary Equations S2–S5, three-case Theorem S1 feasibility across five regimes, discrete tie-splitting, and four-cell DiD bounds):

```bash
python3 tools/esm_careless_audit.py --self-test
```

### Example Usage of `esm_careless_audit.py`

```python
import numpy as np
from tools import esm_careless_audit as eca

# Single-arm prompt-weighted NA scores (0-100 scale) and observed shift Delta
y = np.array([0.0, 0.0, 12.5, 25.0, 37.5, 50.0])
delta = 6.0
pi_range = eca.breakdown_point_range(float(y.mean()), delta)
pi_sharp = eca.breakdown_point_sharp(y, delta)

# Two-arm empirical compatibility ceiling and bounded asymmetry frontier
yt = np.array([0.0, 0.0, 10.0, 20.0, 30.0])
yc = np.array([0.0, 15.0, 25.0, 35.0, 45.0])
pi_feas = eca.max_feasible_nondiff_pi(yt, yc)
pi_front = eca.contrast_breakdown_frontier(yt, yc, delta_tau=5.0, delta_pi=0.02, delta_mu=10.0, sharp=True)
```

## Public Data Sources

All 24 empirical datasets are publicly available from the [openESM database](https://openesmdata.org/) (Siepe et al., 2026) and original author OSF archives. Complete dataset-level scale bounds, coding audits, and provenance notes are recorded in `results/v8_1_scale_audit_24.csv`.

## License

Released under the MIT License (see `LICENSE`).
