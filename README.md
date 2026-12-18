# Experience sampling and careless-responding screens

**When Screening for Careless Responding Improves One Estimate and Worsens Another in Experience Sampling**

Use the [V9.4 reproduction package](./V9.4/) for the current analysis. The directory contains a downloadable archive with code, aggregate estimates, a worked example and a file manifest. The sensitivity analyses include 54 lower-rate settings and an expanded five-item comparison. Participant-level records remain with the original repositories.

## Earlier versions

The root-level scripts and the instructions below describe the earlier analyses. Extract V9.4 into a separate folder and follow the README inside that archive.

# ESM Careless-Responding Screening Audit & Reproduction Package

Companion code, standalone sensitivity toolkit, saved intermediate outputs, and reproducible figure pipeline for:

> **When Careless-Responding Screens Distort Psychological Estimates: The Roles of Item Composition and Estimands in Experience Sampling**

## Repository Structure

```
esm-careless-cleaning/
├── tools/
│   └── esm_careless_audit.py       # Standalone CLI & Python library (Eqs. 1–6, Theorem S1, 4-cell DiD)
├── scripts/
│   ├── run_v8_7_p0_audit.py        # P0-1 strict RT vs. sensitivity, P0-2 RCT retention & common subset, P0-4 grid/optimizer audit
│   ├── run_v8_7_p1_enhancements.py # P1-1 fixed-K paired increments, P1-2 2D Mode sensitivity, P1-3 36-regime MC CIs, P1-4 Alt DGMs, temporal adjacency
│   ├── run_v8_1_unified_audit.py   # 24-dataset scale audit, 23 multi-valence corpus, REML-HKSJ PA lift
│   ├── run_v8_3_battery_sensitivity.py
│   ├── run_v8_4_fixed_k_battery.py
│   ├── run_v8_4_sim_robustness_36.py
│   ├── run_v8_mixed_emotion_sim.py
│   ├── run_v8_2_vas_sd05_sim.py
│   ├── run_v3_simulations.py       # Core Study 2 DGP & person-weighted estimand evaluator
│   ├── run_v7_locked.py            # Locked Geschwind & Rowland RCT benchmark
│   ├── run_v7_1_contrast_validation.py
│   ├── run_v7_2_rigorous_verification.py
│   └── build_v8_7_all_figures.py   # Generates all 5 main figures (300-DPI PNG + vector PDF) from results/
├── config/
│   ├── selected_datasets.json      # Exact openESM item mappings
│   └── data_manifest_24.csv        # Complete 24-dataset provenance, scale bounds, and public archive links
├── results/                        # Pre-computed deterministic CSV/JSON artifacts for offline verification & plotting
├── figures/                        # Generated main figures (Figure_1..5 PNG + PDF)
├── reproduce_all.py                # Unified entry point (--mode audit | --mode full)
├── requirements.txt                # Exact tested dependency versions (Python 3.12.2)
└── LICENSE
```

## Quick Start (Offline Verification in Any Clean Environment)

1. Install pinned dependencies:
```bash
pip install -r requirements.txt
```

2. Run the unified offline audit (runs standalone toolkit self-tests, checks syntax across all scripts, re-verifies fixed-K paired increments, regenerates all 5 main figures from saved artifacts, and reconciles 22 locked manuscript headline numbers):
```bash
python reproduce_all.py --mode audit
```

## Full End-to-End Raw-Data Reproduction

All 24 empirical datasets are publicly available third-party archives hosted on **openESM** (`https://openesmdata.org`) and **OSF** (see `config/data_manifest_24.csv` for dataset IDs, item lists, verified scale bounds, and public repositories). Because these third-party datasets carry independent licenses, raw participant-level data files are not redistributed inside this repository.

After downloading the openESM TSV folders to `<OPENESM_DIR>` and the 10 OSF archives to `<OSF_DIR>`, run:
```bash
python reproduce_all.py --mode full --openesm-dir <OPENESM_DIR> --osf-dir <OSF_DIR>
```

## Standalone Toolkit Usage

Run the self-test suite (verifying Eqs. 1–6, Theorem S1 five-regime feasibility including zero-shift boundary, exact tie-splitting quantile integrals, and four-cell DiD bounds):
```bash
python tools/esm_careless_audit.py --self-test
```

Note on numerical implementation: in `contrast_breakdown_frontier()`, the inner optimization over careless-arm means $(\mu_{C,T}, \mu_{C,C})$ at each fixed $(\pi_T, \pi_C)$ is evaluated analytically via closed-form breakpoints (Eq. S3), while the outer search over the bounded asymmetry strip $|\pi_T - \pi_C| \le \delta_\pi$ uses a finite deterministic grid (`n_grid = 41` by default). Grid-refinement (`n_grid` up to 1,001) and independent continuous constrained optimization (`scipy.optimize.differential_evolution`) confirm maximum discrepancies $\le 0.0001$ percentage points on the Geschwind trial (`results/v8_7_p0_4_grid_and_optimizer_audit.csv`).
