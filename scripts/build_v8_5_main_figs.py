#!/usr/bin/env python3
"""
Build V8.5 NEW Main Figures 3 and 4:
  - Figure 3 (NEW MAIN): Fixed-K Deconfounded Battery-Composition Control Experiment (matched cohorts!)
                         + Within-RCT Geschwind (50% proxy vs 60% archive vs 75% vs 100%) vs Rowland sweep
  - Figure 4 (NEW MAIN): Three-panel Study 2 synthesis:
      (a) Multi-Construct Relative RMSE Heatmap (5 rules x 5 psychological constructs, RdBu_r centered at 1.0x)
      (b) 36-Regime Four-Quadrant Trade-Off Scatter Plot (Person-mean NA RMSE ratio vs PA-NA r_wp RMSE ratio; 32/36 in top-left!)
      (c) 23 Real Multi-Valence Datasets Direct Co-Activation Shifts (MIN & P(PA>=33, NA>=33))
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

OUT_DIR = Path("./figures")
RES84 = Path("/tmp/openesm_study/results_v8_4")
RES83 = Path("/tmp/openesm_study/results_v8_3")
RES81 = Path("/tmp/openesm_study/results_v8_1")
RES8 = Path("/tmp/openesm_study/results_v8")
RES3 = Path("/tmp/openesm_study/results_v3")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.4,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})
C_RED, C_BLUE, C_TEAL, C_ORNG, C_PURP = "#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7"

# =========================================================================
# NEW MAIN FIGURE 3: Fixed-K Matched-Cohort Battery Control + Within-RCT Sweep
# =========================================================================
fk = pd.read_csv(RES84 / "v8_5_fixed_k_matched_summary.csv")
rct = pd.read_csv(RES83 / "v8_3_rct_battery_sensitivity.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.15), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})
fig.subplots_adjust(left=0.068, right=0.98, top=0.83, bottom=0.16)

# Panel a: Matched-cohort Fixed-K curves (K=4,5,6 k=12 identical; K=8 k=10 identical 4x4 vs 5x3!)
ax1.axhline(0.0, color="#666666", ls=":", lw=0.9)
ax1.axvline(60.0, color=C_RED, ls="--", lw=1.0, alpha=0.65)
ax1.text(61.5, 5.95, "60% structural\nMode threshold", fontsize=6.9, color=C_RED, ha="left", va="top", fontweight="bold")

styles = {
    4: (C_BLUE, "o", "K = 4 (≥3/4 matches; k = 12, N = 2,493)"),
    5: (C_RED, "s", "K = 5 (≥3/5 = 60%; k = 12, N = 2,493)"),
    6: (C_TEAL, "^", "K = 6 (≥4/6 = 67%; k = 12, N = 2,493)"),
    8: (C_PURP, "D", "K = 8 (≥5/8 = 63%; k = 10 matched, N = 2,013)"),
}
for K, (col, mk, lbl) in styles.items():
    sub = fk[fk["K"] == K].sort_values("na_share")
    ax1.plot(sub["na_share"], sub["med_d_na"], f"-{mk}", color=col, lw=2.1, ms=6.2, label=lbl, zorder=3)

ax1.text(60.0, 4.55, "+4.23\n(12×)", ha="center", va="bottom", fontsize=6.7, color=C_RED, fontweight="bold")
ax1.text(80.0, 7.25, "+6.95", ha="center", va="bottom", fontsize=6.8, color=C_RED, fontweight="bold")
ax1.text(55.5, 3.85, "+3.62 (7.0×)", ha="right", va="center", fontsize=6.7, color=C_PURP, fontweight="bold")
ax1.text(69.0, 2.75, "+3.88 (8.6×)", ha="left", va="center", fontsize=6.7, color=C_TEAL, fontweight="bold")
ax1.text(100.0, 7.20, "+6.89", ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")

ax1.set_xlabel("NA share of screening battery (%) — K and integer threshold fixed per curve", fontsize=8.1, fontweight="bold")
ax1.set_ylabel("Median Mode ≥ .60 shift in FIXED full-battery NA (pp)", fontsize=8.2, fontweight="bold")
ax1.set_xlim(28, 106)
ax1.set_ylim(-0.5, 8.4)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8)
ax1.set_title("a  Fixed-K deconfounded control (identical participants, prompts & outcomes)", loc="left", fontsize=8.8, fontweight="bold", pad=10)

# Panel b: Within-RCT Mode >= .60 sweep
g_m60 = rct[(rct["trial"].str.startswith("Geschwind")) & (rct["rule"] == "mode60")].reset_index(drop=True)
r_m60 = rct[(rct["trial"].str.startswith("Rowland")) & (rct["rule"] == "mode60")].reset_index(drop=True)

gx = np.arange(len(g_m60))
glbls = ["50% Proxy\n(2×2 avg*)", "60% openESM\n(3×2 archive)", "75% excl. Relaxed\n(3×1 subset)", "100% Unipolar\n(3×0 NA-only)"]
ax2.axhline(0.0, color="#666666", ls=":", lw=0.9)
bars = ax2.bar(gx - 0.14, g_m60["delta_tau"], width=0.34, color=C_RED, alpha=0.88, edgecolor="white", label="Geschwind MBCT vs. Waitlist (fixed 3-NA outcome)")
for b, v, dt, dc in zip(bars, g_m60["delta_tau"], g_m60["del_t_pct"], g_m60["del_c_pct"]):
    ax2.text(b.get_x() + b.get_width()/2, v + (0.18 if v >= 0 else -0.45), f"{v:+.2f} pp\n({dt:.0f}%/{dc:.0f}%)",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, fontweight="bold", color="#7F2704")

rx_pos = [0 + 0.22, 1 + 0.22, 3 + 0.22]
rbars = ax2.bar(rx_pos, r_m60["delta_tau"], width=0.30, color=C_BLUE, alpha=0.82, edgecolor="white", label="Rowland 40-day (fixed 4-NA outcome; cancels)")
for b, v in zip(rbars, r_m60["delta_tau"]):
    ax2.text(b.get_x() + b.get_width()/2, v + (0.16 if v >= 0 else -0.35), f"{v:+.2f}",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, color="#004C77", fontweight="bold")

ax2.set_xticks(gx)
ax2.set_xticklabels(glbls, fontsize=7.5, fontweight="bold")
ax2.set_ylabel(r"Mode ≥ .60 prompt-weighted contrast shift $\Delta_\tau$ (pp)", fontsize=8.2, fontweight="bold")
ax2.set_ylim(-1.6, 8.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)
ax2.set_title("b  Within-RCT Mode ≥ .60 sensitivity (50% proxy vs. 60% archive)", loc="left", fontsize=8.8, fontweight="bold", pad=10)

fig.suptitle("Measurement-Design Sensitivity: Fixed-K Deconfounded Battery Phase Transition and Within-Trial Secondary-Archive Hazard",
             fontsize=9.9, fontweight="bold", y=0.95)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_3_fixed_K_battery_and_rct_sweep_v8_5.{ext}", dpi=300)
plt.close(fig)

# =========================================================================
# NEW MAIN FIGURE 4: 3-Panel Study 2 Powerhouse (Heatmap + 36-Regime Quadrant + 23 Real Cohorts)
# =========================================================================
sim10 = pd.read_csv(RES8 / "v8_mixed_emotion_sim.csv")
sim10 = sim10[sim10["cr_rate"] == 0.10].set_index("method")
import sys; sys.path.insert(0, "/tmp/openesm_study"); from v6_3_refs_and_helpers import load_all_v6_3_data; adf = load_all_v6_3_data()["adf"]
mix_ar = adf[(adf["scenario"] == "mixed_emotion") & (adf["cr_rate"] == 0.10)].set_index("method")
r36 = pd.read_csv(RES84 / "v8_4_sim_robustness_36.csv")
real = pd.read_csv(RES81 / "v8_1_real_mixed_emotion_23.csv")

fig = plt.figure(figsize=(14.4, 5.15), dpi=300)
gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.08, 0.98], wspace=0.34, left=0.105, right=0.98, top=0.82, bottom=0.16)

# Panel a: Multi-Construct Relative RMSE Heatmap (NO 7x bar squashing!)
ax1 = fig.add_subplot(gs[0, 0])
rule_list = [
    ("unipolar_na_zero", "Unipolar NA SD = 0"),
    ("all_item_irv10", "All-item IRV ≤ .10 (ext.)"),
    ("all_item_zero", "All-item SD = 0 (≡ .05*)"),
    ("mahalanobis", "Mahalanobis D²"),
    ("va_cr_full", "Polarity Contradiction"),
]
cols_h = ["Person\nMean NA", "MIN\n(PA, NA)", "Bittersweet\nP(≥67)", "Within-P\nr(PA, NA)", "Lag-1\nAR(1)"]
mat = np.zeros((len(rule_list), 5))
for i, (rk, _) in enumerate(rule_list):
    mat[i, 0] = sim10.loc[rk, "rmse_mean_na"] / sim10.loc["none", "rmse_mean_na"]
    mat[i, 1] = sim10.loc[rk, "rmse_min_pana"] / sim10.loc["none", "rmse_min_pana"]
    mat[i, 2] = sim10.loc[rk, "rmse_c67"] / sim10.loc["none", "rmse_c67"]
    mat[i, 3] = sim10.loc[rk, "rmse_r_pana"] / sim10.loc["none", "rmse_r_pana"]
    mat[i, 4] = mix_ar.loc[rk, "rmse_ar1"] / mix_ar.loc["none", "rmse_ar1"]

norm_h = TwoSlopeNorm(vmin=0.15, vcenter=1.0, vmax=3.5)
im = ax1.imshow(mat, cmap=plt.cm.RdBu_r, norm=norm_h, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        tc = "white" if (v >= 2.6 or v <= 0.35) else "#111111"
        ax1.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=7.2,
                 fontweight="bold" if (v > 1.05 or v < 0.6) else "normal", color=tc)
ax1.set_xticks(range(5))
ax1.set_xticklabels(cols_h, fontsize=7.0, fontweight="bold")
ax1.set_yticks(range(len(rule_list)))
ax1.set_yticklabels([lbl for _, lbl in rule_list], fontsize=7.2, fontweight="bold")
ax1.set_title("a  RMSE ratio vs. no screen (<1 better, >1 worse)", loc="left", fontsize=8.6, fontweight="bold", pad=10)

# Panel b: 36-Regime Four-Quadrant Trade-Off Scatter Plot (Person-mean NA ratio vs PA-NA r_wp ratio!)
ax2 = fig.add_subplot(gs[0, 1])
ax2.axhline(1.0, color="#444444", ls="--", lw=1.0, zorder=1)
ax2.axvline(1.0, color="#444444", ls="--", lw=1.0, zorder=1)
# Light warm shading in the top-left "Helps Mean NA / Harms PA-NA r" quadrant!
ax2.axvspan(0.0, 1.0, ymin=(1.0 - 0.1) / (7.9 - 0.1), ymax=1.0, color="#FCE8DF", alpha=0.55, zorder=0)

p_styles = {
    "mixed5": (C_RED, "o", "Mixed 5-comp. (11/12 opp.)"),
    "straight_dom": (C_BLUE, "s", "Straight.-dom. (9/12 opp.)"),
    "random_dom": (C_TEAL, "^", "Random-dom. (12/12 opp.)"),
}
for pk, (col, mk, lbl) in p_styles.items():
    sub = r36[r36["cr_profile"] == pk]
    ax2.scatter(sub["irv_mean_ratio"], sub["irv_rwp_ratio"], color=col, marker=mk, s=34, alpha=0.88, edgecolor="white", lw=0.4, label=lbl, zorder=3)

ax2.text(0.50, 7.55, "Improves Mean NA\nHarms PA–NA r\n(32 / 36 = 88.9%)", ha="center", va="top",
         fontsize=7.3, fontweight="bold", color="#7F2704", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D55E00", alpha=0.9))
ax2.text(0.50, 0.26, "Helps both (4/36:\nrare mix + strong −ρ)", ha="center", va="bottom",
         fontsize=6.5, color="#1B4F72")
ax2.set_xlabel("Person-mean NA RMSE ratio (All-item IRV ≤ .10)", fontsize=8.0, fontweight="bold")
ax2.set_ylabel("Within-person PA–NA r RMSE ratio", fontsize=8.0, fontweight="bold")
ax2.set_xlim(0.0, 1.08)
ax2.set_ylim(0.1, 7.9)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.5)
ax2.set_title("b  36-regime robustness (1,080 cohorts)", loc="left", fontsize=8.6, fontweight="bold", pad=10)

# Panel c: 23 Real Multi-Valence Datasets Direct Co-Activation Shifts
ax3 = fig.add_subplot(gs[0, 2])
r_u0 = real[real["rule"] == "uni_na_zero"]
r_a10 = real[real["rule"] == "all_irv10"]
r_m60 = real[real["rule"] == "mode60"]
groups = [
    ("Unipolar\nNA SD = 0", r_u0["d_min_pana"].to_numpy(), r_u0["d_c33"].to_numpy()),
    ("All-item\nIRV ≤ .10", r_a10["d_min_pana"].to_numpy(), r_a10["d_c33"].to_numpy()),
    ("All-item\nMode ≥ .60", r_m60["d_min_pana"].to_numpy(), r_m60["d_c33"].to_numpy()),
]
ax3.axhline(0.0, color="#444444", ls="--", lw=0.9, zorder=1)
rng = np.random.default_rng(2026)
for idx, (glbl, d_min, d_c33) in enumerate(groups):
    x1 = idx - 0.17 + rng.uniform(-0.055, 0.055, size=len(d_min))
    ax3.scatter(x1, d_min, color=C_TEAL, alpha=0.75, s=20, zorder=3, label="Δ MIN(PA, NA) (pp)" if idx == 0 else None)
    ax3.plot([idx - 0.29, idx - 0.05], [float(np.median(d_min)), float(np.median(d_min))], color="#004D38", lw=2.2, zorder=4)
    x2 = idx + 0.17 + rng.uniform(-0.055, 0.055, size=len(d_c33))
    ax3.scatter(x2, d_c33, color=C_ORNG, alpha=0.80, s=20, marker="s", zorder=3, label="Δ P(PA,NA ≥ 33) (pp)" if idx == 0 else None)
    ax3.plot([idx + 0.05, idx + 0.29], [float(np.median(d_c33)), float(np.median(d_c33))], color="#8C510A", lw=2.2, zorder=4)

ax3.annotate("Scharbert (+8.1)", xy=(-0.17, 8.07), xytext=(0.15, 8.20), arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7), fontsize=6.4)
ax3.annotate("Mostajabi S2 (−4.1)", xy=(1.17, -4.06), xytext=(1.22, -4.65), arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7), fontsize=6.4)
ax3.set_xticks([0, 1, 2])
ax3.set_xticklabels([g[0] for g in groups], fontsize=7.4, fontweight="bold")
ax3.set_ylabel("Empirical shift after screening (pp)", fontsize=8.0, fontweight="bold")
ax3.set_xlim(-0.55, 2.55)
ax3.set_ylim(-5.3, 9.7)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.5)
ax3.set_title("c  Real data: 23 cohorts (Larsen et al.)", loc="left", fontsize=8.6, fontweight="bold", pad=10)

fig.suptitle("Construct- and Estimand-Specific Dissociation: Multi-Construct Error Heatmap, 36-Regime Trade-Off Quadrant, and 23-Cohort Empirical Shifts",
             fontsize=9.8, fontweight="bold", y=0.955)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_4_multiconstruct_heatmap_36regime_and_real_v8_5.{ext}", dpi=300)
plt.close(fig)
print("BUILT V8.5 NEW MAIN FIGURES 3 & 4 cleanly!")
