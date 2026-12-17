#!/usr/bin/env python3
"""Build V8.4 Figure S3 (polished, zero label collision)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

OUT_DIR = Path("./figures")
RES = Path("/tmp/openesm_study/results_v8_4")

fk = pd.read_csv(RES / "v8_4_fixed_k_battery_summary.csv")
r36 = pd.read_csv(RES / "v8_4_sim_robustness_36.csv")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.4,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

fig = plt.figure(figsize=(13.8, 5.6), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.28, left=0.065, right=0.915, top=0.77, bottom=0.14)

# --- Panel a ---
ax1 = fig.add_subplot(gs[0, 0])
ax1.axhline(0.0, color="#666666", ls=":", lw=0.9)
ax1.axvline(60.0, color="#D55E00", ls="--", lw=1.0, alpha=0.65)
ax1.text(61.5, 7.75, "60% structural\nMode threshold", fontsize=6.9, color="#D55E00", ha="left", va="top", fontweight="bold")

styles = {
    4: ("#0072B2", "o", "K = 4 (≥3/4 matches; k=12)"),
    5: ("#D55E00", "s", "K = 5 (≥3/5 = 60%; k=12)"),
    6: ("#009E73", "^", "K = 6 (≥4/6 = 67%; k=12)"),
    8: ("#CC79A7", "D", "K = 8 (≥5/8 = 63%; k=7–12)"),
}
for K, (col, mk, lbl) in styles.items():
    sub = fk[fk["K"] == K].sort_values("na_share")
    ax1.plot(sub["na_share"], sub["med_m60_d_na"], f"-{mk}", color=col, lw=2.0, ms=6.0, label=lbl, zorder=3)

# Clean non-overlapping callouts
ax1.text(60.0, 4.55, "+4.23", ha="center", va="bottom", fontsize=6.8, color="#D55E00", fontweight="bold")
ax1.text(80.0, 7.25, "+6.95", ha="center", va="bottom", fontsize=6.8, color="#D55E00", fontweight="bold")
ax1.text(57.2, 3.68, "+3.62", ha="right", va="center", fontsize=6.8, color="#CC79A7", fontweight="bold")
ax1.text(68.2, 3.88, "+3.88", ha="left", va="center", fontsize=6.8, color="#009E73", fontweight="bold")

ax1.set_xlabel("NA share of screening battery (%) — K fixed along each curve", fontsize=8.3, fontweight="bold")
ax1.set_ylabel("Median Mode ≥ .60 shift in FIXED full mean NA (pp)", fontsize=8.2, fontweight="bold")
ax1.set_xlim(28, 106)
ax1.set_ylim(-0.6, 8.3)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)
fig.text(0.065, 0.875, "a  Fixed-K deconfounded phase transition (12 real cohorts)", fontsize=9.3, fontweight="bold", ha="left")

# --- Panel b: 36-Regime Robustness Heatmap ---
gs_r = gs[0, 1].subgridspec(1, 3, wspace=0.14)
profs = [("mixed5", "Mixed 5-comp.\n(11/12 opp.)"), ("straight_dom", "Straight.-dom.\n(9/12 opp.)"), ("random_dom", "Random-dom.\n(12/12 opp.)")]
norm = TwoSlopeNorm(vmin=0.25, vcenter=1.0, vmax=5.5)
cmap = plt.cm.RdBu_r

ims = []
for j, (pk, ptitle) in enumerate(profs):
    ax = fig.add_subplot(gs_r[0, j])
    sub = r36[r36["cr_profile"] == pk]
    piv = sub.pivot(index="p_mix", columns="rho_pn", values="irv_rwp_ratio").sort_index(ascending=False)
    piv = piv[[-0.2, -0.5, -0.8]]
    im = ax.imshow(piv.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
    ims.append(im)
    for r_i in range(piv.shape[0]):
        for c_i in range(piv.shape[1]):
            val = piv.iloc[r_i, c_i]
            txt_c = "white" if (val >= 3.2 or val <= 0.45) else "#111111"
            ax.text(c_i, r_i, f"{val:.2f}×", ha="center", va="center", fontsize=6.9,
                    fontweight="bold" if val > 1.0 else "normal", color=txt_c)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["−0.2", "−0.5", "−0.8"], fontsize=7.3)
    ax.set_xlabel(r"Baseline $\rho_{\mathrm{PA,NA}}$", fontsize=7.6)
    if j == 0:
        ax.set_yticks(range(4))
        ax.set_yticklabels(["30%", "20%", "10%", "5%"], fontsize=7.5)
        ax.set_ylabel("Mixed-emotion prevalence", fontsize=8.0, fontweight="bold")
    else:
        ax.set_yticks(range(4))
        ax.set_yticklabels([])
    ax.set_title(ptitle, fontsize=7.9, fontweight="bold", pad=6)

fig.text(0.515, 0.875, "b  36-regime robustness: PA–NA r RMSE ratio (IRV ≤ .10; 32/36 [88.9%] opposing)", fontsize=9.3, fontweight="bold", ha="left")
cbar_ax = fig.add_axes([0.928, 0.17, 0.013, 0.56])
cb = fig.colorbar(ims[0], cax=cbar_ax)
cb.set_label(r"$r_{\mathrm{wp}}$ RMSE ratio (>1 = worse)", fontsize=7.5)
cb.ax.tick_params(labelsize=6.9)

fig.suptitle("Deconfounded Fixed-K Battery Sensitivity (12 Real Cohorts) and 36-Regime Parameter Robustness (1,080 Simulated Cohorts)",
             fontsize=10.1, fontweight="bold", y=0.955)

for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_S3_fixed_K_battery_and_36regime_robustness_v8_4.{ext}", dpi=300)
plt.close(fig)
print("REBUILT Figure_S3_fixed_K_battery_and_36regime_robustness_v8_4.png/.pdf cleanly!")
