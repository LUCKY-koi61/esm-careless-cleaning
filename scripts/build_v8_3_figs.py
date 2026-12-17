#!/usr/bin/env python3
"""
Build V8.3 Updated Figure 4 (fixes Panel b x-axis label Eq. 4 -> Eq. 3 / S2)
and NEW Figure S3 (Within-Dataset Battery-Composition Phase-Transition Experiment across 12 cohorts + 2 RCTs).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("./figures")

# 1. Rebuild Figure 4 cleanly with fixed x-axis label (Eq. 3 / S2)
src = Path("/tmp/openesm_study/build_v4_figures.py").read_text(encoding="utf-8")
src = src.replace(
    r'ax.set_xlabel(r"Post-MBCT Shift $\Delta$ (pp) & Eq. 4 $\pi^*_{\mathrm{abs}}$")',
    r'ax.set_xlabel(r"Post-MBCT Shift $\Delta$ (pp) & Single-Arm $\pi^*$ (Eq. 3 / S2)")',
)
src = src.replace("Figure_4_rct_robustness_and_validity_v4", "Figure_4_rct_robustness_and_validity_v8_3")
# Execute only make_fig4 from modified script
ns = {}
exec(src.replace("make_fig1()", "pass").replace("make_fig2()", "pass").replace("make_fig3()", "pass"), ns)
print("REBUILT Figure_4_rct_robustness_and_validity_v8_3.png/.pdf (fixed Eq. 3 / S2 label!)")

# 2. Build Figure S3: Within-Dataset Battery-Composition Phase-Transition Experiment
res = json.loads(Path("/tmp/openesm_study/results_v8_3/v8_3_battery_sensitivity.json").read_text())
agg = pd.DataFrame(res["part_a_medians"])
rct = pd.DataFrame(res["part_b_rct"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})
C_RED, C_BLUE, C_TEAL, C_ORNG = "#D55E00", "#0072B2", "#009E73", "#E69F00"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.30})
fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.17)

# Panel a: Median mean-NA shift across 12 cohorts (N=2,493; 126,947 prompts) by NA share of screening battery
xs = np.arange(len(agg))
xlbls = ["33% NA\n(2×4 PA-heavy)", "50% NA\n(4×4 Balanced)", "60% NA\n(3×2 NA-heavy)", "67% NA\n(4×2 NA-heavy)", "100% NA\n(4×0 Unipolar)"]
ax1.axhline(0.0, color="#666666", ls=":", lw=0.9)
ax1.axvline(1.5, color=C_RED, ls="--", lw=0.9, alpha=0.55)
ax1.text(1.55, 8.85, "60% Mode\nphase transition", fontsize=6.7, color=C_RED, ha="left", va="top", fontweight="bold")
ax1.axvline(3.5, color=C_BLUE, ls="--", lw=0.9, alpha=0.55)
ax1.text(3.42, 8.85, "100% Unipolar\ndispersion jump", fontsize=6.7, color=C_BLUE, ha="right", va="top", fontweight="bold")

ax1.plot(xs, agg["med_mode60_d_na"], "-o", color=C_RED, lw=2.0, ms=6, label="All-item Mode ≥ .60 (Jaso)")
ax1.plot(xs, agg["med_irv10_d_na"], "-s", color=C_BLUE, lw=1.9, ms=5.5, label="All-item IRV ≤ .10 (ext.)")
ax1.plot(xs, agg["med_sd05_d_na"], "-^", color=C_ORNG, lw=1.8, ms=5.5, label="All-item SD ≤ .05 (EMAeval)")
ax1.plot(xs, agg["med_sd0_d_na"], "-D", color=C_TEAL, lw=1.7, ms=5.0, label="All-item SD = 0")

for i, (m_v, i_v) in enumerate(zip(agg["med_mode60_d_na"], agg["med_irv10_d_na"])):
    if i in (1, 2, 4):
        ax1.text(i, m_v + (0.35 if i != 4 else -0.65), f"{m_v:+.2f}", ha="center", va="bottom" if i != 4 else "top", fontsize=6.8, color=C_RED, fontweight="bold")
    if i == 4:
        ax1.text(i, i_v + 0.30, f"{i_v:+.2f}", ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")

ax1.set_xticks(xs)
ax1.set_xticklabels(xlbls, fontsize=7.6, fontweight="bold")
ax1.set_ylabel("Median shift in FIXED full-battery mean NA (pp)", fontsize=8.3, fontweight="bold")
ax1.set_ylim(-1.2, 9.8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.1)
ax1.set_title("a  12 real cohorts (N = 2,493; same people, prompts & outcome)", loc="left", fontsize=9.0, fontweight="bold", pad=10)

# Panel b: Within-RCT Mode >= .60 contrast shift across battery subsets (Geschwind vs Rowland, fixed outcome!)
g_m60 = rct[(rct["trial"].str.startswith("Geschwind")) & (rct["rule"] == "mode60")].reset_index(drop=True)
r_m60 = rct[(rct["trial"].str.startswith("Rowland")) & (rct["rule"] == "mode60")].reset_index(drop=True)

gx = np.arange(len(g_m60))
glbls = ["50% Balanced\n(2×2 avg*)", "60% openESM\n(3×2 archive)", "75% excl. Relaxed\n(3×1 subset)", "100% Unipolar\n(3×0 NA-only)"]
ax2.axhline(0.0, color="#666666", ls=":", lw=0.9)
bars = ax2.bar(gx - 0.14, g_m60["delta_tau"], width=0.34, color=C_RED, alpha=0.88, edgecolor="white", label="Geschwind MBCT vs. Waitlist (fixed 3-NA outcome)")
for b, v, dt, dc in zip(bars, g_m60["delta_tau"], g_m60["del_t_pct"], g_m60["del_c_pct"]):
    ax2.text(b.get_x() + b.get_width()/2, v + (0.20 if v >= 0 else -0.45), f"{v:+.2f} pp\n({dt:.0f}%/{dc:.0f}%)",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, fontweight="bold", color="#7F2704")

# Overlay Rowland at matching NA shares (50%, 60%, 100% -> x = 0, 1, 3)
rx_pos = [0 + 0.22, 1 + 0.22, 3 + 0.22]
rbars = ax2.bar(rx_pos, r_m60["delta_tau"], width=0.30, color=C_BLUE, alpha=0.82, edgecolor="white", label="Rowland 40-day (fixed 4-NA outcome; cancels)")
for b, v in zip(rbars, r_m60["delta_tau"]):
    ax2.text(b.get_x() + b.get_width()/2, v + (0.18 if v >= 0 else -0.35), f"{v:+.2f}",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, color="#004C77", fontweight="bold")

ax2.set_xticks(gx)
ax2.set_xticklabels(glbls, fontsize=7.5, fontweight="bold")
ax2.set_ylabel("Mode ≥ .60 prompt-weighted contrast shift $\Delta_\tau$ (pp)", fontsize=8.3, fontweight="bold")
ax2.set_ylim(-1.6, 8.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0)
ax2.set_title("b  Within-RCT Mode ≥ .60 sensitivity (original 50% vs. archive 60%)", loc="left", fontsize=9.0, fontweight="bold", pad=10)

fig.suptitle("Within-Dataset Battery-Composition Phase Transition (Holding Participants, Prompts, and Outcome Variables Identical)",
             fontsize=9.9, fontweight="bold", y=0.95)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_S3_battery_composition_phase_transition_v8_3.{ext}", dpi=300)
plt.close(fig)
print("BUILT Figure_S3_battery_composition_phase_transition_v8_3.png/.pdf cleanly!")
