#!/usr/bin/env python3
"""Build V8.6 Final Figure 3: Clean shared 50%/60%/75%/100% NA x-axis on Panel b, explicit Rowland n/a at 75%, concise title."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("./figures")
fk = pd.read_csv("/tmp/openesm_study/results_v8_4/v8_5_fixed_k_matched_summary.csv")
rct = pd.read_csv("/tmp/openesm_study/results_v8_3/v8_3_rct_battery_sensitivity.csv")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.4,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})
C_RED, C_BLUE, C_TEAL, C_PURP = "#D55E00", "#0072B2", "#009E73", "#CC79A7"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.15), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})
fig.subplots_adjust(left=0.068, right=0.98, top=0.83, bottom=0.15)

# Panel a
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

ax1.set_xlabel("NA share of screening battery (%) — K fixed along each curve", fontsize=8.1, fontweight="bold")
ax1.set_ylabel("Median Mode ≥ .60 shift in FIXED full-battery NA (pp)", fontsize=8.2, fontweight="bold")
ax1.set_xlim(28, 106)
ax1.set_ylim(-0.5, 8.4)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8)
ax1.set_title("a  Fixed-K battery control across matched real cohorts", loc="left", fontsize=8.9, fontweight="bold", pad=10)

# Panel b: Unified NA-share x-axis (50%, 60%, 75%, 100%) with explicit n/a for Rowland at 75%!
g_m60 = rct[(rct["trial"].str.startswith("Geschwind")) & (rct["rule"] == "mode60")].reset_index(drop=True)
r_m60 = rct[(rct["trial"].str.startswith("Rowland")) & (rct["rule"] == "mode60")].reset_index(drop=True)

gx = np.arange(4)
glbls = ["50% NA", "60% NA", "75% NA", "100% NA"]
ax2.axhline(0.0, color="#666666", ls=":", lw=0.9)
bars = ax2.bar(gx - 0.16, g_m60["delta_tau"], width=0.32, color=C_RED, alpha=0.88, edgecolor="white", label="Geschwind MBCT vs. Waitlist (fixed 3-NA outcome)")
for b, v, dt, dc in zip(bars, g_m60["delta_tau"], g_m60["del_t_pct"], g_m60["del_c_pct"]):
    ax2.text(b.get_x() + b.get_width()/2, v + (0.18 if v >= 0 else -0.45), f"{v:+.2f} pp\n({dt:.0f}%/{dc:.0f}%)",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, fontweight="bold", color="#7F2704")

rx_pos = [0 + 0.18, 1 + 0.18, 3 + 0.18]
rbars = ax2.bar(rx_pos, r_m60["delta_tau"], width=0.30, color=C_BLUE, alpha=0.82, edgecolor="white", label="Rowland 40-day (fixed 4-NA outcome; cancels)")
for b, v in zip(rbars, r_m60["delta_tau"]):
    ax2.text(b.get_x() + b.get_width()/2, v + (0.16 if v >= 0 else -0.35), f"{v:+.2f}",
             ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5, color="#004C77", fontweight="bold")

# Explicit n/a marker for Rowland at 75% NA so readers never misread it as 0!
ax2.text(2 + 0.18, 0.22, "n/a", ha="center", va="bottom", fontsize=7.0, style="italic", color="#666666")

ax2.set_xticks(gx)
ax2.set_xticklabels(glbls, fontsize=8.0, fontweight="bold")
ax2.set_xlabel("NA share of screening subset (item counts in caption)", fontsize=8.1, fontweight="bold")
ax2.set_ylabel(r"Mode ≥ .60 prompt-weighted contrast shift $\Delta_\tau$ (pp)", fontsize=8.2, fontweight="bold")
ax2.set_ylim(-1.6, 8.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.9)
ax2.set_title("b  Within-trial Mode ≥ .60 sensitivity across NA shares", loc="left", fontsize=8.9, fontweight="bold", pad=10)

fig.suptitle("Battery-Composition Phase Transitions and Within-Trial Sensitivity", fontsize=10.3, fontweight="bold", y=0.95)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_3_fixed_K_battery_and_rct_sweep_v8_6.{ext}", dpi=300)
plt.close(fig)
print("BUILT V8.6 Figure 3 cleanly!")
