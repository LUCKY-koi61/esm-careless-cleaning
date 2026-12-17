#!/usr/bin/env python3
"""Build V8.1 Figures 2 and 3 from unified V8.1 audited results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("./figures")
RES = Path("/tmp/openesm_study/results_v8_1")
RES8 = Path("/tmp/openesm_study/results_v8")

cdf = pd.read_csv(RES / "v8_1_corpus_23_multivalence.csv")
rdf = pd.read_csv(RES / "v8_1_rt_behavioral_7.csv")
real = pd.read_csv(RES / "v8_1_real_mixed_emotion_23.csv")
summ = json.loads((RES / "v8_1_summary.json").read_text())
sim10 = pd.read_csv(RES8 / "v8_mixed_emotion_sim.csv")
sim10 = sim10[sim10["cr_rate"] == 0.10].set_index("method")

DISPLAY = {
    "0003": ("Hawks", 2023), "0006": ("Rowland", 2020), "0010": ("Geschwind", 2011),
    "0011": ("Kuppens", 2016), "0012": ("Dejonckheere", 2019), "0014": ("Habets", 2020),
    "0032": ("Grommisch", 2020), "0033": ("Fisher", 2017), "0034": ("Reeves", 2020),
    "0035": ("Soyster", 2022), "0037": ("Fisher", 2019), "0042": ("Mostajabi S1", 2024),
    "0043": ("Mostajabi S2", 2024), "0044": ("Mostajabi S3", 2024), "0045": ("Kullar", 2024),
    "0053": ("Stevens", 2020), "0058": ("Naragon-Gainey", 2023), "0059": ("Blanke", 2020),
    "0062": ("Neubauer", 2024), "0063": ("van Woerkom", 2022), "0064": ("Wright", 2017),
    "0070": ("van Halem", 2020), "0071": ("Scharbert", 2023),
}

cdf["id_s"] = cdf["id"].astype(str).str.zfill(4)
cdf["disp_auth"] = cdf["id_s"].map(lambda k: DISPLAY[k][0])
cdf["disp_yr"] = cdf["id_s"].map(lambda k: DISPLAY[k][1])
rdf["id_s"] = rdf["id"].astype(str).str.zfill(4)
rdf["disp_auth"] = rdf["id_s"].map(lambda k: DISPLAY[k][0])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})
C_RED, C_BLUE, C_TEAL, C_ORNG = "#D55E00", "#0072B2", "#009E73", "#E69F00"

# =========================================================================
# FIGURE 2 (V8.1 Unified: k = 20 REML+HKSJ PA lift + k = 7 REML+HKSJ RT)
# =========================================================================
fig = plt.figure(figsize=(14.6, 6.7), dpi=300)
gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.14, 0.98], wspace=0.45, left=0.155, right=0.975, top=0.87, bottom=0.12)

ax1 = fig.add_subplot(gs[0, 0])
cdf_s = cdf.sort_values("uni_na_zero_pct", ascending=True).reset_index(drop=True)
y_pos = np.arange(len(cdf_s))
lbls = [f"{r['disp_auth']} ({int(r['disp_yr'])}, N={int(r['n_p'])})" for _, r in cdf_s.iterrows()]
for i, r in cdf_s.iterrows():
    ax1.plot([r["all_zero_pct"], r["uni_na_zero_pct"]], [i, i], color="#CCCCCC", lw=1.1, zorder=1)
ax1.scatter(cdf_s["uni_na_zero_pct"], y_pos, color=C_RED, s=26, label="Unipolar NA SD = 0", zorder=4)
ax1.scatter(cdf_s["all_irv10_pct"], y_pos, color=C_BLUE, s=22, marker="s", label="All-item IRV ≤ .10", zorder=3)
ax1.scatter(cdf_s["all_zero_pct"], y_pos, color=C_TEAL, s=20, marker="^", label="All-item SD = 0", zorder=3)
ax1.axvline(summ["medians_23"]["uni_na_zero_pct"], color=C_RED, ls="--", lw=0.9, alpha=0.7)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(lbls, fontsize=6.7)
ax1.set_xlabel("Prompts flagged (%)", fontsize=8.5, fontweight="bold")
ax1.set_xlim(-1.5, 64)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8)
ax1.set_title("a  Flagging rates across 23 openESM cohorts", loc="left", fontsize=9.1, fontweight="bold", pad=8)

ax2 = fig.add_subplot(gs[0, 1])
pa_df = cdf.dropna(subset=["wp_pa_lift_pp", "wp_pa_se"]).sort_values("wp_pa_lift_pp", ascending=True).reset_index(drop=True)
yp2 = np.arange(len(pa_df)) + 1.6
ax2.axvline(0.0, color="#666666", ls=":", lw=0.9)
for i, r in pa_df.iterrows():
    y = yp2[i]
    ci = 1.96 * r["wp_pa_se"]
    ax2.plot([r["wp_pa_lift_pp"] - ci, r["wp_pa_lift_pp"] + ci], [y, y], color=C_BLUE, lw=1.1, zorder=2)
    ax2.scatter(r["wp_pa_lift_pp"], y, color=C_BLUE, s=21, zorder=3)

pm = summ["pa_meta_primary_reml_hksj"]
mu, lo, hi = pm["pooled"], pm["ci_95_hksj"][0], pm["ci_95_hksj"][1]
pi_lo, pi_hi = pm["pi_95"][0], pm["pi_95"][1]
ax2.plot([pi_lo, pi_hi], [0.0, 0.0], color=C_RED, lw=1.4, alpha=0.55, zorder=2)
ax2.fill([lo, mu, hi, mu], [0.0, 0.36, 0.0, -0.36], color=C_RED, edgecolor="#7F2704", lw=0.9, zorder=4)
ax2.axhline(0.85, color="#BBBBBB", ls="-", lw=0.7)
ax2.set_yticks([0.0] + list(yp2))
ax2.set_yticklabels(["REML–HKSJ (CI & PI)"] + [f"{r['disp_auth']} (n={int(r['n_paired_pa'])})" for _, r in pa_df.iterrows()], fontsize=6.6)
ax2.set_xlabel("Within-person PA lift at NA floor (pp)", fontsize=8.5, fontweight="bold")
ax2.set_xlim(-6.5, 29.0)
ax2.set_ylim(-0.9, yp2[-1] + 0.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.text(28.5, 0.15, f"+{mu:.2f} pp\n95% PI [{pi_lo:+.1f}, {pi_hi:+.1f}]", ha="right", va="bottom", fontsize=6.3, color="#7F2704", fontweight="bold")
ax2.set_title("b  Within-person PA lift at NA floor (k = 20)", loc="left", fontsize=9.1, fontweight="bold", pad=8)

ax3 = fig.add_subplot(gs[0, 2])
rdf_s = rdf.sort_values("wp_floor_pct_change", ascending=True).reset_index(drop=True)
yp3 = np.arange(len(rdf_s)) + 2.2
ax3.axvline(0.0, color="#666666", ls=":", lw=0.9)
ax3.axvline(-10.0, color="#888888", ls="--", lw=0.8, alpha=0.65)
added_fl, added_a0 = False, False
for i, r in rdf_s.iterrows():
    y = yp3[i]
    est_f = 100.0 * (np.exp(r["wp_floor_log_ratio"]) - 1.0)
    lo_f = 100.0 * (np.exp(r["wp_floor_log_ratio"] - 1.96 * r["wp_floor_log_se"]) - 1.0)
    hi_f = 100.0 * (np.exp(r["wp_floor_log_ratio"] + 1.96 * r["wp_floor_log_se"]) - 1.0)
    ax3.plot([lo_f, hi_f], [y + 0.15, y + 0.15], color=C_TEAL, lw=1.3, zorder=3)
    ax3.scatter(est_f, y + 0.15, color=C_TEAL, s=26, zorder=4, label=None if added_fl else "Unipolar floor-NA (varying PA)")
    added_fl = True
    if np.isfinite(r["wp_all0_log_ratio"]) and np.isfinite(r["wp_all0_log_se"]):
        est_a = 100.0 * (np.exp(r["wp_all0_log_ratio"]) - 1.0)
        lo_a = max(-74.0, 100.0 * (np.exp(r["wp_all0_log_ratio"] - 1.96 * r["wp_all0_log_se"]) - 1.0))
        hi_a = min(74.0, 100.0 * (np.exp(r["wp_all0_log_ratio"] + 1.96 * r["wp_all0_log_se"]) - 1.0))
        ax3.plot([lo_a, hi_a], [y - 0.17, y - 0.17], color=C_RED, lw=1.2, ls="--", zorder=2)
        ax3.scatter(est_a, y - 0.17, color=C_RED, marker="D", s=23, zorder=3, label=None if added_a0 else "Cross-valence SD = 0")
        added_a0 = True

ax3.axhline(1.45, color="#BBBBBB", ls="-", lw=0.7)
rfm = summ["rt_meta_reml_hksj"]["floor_vs_regular"]
ram = summ["rt_meta_reml_hksj"]["all0_vs_regular"]
ax3.plot(rfm["ci_95_pct"], [0.90, 0.90], color=C_TEAL, lw=2.0)
ax3.scatter(rfm["pooled_pct"], 0.90, color=C_TEAL, s=42, marker="s", edgecolor="#004D38", zorder=5)
ax3.plot(ram["ci_95_pct"], [0.10, 0.10], color=C_RED, lw=2.0)
ax3.scatter(ram["pooled_pct"], 0.10, color=C_RED, s=42, marker="D", edgecolor="#7F2704", zorder=5)
ax3.set_yticks([0.10, 0.90] + list(yp3))
ax3.set_yticklabels([
    f"REML SD=0 ({ram['pooled_pct']:+.1f}%)",
    f"REML Floor ({rfm['pooled_pct']:+.1f}%)",
] + [f"{r['disp_auth']} (n={int(r['n_paired_floor'])})" for _, r in rdf_s.iterrows()], fontsize=6.7)
ax3.set_xlabel("Within-person duration shift (%)", fontsize=8.5, fontweight="bold")
ax3.set_xlim(-78, 78)
ax3.set_ylim(-0.95, yp3[-1] + 0.7)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.3)
ax3.text(-12.0, yp3[-1] + 0.42, "−10% non-inf.\n(p = .002)", ha="right", va="top", fontsize=6.0, color="#555555")
ax3.set_title("c  Survey duration (k = 7 cohorts)", loc="left", fontsize=9.1, fontweight="bold", pad=8)

fig.suptitle("Empirical Scope, Affective Profile, and Completion-Time Profile Across 23 Multi-Valence ESM Studies (N = 6,247; 298,750 Prompts)",
             fontsize=10.0, fontweight="bold", y=0.96)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_2_corpus_23_and_rt_validity_v8_1.{ext}", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 3 (V8.1 Unified: Direct Mixed-Emotion Construct Validation)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30})
fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.16)

rules_p = [
    ("unipolar_na_zero", "Unipolar\nNA SD = 0"),
    ("all_item_irv10", "All-item\nIRV ≤ .10"),
    ("all_item_zero", "All-item\nSD = 0"),
    ("va_cr_full", "Polarity\nContradiction"),
]
estims = [
    ("rmse_mean_na", "Mean NA", C_BLUE),
    ("rmse_min_pana", "MIN(PA, NA) intensity", C_TEAL),
    ("rmse_c67", "Bittersweet P(PA,NA ≥ 67)", C_ORNG),
    ("rmse_r_pana", "Within-person r(PA, NA)", C_RED),
]
x = np.arange(len(rules_p))
w = 0.20
ax1.axhline(1.0, color="#444444", ls="--", lw=1.0, zorder=1, label="No-screening baseline (1.0×)")
for j, (col, lbl, clr) in enumerate(estims):
    base = float(sim10.loc["none", col])
    vals = [float(sim10.loc[r, col]) / base for r, _ in rules_p]
    offset = (j - 1.5) * w
    bars = ax1.bar(x + offset, vals, width=w * 0.88, color=clr, label=lbl, edgecolor="white", linewidth=0.5, zorder=3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.11, f"{v:.2f}×", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold" if v > 1.1 else "normal", color="#222222")
ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl in rules_p], fontsize=8.0, fontweight="bold")
ax1.set_ylabel("RMSE relative to no screening (ratio; <1 = better)", fontsize=8.4, fontweight="bold")
ax1.set_ylim(0, 7.9)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.3)
ax1.set_title("a  Simulation: Mirror-image estimand dissociation (10% CR)", loc="left", fontsize=9.3, fontweight="bold", pad=10)

r_u0 = real[real["rule"] == "uni_na_zero"]
r_a10 = real[real["rule"] == "all_irv10"]
r_m60 = real[real["rule"] == "mode60"]
groups = [
    ("Unipolar\nNA SD = 0", r_u0["d_min_pana"].to_numpy(), r_u0["d_c33"].to_numpy()),
    ("All-item\nIRV ≤ .10", r_a10["d_min_pana"].to_numpy(), r_a10["d_c33"].to_numpy()),
    ("All-item\nMode ≥ .60", r_m60["d_min_pana"].to_numpy(), r_m60["d_c33"].to_numpy()),
]
ax2.axhline(0.0, color="#444444", ls="--", lw=1.0, zorder=1)
rng = np.random.default_rng(2026)
for idx, (glbl, d_min, d_c33) in enumerate(groups):
    x1 = idx - 0.17 + rng.uniform(-0.055, 0.055, size=len(d_min))
    ax2.scatter(x1, d_min, color=C_TEAL, alpha=0.75, s=24, zorder=3, label="Δ MIN(PA, NA) intensity (pp)" if idx == 0 else None)
    med1 = float(np.median(d_min))
    ax2.plot([idx - 0.30, idx - 0.04], [med1, med1], color="#004D38", lw=2.3, zorder=4)
    x2 = idx + 0.17 + rng.uniform(-0.055, 0.055, size=len(d_c33))
    ax2.scatter(x2, d_c33, color=C_ORNG, alpha=0.80, s=24, marker="s", zorder=3, label="Δ P(PA ≥ 33 & NA ≥ 33) (pp)" if idx == 0 else None)
    med2 = float(np.median(d_c33))
    ax2.plot([idx + 0.04, idx + 0.30], [med2, med2], color="#8C510A", lw=2.3, zorder=4)

ax2.annotate("Scharbert (+8.1 pp)", xy=(-0.17, 8.07), xytext=(0.22, 8.20),
             arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8), fontsize=7.0, color="#222222")
ax2.annotate("Mostajabi S2 (−4.1 pp)", xy=(1.17, -4.06), xytext=(1.38, -4.35),
             arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8), fontsize=7.0, color="#222222")
ax2.annotate("Wright (+8.5 pp)", xy=(1.83, 8.54), xytext=(1.15, 8.95),
             arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8), fontsize=7.0, color="#222222")
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels([g[0] for g in groups], fontsize=8.0, fontweight="bold")
ax2.set_ylabel("Empirical shift after screening (percentage points)", fontsize=8.4, fontweight="bold")
ax2.set_xlim(-0.55, 2.55)
ax2.set_ylim(-5.2, 9.9)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.3)
ax2.set_title("b  Real data: Direct co-activation shifts across 23 cohorts", loc="left", fontsize=9.3, fontweight="bold", pad=10)
fig.suptitle("Direct Mixed-Emotion Construct Validation (Larsen et al., 2017): Simulation Dissociation and 23-Study Empirical Shifts",
             fontsize=10.2, fontweight="bold", y=0.95)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"Figure_3_mixed_emotion_constructs_v8_1.{ext}", dpi=300)
plt.close(fig)
print("BUILT V8.1 Figures 2 & 3 cleanly!")
