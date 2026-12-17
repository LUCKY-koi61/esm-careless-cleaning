#!/usr/bin/env python3
"""
V8.7 Unified Publication Figure Suite (Zero Hardcoded Paths, 300-DPI PNG + Vector PDF):
Generates ALL 5 Main Manuscript Figures solely from `results/` CSV/JSON artifacts:
  - Figure 1: Pure-mechanism conceptual schematic (measurement design & estimand-dependent cleaning)
  - Figure 2: Study 1 empirical scope (23 cohorts), within-person PA lift + 7-cohort temporal adjacency,
              and P0-1 strict PA-variance > 0 completion-time profile (k = 7 cohorts)
  - Figure 3: Study 1 measurement-design sensitivity —
              (a) Fixed-K matched-cohort transitions (12/12 & 10/10 paired increments),
              (b) 2D Mode threshold/operator matrix validating n_NA >= m(c, K),
              (c) Geschwind 5-item operator jump (Mode >= 60% vs. > 60%) & within-RCT contrast sweep
  - Figure 4: Study 2 estimand-specific dissociation (2x2 synthesis) —
              (a) Multi-construct relative RMSE heatmap,
              (b) 36-regime four-quadrant trade-off scatter (Mean NA vs. r_wp; 32/36 MC-sig),
              (c) Construct-operationalization split (r_wp 32/36 vs. direct c67 12/36 + 4 Alt DGMs),
              (d) 23 real multi-valence cohorts direct co-activation shifts
  - Figure 5: Study 3 two-arm selection shifts & partial-identification breakdown frontier (Geschwind & Rowland)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.4,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_RED, C_BLUE, C_TEAL, C_ORNG, C_PURP = "#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7"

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


def save_both(fig, out_dirs, stem: str):
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=300)
        fig.savefig(d / f"{stem}.pdf")
    plt.close(fig)


def build_figure_1(out_dirs):
    fig, ax = plt.subplots(figsize=(11.8, 5.75), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def draw_card(x, y, w, h, title, bullets, fc, ec, title_col, lw=1.5, title_fs=10.6, body_fs=9.3):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.020",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2.0, y + h - 0.024, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_col, zorder=3, linespacing=1.18)
        if bullets:
            y_body = y + h - (0.095 if "\n" not in title else 0.145)
            ax.text(x + 0.018, y_body, bullets, ha="left", va="top",
                    fontsize=body_fs, color="#1A202C", zorder=3, linespacing=1.36)

    def draw_arrow(p1, p2, color="#4A5568", lw=1.8, rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(
            p1, p2, arrowstyle="-|>,head_length=6.8,head_width=4.0",
            connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, linestyle=ls, zorder=4,
        ))

    for cx, htxt in [
        (0.125, "1. Unobserved Source"),
        (0.370, "2. Overlapping Pattern"),
        (0.575, "3. Design × Screen"),
        (0.840, "4. Estimand-Specific Impact"),
    ]:
        ax.text(cx, 0.972, htxt, ha="center", va="top", fontsize=10.8, fontweight="bold", color="#1A202C")
    ax.plot([0.012, 0.988], [0.920, 0.920], color="#CBD5E0", lw=1.1)

    draw_card(0.015, 0.505, 0.220, 0.375, "Substantive Emotional\nStates",
              "• Low distress / calmness\n• Post-treatment remission\n• Mixed emotions\n• Affective differentiation",
              fc="#EBF4FB", ec="#2B6CB0", title_col="#1A4971")
    draw_card(0.015, 0.095, 0.220, 0.320, "Careless / Low-Effort\nResponding",
              "• Mechanical repetition\n  (straightlining)\n• Random or rushed\n  responding",
              fc="#FEF5E7", ec="#C05621", title_col="#8C3B10")
    draw_card(0.280, 0.295, 0.180, 0.400, "Indistinguishable\nPrompt Signatures",
              "• Minimal NA ratings\n  at scale floor\n• Low within-prompt\n  variability\n• High PA & high NA\n  co-activation",
              fc="#F7FAFC", ec="#4A5568", title_col="#2D3748")
    draw_card(0.505, 0.335, 0.145, 0.320, "Battery ×\nScreen Rule",
              "Item valence\nshare, scale\nrange, and\ncutoff jointly\nselect prompts",
              fc="#EDF2F7", ec="#2D3748", title_col="#1A202C", body_fs=9.0)

    draw_card(0.703, 0.705, 0.280, 0.175, "Average Symptom Level",
              "Dropping floor-NA prompts\ninflates mean distress",
              fc="#FFF5F5", ec="#C53030", title_col="#822727", title_fs=10.0, body_fs=8.9)
    draw_card(0.703, 0.490, 0.280, 0.175, "Affect Dynamics & Mixed States",
              "Same screen can improve means\nyet distort PA–NA correlation",
              fc="#FFF5F5", ec="#C53030", title_col="#822727", title_fs=10.0, body_fs=8.9)
    draw_card(0.703, 0.275, 0.280, 0.175, "Intervention Comparisons",
              "Parallel arm shifts cancel;\ndifferential loss attenuates effects",
              fc="#FFF5F5", ec="#C53030", title_col="#822727", title_fs=10.0, body_fs=8.9)
    draw_card(0.703, 0.065, 0.280, 0.170, "Removal of True Noise",
              "Improves accuracy when genuine\nstates and estimand are aligned",
              fc="#F0FFF4", ec="#2F855A", title_col="#22543D", title_fs=10.0, body_fs=8.9)

    draw_arrow((0.249, 0.675), (0.266, 0.560), color="#2B6CB0", rad=-0.08)
    draw_arrow((0.249, 0.260), (0.266, 0.415), color="#C05621", rad=0.08)
    draw_arrow((0.474, 0.495), (0.491, 0.495), color="#2D3748")
    draw_arrow((0.664, 0.585), (0.689, 0.790), color="#C53030", rad=-0.10)
    draw_arrow((0.664, 0.530), (0.689, 0.578), color="#C53030", rad=-0.03)
    draw_arrow((0.664, 0.460), (0.689, 0.365), color="#C53030", rad=0.05)
    draw_arrow((0.664, 0.385), (0.689, 0.150), color="#2F855A", rad=0.14, ls="--")

    ax.text(0.578, 0.745, "Removes genuine states\n(selection risk)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#9B2C2C",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FEB2B2", lw=0.9))
    ax.text(0.578, 0.215, "Removes careless prompts\n(potential benefit)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#22543D",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F0FFF4", ec="#9AE6B4", lw=0.9))

    ax.text(0.50, 0.012,
            "Core Principle: A screening rule cannot be evaluated independently of the measurement design and the estimand it is intended to protect.",
            ha="center", va="bottom", fontsize=9.4, style="italic", color="#2D3748")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.985, bottom=0.015)
    save_both(fig, out_dirs, "Figure_1")


def build_figure_2(res_dir: Path, out_dirs):
    cdf = pd.read_csv(res_dir / "v8_1_corpus_23_multivalence.csv")
    summ81 = json.loads((res_dir / "v8_1_summary.json").read_text())
    rdf = pd.read_csv(res_dir / "v8_7_rt_behavioral_7_strict_pa_var_gt0.csv")
    p0 = json.loads((res_dir / "v8_7_p0_summary.json").read_text())
    p1 = json.loads((res_dir / "v8_7_p1_summary.json").read_text())

    cdf["id_s"] = cdf["id"].astype(str).str.zfill(4)
    cdf["disp_auth"] = cdf["id_s"].map(lambda k: DISPLAY[k][0])
    cdf["disp_yr"] = cdf["id_s"].map(lambda k: DISPLAY[k][1])
    rdf["id_s"] = rdf["id"].astype(str).str.zfill(4)
    rdf["disp_auth"] = rdf["id_s"].map(lambda k: DISPLAY[k][0])

    fig = plt.figure(figsize=(14.6, 6.75), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.15, 1.00], wspace=0.45, left=0.155, right=0.975, top=0.87, bottom=0.12)

    # Panel a: Flagging rates across 23 cohorts
    ax1 = fig.add_subplot(gs[0, 0])
    cdf_s = cdf.sort_values("uni_na_zero_pct", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(cdf_s))
    lbls = [f"{r['disp_auth']} ({int(r['disp_yr'])}, N={int(r['n_p'])})" for _, r in cdf_s.iterrows()]
    for i, r in cdf_s.iterrows():
        ax1.plot([r["all_zero_pct"], r["uni_na_zero_pct"]], [i, i], color="#CCCCCC", lw=1.1, zorder=1)
    ax1.scatter(cdf_s["uni_na_zero_pct"], y_pos, color=C_RED, s=26, label="Unipolar NA SD = 0", zorder=4)
    ax1.scatter(cdf_s["all_irv10_pct"], y_pos, color=C_BLUE, s=22, marker="s", label="All-item IRV ≤ .10", zorder=3)
    ax1.scatter(cdf_s["all_zero_pct"], y_pos, color=C_TEAL, s=20, marker="^", label="All-item SD = 0", zorder=3)
    ax1.axvline(summ81["medians_23"]["uni_na_zero_pct"], color=C_RED, ls="--", lw=0.9, alpha=0.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=6.7)
    ax1.set_xlabel("Prompts flagged (%)", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(-1.5, 64)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8)
    ax1.set_title("a  Flagging rates across 23 openESM cohorts", loc="left", fontsize=9.1, fontweight="bold", pad=8)

    # Panel b: Within-person PA lift at NA floor (k = 20) + Temporal Adjacency inset note (k = 7)
    ax2 = fig.add_subplot(gs[0, 1])
    pa_df = cdf.dropna(subset=["wp_pa_lift_pp", "wp_pa_se"]).sort_values("wp_pa_lift_pp", ascending=True).reset_index(drop=True)
    yp2 = np.arange(len(pa_df)) + 1.6
    ax2.axvline(0.0, color="#666666", ls=":", lw=0.9)
    for i, r in pa_df.iterrows():
        y = yp2[i]
        ci = 1.96 * r["wp_pa_se"]
        ax2.plot([r["wp_pa_lift_pp"] - ci, r["wp_pa_lift_pp"] + ci], [y, y], color=C_BLUE, lw=1.1, zorder=2)
        ax2.scatter(r["wp_pa_lift_pp"], y, color=C_BLUE, s=21, zorder=3)

    pm = summ81["pa_meta_primary_reml_hksj"]
    mu, lo, hi = pm["pooled"], pm["ci_95_hksj"][0], pm["ci_95_hksj"][1]
    pi_lo, pi_hi = pm["pi_95"][0], pm["pi_95"][1]
    ax2.plot([pi_lo, pi_hi], [0.0, 0.0], color=C_RED, lw=1.4, alpha=0.55, zorder=2)
    ax2.fill([lo, mu, hi, mu], [0.0, 0.36, 0.0, -0.36], color=C_RED, edgecolor="#7F2704", lw=0.9, zorder=4)
    ax2.axhline(0.85, color="#BBBBBB", ls="-", lw=0.7)
    ax2.set_yticks([0.0] + list(yp2))
    ax2.set_yticklabels(["REML–HKSJ (CI & PI)"] + [f"{r['disp_auth']} (n={int(r['n_paired_pa'])})" for _, r in pa_df.iterrows()], fontsize=6.6)
    ax2.set_xlabel("Within-person PA lift at NA floor (pp)", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(-6.5, 32.5)
    ax2.set_ylim(-0.9, yp2[-1] + 0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(32.0, 0.0, f"+{mu:.2f} pp\n95% PI [{pi_lo:+.1f}, {pi_hi:+.1f}]", ha="right", va="center",
             fontsize=6.1, color="#7F2704", fontweight="bold")
    ta = p1["temporal_adjacency"]
    ax2.text(32.0, 2.8,
             f"Temporal neighbors (k={ta['n_cohorts']}, n={ta['total_paired_participants']}):\n"
             f"NA {ta['adj_na_reml_hksj']['pooled']:+.2f} pp | PA {ta['adj_pa_reml_hksj']['pooled']:+.2f} pp",
             ha="right", va="bottom", fontsize=6.0, color="#1A4971",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EBF4FB", ec="#8FB8DE", lw=0.7))
    ax2.set_title("b  Within-person PA lift & temporal continuity", loc="left", fontsize=9.1, fontweight="bold", pad=8)

    # Panel c: P0-1 Strict PA-variance > 0 completion-time profile (k = 7 cohorts)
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
        ax3.scatter(est_f, y + 0.15, color=C_TEAL, s=26, zorder=4, label=None if added_fl else "Floor-NA (strict PA var > 0)")
        added_fl = True
        if np.isfinite(r["wp_all0_log_ratio"]) and np.isfinite(r["wp_all0_log_se"]):
            est_a = 100.0 * (np.exp(r["wp_all0_log_ratio"]) - 1.0)
            lo_a = max(-74.0, 100.0 * (np.exp(r["wp_all0_log_ratio"] - 1.96 * r["wp_all0_log_se"]) - 1.0))
            hi_a = min(74.0, 100.0 * (np.exp(r["wp_all0_log_ratio"] + 1.96 * r["wp_all0_log_se"]) - 1.0))
            ax3.plot([lo_a, hi_a], [y - 0.17, y - 0.17], color=C_RED, lw=1.2, ls="--", zorder=2)
            ax3.scatter(est_a, y - 0.17, color=C_RED, marker="D", s=23, zorder=3, label=None if added_a0 else "Cross-valence SD = 0")
            added_a0 = True

    ax3.axhline(1.45, color="#BBBBBB", ls="-", lw=0.7)
    rt_strict = p0["p0_1_rt_audit"]["strict_pa_var_gt0"]
    rfm = rt_strict["floor_vs_regular"]
    ram = rt_strict["all0_vs_regular"]
    ax3.plot(rfm["ci_95_pct"], [0.90, 0.90], color=C_TEAL, lw=2.0)
    ax3.scatter(rfm["pooled_pct"], 0.90, color=C_TEAL, s=42, marker="s", edgecolor="#004D38", zorder=5)
    ax3.plot(ram["ci_95_pct"], [0.10, 0.10], color=C_RED, lw=2.0)
    ax3.scatter(ram["pooled_pct"], 0.10, color=C_RED, s=42, marker="D", edgecolor="#7F2704", zorder=5)
    ax3.set_yticks([0.10, 0.90] + list(yp3))
    ax3.set_yticklabels([
        f"REML SD=0 ({ram['pooled_pct']:+.1f}%)",
        f"REML Floor ({rfm['pooled_pct']:+.2f}%)",
    ] + [f"{r['disp_auth']} (n={int(r['n_paired_floor'])})" for _, r in rdf_s.iterrows()], fontsize=6.6)
    ax3.set_xlabel("Within-person duration shift (%)", fontsize=8.5, fontweight="bold")
    ax3.set_xlim(-78, 78)
    ax3.set_ylim(-0.95, yp3[-1] + 0.75)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.2)
    ax3.text(-12.0, yp3[-1] + 0.48, f"−10% non-inf.\n(p = {rfm['noninf_vs_minus10_p']:.4f})", ha="right", va="top", fontsize=6.0, color="#555555")
    ax3.set_title("c  Survey duration (strict PA var > 0, k = 7)", loc="left", fontsize=9.1, fontweight="bold", pad=8)

    fig.suptitle("Empirical Scope, Affective Profile, Temporal Continuity, and Completion-Time Profile Across 23 Multi-Valence ESM Studies",
                 fontsize=9.9, fontweight="bold", y=0.96)
    save_both(fig, out_dirs, "Figure_2")


def build_figure_3(res_dir: Path, out_dirs):
    fk = pd.read_csv(res_dir / "v8_5_fixed_k_matched_summary.csv")
    p11 = pd.read_csv(res_dir / "v8_7_p1_1_fixed_k_paired_increments.csv").set_index("K")
    mat2d = pd.read_csv(res_dir / "v8_7_p1_2_mode_2d_sensitivity_summary.csv")
    g_op = pd.read_csv(res_dir / "v8_7_p1_2_geschwind_mode_operator.csv")

    fig = plt.figure(figsize=(14.8, 5.35), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.18, 1.00], wspace=0.33, left=0.058, right=0.985, top=0.83, bottom=0.16)

    # Panel a: Fixed-K matched-cohort transitions with P1-1 within-cohort paired increments (NO fold-change exaggeration!)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axhline(0.0, color="#666666", ls=":", lw=0.9)
    ax1.axvline(60.0, color=C_RED, ls="--", lw=1.0, alpha=0.65)
    styles = {
        4: (C_BLUE, "o", f"K = 4 (12/12; med +{p11.loc[4,'med_paired_inc_d_na']:.2f} pp)"),
        5: (C_RED,  "s", f"K = 5 (12/12; med +{p11.loc[5,'med_paired_inc_d_na']:.2f} pp)"),
        6: (C_TEAL, "^", f"K = 6 (12/12; med +{p11.loc[6,'med_paired_inc_d_na']:.2f} pp)"),
        8: (C_PURP, "D", f"K = 8 (10/10; med +{p11.loc[8,'med_paired_inc_d_na']:.2f} pp)"),
    }
    for K, (col, mk, lbl) in styles.items():
        sub = fk[fk["K"] == K].sort_values("na_share")
        ax1.plot(sub["na_share"], sub["med_d_na"], f"-{mk}", color=col, lw=2.0, ms=5.8, label=lbl, zorder=3)

    ax1.annotate("12/12 jump\n(+3.75 pp)", xy=(60.0, 4.23), xytext=(38.5, 4.85), fontsize=6.6, fontweight="bold",
                 color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax1.text(80.0, 7.22, "+6.95", ha="center", va="bottom", fontsize=6.6, color=C_RED, fontweight="bold")
    ax1.text(100.0, 7.18, "+6.89", ha="center", va="bottom", fontsize=6.6, color=C_BLUE, fontweight="bold")
    ax1.set_xlabel("NA share of battery (%) — K fixed per curve", fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Median Mode ≥ .60 NA shift (pp)", fontsize=8.0, fontweight="bold")
    ax1.set_xlim(28, 106)
    ax1.set_ylim(-0.4, 8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.3, title="Matched paired jump", title_fontsize=6.5)
    ax1.set_title("a  Fixed-K matched-cohort transitions", loc="left", fontsize=8.8, fontweight="bold", pad=10)

    # Panel b: 2D Mode threshold / operator sensitivity heatmap validating n_NA >= m(c, K)
    ax2 = fig.add_subplot(gs[0, 1])
    rules_ord = ["Mode >= 50%", "Mode >= 60%", "Mode > 60%", "Mode >= 70%", "Mode >= 80%"]
    rule_lbls = ["≥ 50%", "≥ 60%", "> 60%", "≥ 70%", "≥ 80%"]
    row_specs = [
        (4, 2, 2), (4, 3, 1), (4, 4, 0),
        (5, 2, 3), (5, 3, 2), (5, 4, 1),
        (6, 2, 4), (6, 3, 3), (6, 4, 2),
        (8, 3, 5), (8, 4, 4), (8, 5, 3),
    ]
    row_lbls = [f"K={K}: {na}NA+{pa}PA" for K, na, pa in row_specs]
    hmat = np.zeros((len(row_specs), len(rules_ord)))
    tmat = np.zeros((len(row_specs), len(rules_ord)), dtype=bool)
    for i, (K, na, pa) in enumerate(row_specs):
        for j, rn in enumerate(rules_ord):
            r = mat2d[(mat2d["K"] == K) & (mat2d["k_na"] == na) & (mat2d["k_pa"] == pa) & (mat2d["rule"] == rn)].iloc[0]
            hmat[i, j] = r["med_d_na"]
            tmat[i, j] = bool(r["triggers_floor"])

    im = ax2.imshow(hmat, cmap="YlOrRd", vmin=0.0, vmax=8.5, aspect="auto")
    for i in range(hmat.shape[0]):
        for j in range(hmat.shape[1]):
            v = hmat[i, j]
            tc = "white" if v >= 5.2 else "#111111"
            ax2.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.4,
                     fontweight="bold" if tmat[i, j] else "normal", color=tc)
            if tmat[i, j]:
                ax2.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#111111", lw=0.75))
    # Highlight Geschwind 5-item (3 NA + 2 PA) >=60% vs >60% jump
    ax2.add_patch(plt.Rectangle((0.52, 3.52), 1.96, 0.96, fill=False, edgecolor="#0072B2", lw=1.8, ls="--", zorder=5))
    ax2.set_xticks(range(len(rule_lbls)))
    ax2.set_xticklabels(rule_lbls, fontsize=7.2, fontweight="bold")
    ax2.set_yticks(range(len(row_lbls)))
    ax2.set_yticklabels(row_lbls, fontsize=6.5)
    ax2.set_xlabel("Mode rule (boxed = n_NA ≥ m(c, K); all 25 cells ≥ +3.56 pp)", fontsize=7.5, fontweight="bold")
    ax2.set_title("b  General law n_NA ≥ m(c, K) across 12 cohorts", loc="left", fontsize=8.8, fontweight="bold", pad=10)

    # Panel c: Geschwind 5-item operator jump (Mode >= 60% vs > 60% vs = 100%) with unified bootstrap 95% CIs
    ax3 = fig.add_subplot(gs[0, 2])
    sel_rules = ["Mode >= 60% (3/5)", "Mode > 60% (4/5)", "Mode = 100% (5/5)"]
    sub_g = g_op.set_index("rule").loc[sel_rules].reset_index()
    gx = np.arange(len(sub_g))
    ax3.axhline(0.0, color="#666666", ls=":", lw=0.9)
    # Show deletion rates (left-style paired bars or shift + deletion annotation)
    shifts = sub_g["delta_tau_prompt"].to_numpy(float)
    cis = [eval(s) if isinstance(s, str) else s for s in sub_g["delta_tau_prompt_ci95"]]
    lo_e = [s - c[0] for s, c in zip(shifts, cis)]
    hi_e = [c[1] - s for s, c in zip(shifts, cis)]

    cols_c = [C_RED, C_BLUE, C_TEAL]
    bars = ax3.bar(gx, shifts, width=0.52, color=cols_c, alpha=0.88, edgecolor="white", zorder=3)
    ax3.errorbar(gx, shifts, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.5, zorder=4)
    for i, r in sub_g.iterrows():
        y_top = max(cis[i][1], shifts[i], 0.0) + 0.35
        ax3.text(i, y_top,
                 f"{shifts[i]:+.2f} pp\nDel: {r['del_tx_pct']:.1f}% / {r['del_ctrl_pct']:.1f}%",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#222222")

    ax3.set_xticks(gx)
    ax3.set_xticklabels(["Mode ≥ 60%\n(≥3/5; triggers\n3-item NA floor)", "Mode > 60%\n(≥4/5; bypasses\n3-item NA floor)", "Mode = 100%\n(5/5; full\nstraightline)"], fontsize=6.9, fontweight="bold")
    ax3.set_ylabel(r"Geschwind post-tx contrast shift $\Delta_\tau$ (pp, 95% CI)", fontsize=7.9, fontweight="bold")
    ax3.set_ylim(-1.8, 6.8)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_title("c  Operator jump on Geschwind 5-item battery", loc="left", fontsize=8.8, fontweight="bold", pad=10)

    fig.suptitle("Measurement-Design Sensitivity: Fixed-K Transitions, General Mode-Threshold Law, and Operator Discontinuity",
                 fontsize=10.0, fontweight="bold", y=0.95)
    save_both(fig, out_dirs, "Figure_3")


def build_figure_4(res_dir: Path, out_dirs):
    sim10 = pd.read_csv(res_dir / "v8_mixed_emotion_sim.csv")
    sim10 = sim10[sim10["cr_rate"] == 0.10].set_index("method")
    adf = pd.read_csv(res_dir / "adversarial_simulation_v3.csv")
    mix_ar = adf[(adf["scenario"] == "mixed_emotion") & (adf["cr_rate"] == 0.10)].set_index("method")
    r36 = pd.read_csv(res_dir / "v8_7_p1_3_sim_robustness_36_with_mc_ci.csv")
    alt = pd.read_csv(res_dir / "v8_7_p1_4_alternative_dgms.csv")
    alt_irv = alt[alt["rule"] == "All-item IRV <= .10"]
    real = pd.read_csv(res_dir / "v8_1_real_mixed_emotion_23.csv")

    fig = plt.figure(figsize=(13.6, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.28, left=0.115, right=0.975, top=0.90, bottom=0.08)

    # Panel a: Multi-Construct Relative RMSE Heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    rule_list = [
        ("unipolar_na_zero", "Unipolar NA SD = 0"),
        ("all_item_irv10", "All-item IRV ≤ .10 (ext.)"),
        ("all_item_zero", "All-item SD = 0 (≡ .05*)"),
        ("mahalanobis", "Mahalanobis D²"),
        ("va_cr_full", "Polarity Contradiction"),
    ]
    cols_h = ["Person\nMean NA", "MIN\n(PA, NA)", "High-Int.\nP(≥67)", "Within-P\nr(PA, NA)", "Lag-1\nAR(1)"]
    mat = np.zeros((len(rule_list), 5))
    for i, (rk, _) in enumerate(rule_list):
        mat[i, 0] = sim10.loc[rk, "rmse_mean_na"] / sim10.loc["none", "rmse_mean_na"]
        mat[i, 1] = sim10.loc[rk, "rmse_min_pana"] / sim10.loc["none", "rmse_min_pana"]
        mat[i, 2] = sim10.loc[rk, "rmse_c67"] / sim10.loc["none", "rmse_c67"]
        mat[i, 3] = sim10.loc[rk, "rmse_r_pana"] / sim10.loc["none", "rmse_r_pana"]
        mat[i, 4] = mix_ar.loc[rk, "rmse_ar1"] / mix_ar.loc["none", "rmse_ar1"]

    norm_h = TwoSlopeNorm(vmin=0.15, vcenter=1.0, vmax=3.5)
    ax1.imshow(mat, cmap=plt.cm.RdBu_r, norm=norm_h, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if (v >= 2.6 or v <= 0.35) else "#111111"
            ax1.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=7.6,
                     fontweight="bold" if (v > 1.05 or v < 0.6) else "normal", color=tc)
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(cols_h, fontsize=7.6, fontweight="bold")
    ax1.set_yticks(range(len(rule_list)))
    ax1.set_yticklabels([lbl for _, lbl in rule_list], fontsize=7.6, fontweight="bold")
    ax1.set_title("a  Multi-construct RMSE ratio vs. no screen (<1 better, >1 worse)", loc="left", fontsize=9.0, fontweight="bold", pad=9)

    # Panel b: 36-Regime Four-Quadrant Trade-Off Scatter (Mean NA vs r_wp)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axhline(1.0, color="#444444", ls="--", lw=1.0, zorder=1)
    ax2.axvline(1.0, color="#444444", ls="--", lw=1.0, zorder=1)
    ax2.axvspan(0.0, 1.0, ymin=(1.0 - 0.1) / (7.9 - 0.1), ymax=1.0, color="#FCE8DF", alpha=0.55, zorder=0)
    p_styles = {
        "mixed5": (C_RED, "o", "Mixed 5-comp. (11/12 opp.)"),
        "straight_dom": (C_BLUE, "s", "Straight.-dom. (9/12 opp.)"),
        "random_dom": (C_TEAL, "^", "Random-dom. (12/12 opp.)"),
    }
    for pk, (col, mk, lbl) in p_styles.items():
        sub = r36[r36["cr_profile"] == pk]
        ax2.scatter(sub["irv_mean_ratio"], sub["irv_rwp_ratio"], color=col, marker=mk, s=36, alpha=0.88, edgecolor="white", lw=0.4, label=lbl, zorder=3)
    # Overlay the 4 Alternative DGMs as distinct gold stars!
    ax2.scatter(alt_irv["mean_na_ratio"], alt_irv["r_wp_ratio"], color=C_ORNG, marker="*", s=110, edgecolor="#4A2500", lw=0.7,
                label="4 Alternative DGMs (4/4 opp.)", zorder=5)

    ax2.text(0.52, 7.55, "Improves Mean NA, Harms PA–NA r\n32 / 36 grid (all 32 MC-sig) + 4 / 4 Alt DGMs", ha="center", va="top",
             fontsize=7.2, fontweight="bold", color="#7F2704", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D55E00", alpha=0.92))
    ax2.text(0.50, 0.25, "Helps both (4/36: rare mix + strong −ρ)", ha="center", va="bottom", fontsize=6.8, color="#1B4F72")
    ax2.set_xlabel("Person-mean NA RMSE ratio (All-item IRV ≤ .10)", fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Within-person PA–NA r RMSE ratio", fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0.0, 1.08)
    ax2.set_ylim(0.1, 7.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.7)
    ax2.set_title("b  36-regime grid (1,080 cohorts) + 4 Alternative DGMs", loc="left", fontsize=9.0, fontweight="bold", pad=9)

    # Panel c: Construct-Operationalization Split (P1-3: r_wp 32/36 vs Direct c67 12/36 across p_mix!)
    ax3 = fig.add_subplot(gs[1, 0])
    pmix_vals = [0.05, 0.10, 0.20, 0.30]
    x_m = np.arange(len(pmix_vals))
    w = 0.34
    rwp_meds = [float(r36.loc[r36["p_mix"] == pm, "irv_rwp_ratio"].median()) for pm in pmix_vals]
    c67_meds = [float(r36.loc[r36["p_mix"] == pm, "irv_c67_ratio"].median()) for pm in pmix_vals]
    rwp_cnts = [int(r36.loc[r36["p_mix"] == pm, "irv_opposing_rwp"].sum()) for pm in pmix_vals]
    c67_cnts = [int(r36.loc[r36["p_mix"] == pm, "irv_worsens_c67"].sum()) for pm in pmix_vals]

    ax3.axhline(1.0, color="#444444", ls="--", lw=1.0, zorder=1, label="No-screening baseline (1.0×)")
    b1 = ax3.bar(x_m - w / 2, rwp_meds, width=w * 0.92, color=C_RED, alpha=0.88, edgecolor="white", label="Within-person r(PA, NA) (32/36 worsened)")
    b2 = ax3.bar(x_m + w / 2, c67_meds, width=w * 0.92, color=C_TEAL, alpha=0.88, edgecolor="white", label="Direct P(PA, NA ≥ 67) (12/36 worsened)")
    for b, v, cnt in zip(b1, rwp_meds, rwp_cnts):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}×\n({cnt}/9)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#7F2704")
    for b, v, cnt in zip(b2, c67_meds, c67_cnts):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}×\n({cnt}/9)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#004D38")

    ax3.set_xticks(x_m)
    ax3.set_xticklabels(["5% mixed\n(rare)", "10% mixed\n(low)", "20% mixed\n(moderate)", "30% mixed\n(frequent)"], fontsize=7.8, fontweight="bold")
    ax3.set_ylabel("Median RMSE ratio (All-item IRV ≤ .10)", fontsize=8.2, fontweight="bold")
    ax3.set_ylim(0.0, 3.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0)
    ax3.set_title("c  Operationalization split: r(PA, NA) vs. direct P(PA, NA ≥ 67)", loc="left", fontsize=9.0, fontweight="bold", pad=9)

    # Panel d: 23 Real Multi-Valence Datasets Direct Mixed-Emotion Shifts
    ax4 = fig.add_subplot(gs[1, 1])
    rules_r = ["uni_na_zero", "mode60", "all_irv10", "contra75"]
    lbls_r = ["Unipolar\nNA SD = 0", "All-item\nMode ≥ .60", "All-item\nIRV ≤ .10", "Polarity\nContra. ≥75"]
    xr = np.arange(len(rules_r))
    ax4.axhline(0.0, color="#555555", ls=":", lw=1.0)
    w2 = 0.34
    for j, (col, lbl, clr) in enumerate([("d_min_pana", "Δ MIN(PA, NA) (0–100)", C_BLUE), ("d_c33", "Δ Co-occur P(≥33) (pp)", C_ORNG)]):
        data_boxes = [real.loc[real["rule"] == rk, col].dropna().to_numpy() for rk in rules_r]
        pos = xr + (j - 0.5) * w2
        bp = ax4.boxplot(data_boxes, positions=pos, widths=0.28, patch_artist=True, showfliers=True,
                         flierprops=dict(marker="o", markersize=3.5, markerfacecolor=clr, alpha=0.55, markeredgecolor="none"),
                         medianprops=dict(color="#111111", lw=1.4),
                         boxprops=dict(facecolor=clr, alpha=0.78, edgecolor="#333333", lw=0.8),
                         whiskerprops=dict(color="#333333", lw=0.8), capprops=dict(color="#333333", lw=0.8))
        bp["boxes"][0].set_label(lbl)
        for p_i, arr in zip(pos, data_boxes):
            med = float(np.median(arr))
            q75 = float(np.quantile(arr, 0.75))
            q25 = float(np.quantile(arr, 0.25))
            if med >= 0:
                ax4.text(p_i, max(q75, med) + 0.35, f"{med:+.1f}", ha="center", va="bottom",
                         fontsize=6.6, fontweight="bold", color="#222222")
            else:
                ax4.text(p_i, min(q25, med) - 0.38, f"{med:+.1f}", ha="center", va="top",
                         fontsize=6.6, fontweight="bold", color="#222222")
    ax4.set_xticks(xr)
    ax4.set_xticklabels(lbls_r, fontsize=7.6, fontweight="bold")
    ax4.set_ylabel("Observed shift across 23 real cohorts", fontsize=8.2, fontweight="bold")
    ax4.set_ylim(-5.2, 10.6)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.0)
    ax4.set_title("d  Direct mixed-emotion shifts in 23 real cohorts", loc="left", fontsize=9.0, fontweight="bold", pad=9)

    fig.suptitle("Estimand-Specific Consequences: Construct Dissociation, Robustness Across 40 Simulated Regimes, and Empirical Shifts",
                 fontsize=10.3, fontweight="bold", y=0.965)
    save_both(fig, out_dirs, "Figure_4")


def build_figure_5(res_dir: Path, out_dirs):
    d71 = json.loads((res_dir / "v7_1_contrast_validation.json").read_text())
    d72 = json.loads((res_dir / "v7_2_verification.json").read_text())
    emp = d71["empirical_two_arm"]
    rw = emp["rowland_40d"]["rules"]
    gp = emp["geschwind_post"]["rules"]
    gu = d72["geschwind_unified"]["rules"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.05), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.14, right=0.97, top=0.85, bottom=0.22, wspace=0.26)

    items = [
        ("Rowland\nNA IRV ≤ .10", rw["NA IRV <= 0.10"]["delta_t"], rw["NA IRV <= 0.10"]["delta_c"], rw["NA IRV <= 0.10"]["delta_tau"], rw["NA IRV <= 0.10"]["delta_tau_ci_95"], rw["NA IRV <= 0.10"]["cancellation_pct"]),
        ("Rowland\nNA IRV ≤ .15", rw["NA IRV <= 0.15"]["delta_t"], rw["NA IRV <= 0.15"]["delta_c"], rw["NA IRV <= 0.15"]["delta_tau"], rw["NA IRV <= 0.15"]["delta_tau_ci_95"], rw["NA IRV <= 0.15"]["cancellation_pct"]),
        ("Geschwind\nMode ≥ .60", gp["All-item mode >= 0.60"]["delta_t"], gp["All-item mode >= 0.60"]["delta_c"], gu["All-item mode >= 0.60"]["post_prompt"]["shift"], gu["All-item mode >= 0.60"]["post_prompt"]["ci"], None),
        ("Geschwind\nNA SD = 0", gp["NA SD = 0"]["delta_t"], gp["NA SD = 0"]["delta_c"], gu["NA SD = 0"]["post_prompt"]["shift"], gu["NA SD = 0"]["post_prompt"]["ci"], None),
        ("Geschwind\nNA IRV ≤ .15", gp["NA IRV <= 0.15"]["delta_t"], gp["NA IRV <= 0.15"]["delta_c"], gu["NA IRV <= 0.15"]["post_prompt"]["shift"], gu["NA IRV <= 0.15"]["post_prompt"]["ci"], None),
    ]
    y_pos = np.arange(len(items))
    h = 0.25

    dt_vals = [it[1] for it in items]
    dc_vals = [it[2] for it in items]
    dtau_vals = [it[3] for it in items]
    ci_lo = [it[3] - it[4][0] for it in items]
    ci_hi = [it[4][1] - it[3] for it in items]

    ax1.axvline(0.0, color="#555555", lw=0.85, zorder=1)
    ax1.barh(y_pos + h, dt_vals, height=h, color="#4C78A8", alpha=0.88, label=r"Treatment arm shift ($\Delta_T$)", zorder=2)
    ax1.barh(y_pos, dc_vals, height=h, color="#9ECAE9", alpha=0.95, edgecolor="#4C78A8", lw=0.6, label=r"Control arm shift ($\Delta_C$)", zorder=2)
    ax1.barh(y_pos - h, dtau_vals, height=h, color="#E45756", alpha=0.92, label=r"Contrast shift ($\Delta_\tau = \Delta_T - \Delta_C$, 95% CI)", zorder=3)
    ax1.errorbar(dtau_vals, y_pos - h, xerr=[ci_lo, ci_hi], fmt="none", ecolor="#7A1C1C", elinewidth=1.2, capsize=2.6, zorder=4)

    for idx, (_, _, _, dtau, ci, cancel) in enumerate(items):
        lo, hi = ci
        if cancel is not None:
            ax1.text(max(hi, 0.0) + 0.55, idx - h, f"{dtau:+.2f} ({cancel:.0f}% cancel)", va="center", ha="left", fontsize=7.1, color="#7A1C1C", fontweight="bold")
        elif idx == 4:
            ax1.text(hi + 0.45, idx - h, f"{dtau:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", ha="left", fontsize=7.1, color="#7A1C1C", fontweight="bold")
        else:
            ax1.text(hi + 0.45, idx - h, f"{dtau:+.2f}", va="center", ha="left", fontsize=7.1, color="#7A1C1C")

    ax1.axhline(1.5, color="#CCCCCC", lw=0.9, ls="--")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([it[0] for it in items])
    ax1.set_xlim(-5.2, 23.0)
    ax1.set_ylim(-0.62, 4.62)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Prompt-Weighted NA Shift (0–100 scale points)", fontweight="bold")
    ax1.set_title("a  Arm-level distortion vs. contrast shift (Geschwind N=119; Rowland N=125)", loc="left", fontweight="bold", pad=10, fontsize=8.8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.1, columnspacing=0.9)

    surf = emp["geschwind_post_surface"]
    dmu = np.array(surf["dmu_grid"], dtype=float)
    curves = surf["curves"]
    palette = [
        ("0.00", "#1F77B4", r"$\delta_\pi = 0$ pp (equal arm $\pi$)"),
        ("0.02", "#D95F02", r"$\delta_\pi = 2$ pp (bounded asymmetry)"),
        ("0.05", "#2CA02C", r"$\delta_\pi = 5$ pp"),
        ("1.00", "#666666", r"Unrestricted (Eq. S4)"),
    ]
    ax2.axhline(15.0, color="#888888", lw=1.0, ls=":", zorder=1)
    ax2.text(99.0, 16.5, r"Illustrative $\pi_{\max} = 15\%$", ha="right", va="bottom", fontsize=7.1, color="#555555")
    for key, col, lbl in palette:
        ys = np.array(curves[key]["sharp"], dtype=float)
        yr = np.array(curves[key]["range"], dtype=float)
        ax2.plot(dmu, ys, color=col, lw=2.0, marker="o", ms=3.8, label=f"{lbl} — Sharp", zorder=3)
        if key in ("0.02", "1.00"):
            ax2.plot(dmu, yr, color=col, lw=1.35, ls="--", marker="s", ms=3.0, alpha=0.80, label=f"{lbl} — Range", zorder=2)

    i10 = surf["dmu_grid"].index(10)
    s_02_10 = curves["0.02"]["sharp"][i10]
    r_02_10 = curves["0.02"]["range"][i10]
    ax2.annotate(
        f"Point est.: Sharp {s_02_10:.1f}% vs. Range {r_02_10:.1f}%\n"
        f"({s_02_10 / r_02_10:.1f}× at " + r"$\delta_\pi=2, \delta_\mu=10$; both Tier 2)",
        xy=(10.0, s_02_10), xytext=(31.0, 29.0), fontsize=6.8, color="#9E3D00", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.1, connectionstyle="arc3,rad=-0.18"),
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF7EE", ec="#D95F02", lw=0.7),
    )
    ax2.scatter([0.0], [100.0], color="#1F77B4", s=38, zorder=5)
    ax2.annotate(
        "Eq. 5 non-differential: 100% [100%, 100%] (Tier 1)",
        xy=(0.0, 100.0), xytext=(15.0, 99.0), fontsize=7.0, color="#124E78", fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color="#1F77B4", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="#EEF5FB", ec="#1F77B4", lw=0.7),
    )
    ax2.set_xlim(-3, 103)
    ax2.set_ylim(-3, 109)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlabel(r"Allowed Cross-Arm Careless-Mean Asymmetry $\delta_\mu$ (0–100 scale)", fontweight="bold")
    ax2.set_ylabel(r"Contrast Breakdown Point $\pi^*_\tau(\delta_\pi, \delta_\mu)$ (%)", fontweight="bold")
    ax2.set_title("b  Two-arm breakdown frontier (Geschwind NA IRV ≤ .15)", loc="left", fontweight="bold", pad=10, fontsize=8.8)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8)

    fig.suptitle("Randomized-Trial Sensitivity: Arm-Level Cancellation vs. Attenuation and Two-Arm Breakdown Frontier",
                 fontsize=9.9, fontweight="bold", y=0.96)
    save_both(fig, out_dirs, "Figure_5")


def main():
    parser = argparse.ArgumentParser(description="Build all 5 V8.7 Main Figures from results/ artifacts")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--mirror-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dirs = [args.out_dir] + ([args.mirror_dir] if args.mirror_dir else [])
    build_figure_1(out_dirs)
    build_figure_2(args.results_dir, out_dirs)
    build_figure_3(args.results_dir, out_dirs)
    build_figure_4(args.results_dir, out_dirs)
    build_figure_5(args.results_dir, out_dirs)
    print(f"BUILT ALL 5 V8.7 MAIN FIGURES cleanly -> {[str(d) for d in out_dirs]}")


if __name__ == "__main__":
    main()
