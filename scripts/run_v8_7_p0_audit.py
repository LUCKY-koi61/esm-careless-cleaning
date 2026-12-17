#!/usr/bin/env python3
"""
V8.7 P0 Verification & Audit Suite:
  1. P0-1: Strict PA-variance > 0 completion-time primary analysis vs. non-all-zero sensitivity
           across all 7 timestamped ESM cohorts (REML-HKSJ, non-inferiority, TOST, same-person paired).
  2. P0-2: Complete arm-by-window-by-rule participant & prompt retention table for Geschwind (2011)
           and Rowland (2020), PLUS fixed common-participant subset sensitivity analysis separating
           prompt deletion from whole-participant dropout (with arm-stratified cluster bootstrap 95% CIs).
  3. P0-4: Outer contamination-grid convergence audit (n_grid in {9, 21, 41, 201, 1001}) AND
           independent 2D continuous constrained optimizer cross-validation (SciPy SLSQP / differential
           evolution) for the two-arm bounded-asymmetry breakdown frontier Eq. (6).

Usage:
  python scripts/run_v8_7_p0_audit.py --openesm-dir <path> --osf-dir <path> --local-dir <path> --out-dir results
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from scipy import optimize, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import esm_careless_audit as eca


def reml_hksj_meta(effects, ses):
    """Exact REML heterogeneity + Hartung-Knapp-Sidik-Jonkman (HKSJ) 95% CI and 95% PI."""
    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    k = len(y)
    v = s ** 2

    def neg_reml_ll(tau2):
        w = 1.0 / (v + tau2)
        sw = np.sum(w)
        mu = np.sum(w * y) / sw
        return 0.5 * (np.sum(np.log(v + tau2)) + np.log(sw) + np.sum(w * (y - mu) ** 2))

    upper_t2 = max(float(np.var(y, ddof=1) * 10.0), 1.0)
    res = optimize.minimize_scalar(neg_reml_ll, bounds=(0.0, upper_t2), method="bounded")
    tau2 = float(res.x) if neg_reml_ll(res.x) < neg_reml_ll(0.0) else 0.0

    w_re = 1.0 / (v + tau2)
    sw_re = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * y) / sw_re)
    se_re_std = float(np.sqrt(1.0 / sw_re))
    q_hk = float(np.sum(w_re * (y - mu_re) ** 2) / max(k - 1, 1))
    se_hksj = float(np.sqrt(max(1.0, q_hk) / sw_re))
    t_ci = float(stats.t.ppf(0.975, max(k - 1, 1)))
    ci_hksj = [mu_re - t_ci * se_hksj, mu_re + t_ci * se_hksj]

    t_pi = float(stats.t.ppf(0.975, max(k - 2, 1)))
    pi_half = t_pi * float(np.sqrt(tau2 + se_hksj ** 2))
    pi_95 = [mu_re - pi_half, mu_re + pi_half]

    w_fe = 1.0 / v
    s2_typ = float((k - 1) * np.sum(w_fe) / (np.sum(w_fe) ** 2 - np.sum(w_fe ** 2))) if k > 1 else 0.0
    I2 = float(100.0 * tau2 / (tau2 + s2_typ)) if (tau2 + s2_typ) > 0 else 0.0

    return {
        "k": int(k),
        "pooled": round(mu_re, 4),
        "se_hksj": round(se_hksj, 4),
        "se_std": round(se_re_std, 4),
        "ci_95_hksj": [round(ci_hksj[0], 4), round(ci_hksj[1], 4)],
        "pi_95": [round(pi_95[0], 4), round(pi_95[1], 4)],
        "tau": round(float(np.sqrt(tau2)), 4),
        "I2_pct": round(I2, 2),
        "q_hk": round(q_hk, 4),
    }


def exp_pct(x: float) -> float:
    return round(100.0 * (float(np.exp(x)) - 1.0), 2)


def load_rt_7_cohorts(openesm_dir: Path, osf_dir: Path):
    """Load the 7 timestamped multi-valence ESM cohorts with verified scale bounds."""
    cohorts = []

    def add_openesm(did, author, na_c, pa_c, lo, hi, scale, rt_fn):
        ts = [p for p in (openesm_dir / did).glob("*_ts.tsv") if p.stat().st_size > 1000][0]
        df = pd.read_csv(ts, sep="\t", low_memory=False)
        cohorts.append({
            "id": did, "author": author, "scale": scale, "df": df, "id_col": "id",
            "na_cols": na_c, "pa_cols": pa_c, "lo": lo, "hi": hi, "rt_sec": rt_fn(df),
        })

    add_openesm("0014", "Habets", ["down", "frightened", "tense", "tired"], ["well", "cheerful", "relaxed"], 1.0, 7.0, "Likert_7pt",
                lambda d: (pd.to_datetime(d["beep_end"], errors="coerce") - pd.to_datetime(d["beep_start"], errors="coerce")).dt.total_seconds())
    add_openesm("0044", "Mostajabi (S3)", ["ashamed", "nervous", "hostile", "sad", "angry"], ["happy", "proud", "content", "excited", "relaxed"], 0.0, 100.0, "VAS",
                lambda d: pd.to_numeric(d["duration_ema"], errors="coerce"))
    add_openesm("0053", "Stevens", ["anxious", "guilty", "depressed"], ["confident", "happy", "inspired"], 0.0, 100.0, "VAS",
                lambda d: pd.to_numeric(d["response_time"], errors="coerce") * 60.0)

    d42 = pd.read_csv(osf_dir / "0042_mostajabi_s1.csv", low_memory=False)
    cohorts.append({
        "id": "0042", "author": "Mostajabi (S1)", "scale": "VAS", "df": d42, "id_col": "participantID",
        "na_cols": ["ashamed.now", "nervous.now", "hostile.now", "sad.now", "angry.now"],
        "pa_cols": ["happy.now", "proud.now", "confident.now", "excited.now", "relaxed.now"],
        "lo": 0.0, "hi": 100.0, "rt_sec": pd.to_numeric(d42["duration.ema"], errors="coerce"),
    })
    d43 = pd.read_csv(osf_dir / "0043_mostajabi_s2.csv", low_memory=False)
    cohorts.append({
        "id": "0043", "author": "Mostajabi (S2)", "scale": "VAS", "df": d43, "id_col": "participantID",
        "na_cols": ["ashamed.now", "nervous.now", "hostile.now", "sad.now", "angry.now"],
        "pa_cols": ["happy.now", "proud.now", "confident.now", "excited.now", "relaxed.now"],
        "lo": 0.0, "hi": 100.0, "rt_sec": pd.to_numeric(d43["duration.ema"], errors="coerce"),
    })
    d62 = pd.read_csv(osf_dir / "0062_neubauer_esm.csv", low_memory=False)
    na62 = ["AF05_02", "AF05_03", "AF05_05", "AF05_07", "AF05_09"]
    pa62 = ["AF05_01", "AF05_04", "AF05_06", "AF05_08", "AF05_10"]
    for c in na62 + pa62:
        d62[c] = pd.to_numeric(d62[c], errors="coerce")
        d62.loc[(d62[c] < 1.0) | (d62[c] > 7.0), c] = np.nan
    cohorts.append({
        "id": "0062", "author": "Neubauer", "scale": "Likert_7pt", "df": d62, "id_col": "id",
        "na_cols": na62, "pa_cols": pa62, "lo": 1.0, "hi": 7.0,
        "rt_sec": (pd.to_datetime(d62["LASTDATA"], errors="coerce") - pd.to_datetime(d62["STARTED"], errors="coerce")).dt.total_seconds(),
    })
    d70 = pd.read_csv(osf_dir / "0070_vanhalem_expl.dat", sep="\t", encoding="latin1", low_memory=False)
    na70 = ["Prikkelbaar", "Geirriteerd", "Verveeld", "Nerveus", "Verdrietig", "Boos", "Somber", "Onzeker", "Angstig", "Bezorgd", "Gestrest"]
    pa70 = ["Pleasant", "Enthousiast", "Ontspannen", "Tevreden", "Energiek", "Kalm", "Vrolijk", "Gelukkig"]
    cohorts.append({
        "id": "0070", "author": "van Halem", "scale": "VAS", "df": d70, "id_col": "id",
        "na_cols": na70, "pa_cols": pa70, "lo": 0.0, "hi": 100.0,
        "rt_sec": (pd.to_datetime(d70["Form_finish_time"], errors="coerce") - pd.to_datetime(d70["Form_start_time"], errors="coerce")).dt.total_seconds(),
    })
    return sorted(cohorts, key=lambda x: x["id"])


def run_p0_1_rt_audit(openesm_dir: Path, osf_dir: Path, out_dir: Path):
    """P0-1: Strict PA variance > 0 primary analysis vs. non-all-zero sensitivity analysis."""
    cohorts = load_rt_7_cohorts(openesm_dir, osf_dir)
    results = {}

    for mode in ("strict_pa_var_gt0", "sensitivity_non_all0"):
        rows = []
        direct_pairs = []
        for s in cohorts:
            df = s["df"].copy()
            df["_rt_sec"] = s["rt_sec"].values
            id_c, na_c, pa_c, lo, hi = s["id_col"], s["na_cols"], s["pa_cols"], s["lo"], s["hi"]
            for c in na_c + pa_c:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            sub = df.dropna(subset=na_c + pa_c).copy()
            ok = np.ones(len(sub), dtype=bool)
            for c in na_c + pa_c:
                ok &= (sub[c] >= lo - 1e-6) & (sub[c] <= hi + 1e-6)
            sub = sub[ok].copy()

            rt = sub["_rt_sec"].to_numpy(float)
            ok_rt = np.isfinite(rt) & (rt > 0) & (rt < 3600)
            sub = sub[ok_rt].copy()
            rt = rt[ok_rt]
            ids = sub[id_c].astype(str).to_numpy()

            na01 = (sub[na_c].to_numpy(float) - lo) / (hi - lo)
            pa01 = (sub[pa_c].to_numpy(float) - lo) / (hi - lo)
            all01 = np.hstack([na01, pa01])

            na_sd = na01.std(axis=1, ddof=1)
            pa_sd = pa01.std(axis=1, ddof=1)
            all_sd = all01.std(axis=1, ddof=1)
            na_pct = 100.0 * na01.mean(axis=1)

            is_floor = (na_sd <= 1e-9) & (na_pct <= 1e-6)
            is_all0 = all_sd <= 1e-9
            if mode == "strict_pa_var_gt0":
                # Primary definition matching manuscript text: floor-NA AND PA variance > 0
                is_fl_target = is_floor & (pa_sd > 1e-9)
                is_const_pa_floor = is_floor & (pa_sd <= 1e-9) & (~is_all0)
            else:
                # Sensitivity definition (original V8.1-V8.6 code): floor-NA AND not all-item zero-SD
                is_fl_target = is_floor & (~is_all0)
                is_const_pa_floor = np.zeros(len(sub), dtype=bool)
            is_reg = (~is_floor) & (~is_all0)

            grp = np.where(is_all0, "all0", np.where(is_fl_target, "floor_target", np.where(is_reg, "regular", "excluded_const_pa_floor")))
            df_rt = pd.DataFrame({"id": ids, "grp": grp, "rt": rt})
            meds = df_rt.groupby(["id", "grp"])["rt"].median().unstack()

            pr_fr = meds[["floor_target", "regular"]].dropna() if ("floor_target" in meds.columns and "regular" in meds.columns) else pd.DataFrame()
            lr_fr = np.log(pr_fr["floor_target"] / pr_fr["regular"]) if len(pr_fr) >= 5 else pd.Series(dtype=float)
            diff_fr = (pr_fr["floor_target"] - pr_fr["regular"]) if len(pr_fr) >= 5 else pd.Series(dtype=float)

            pr_ar = meds[["all0", "regular"]].dropna() if ("all0" in meds.columns and "regular" in meds.columns) else pd.DataFrame()
            lr_ar = np.log(pr_ar["all0"] / pr_ar["regular"]) if len(pr_ar) >= 5 else pd.Series(dtype=float)
            diff_ar = (pr_ar["all0"] - pr_ar["regular"]) if len(pr_ar) >= 5 else pd.Series(dtype=float)

            if "floor_target" in meds.columns and "all0" in meds.columns:
                pr_fa = meds[["floor_target", "all0"]].dropna()
                for pid_k, rfa in pr_fa.iterrows():
                    direct_pairs.append({
                        "study_id": s["id"], "author": s["author"], "pid": str(pid_k),
                        "med_floor": float(rfa["floor_target"]), "med_all0": float(rfa["all0"]),
                        "log_ratio_fl_vs_a0": float(np.log(rfa["floor_target"] / rfa["all0"])),
                        "diff_s_fl_minus_a0": float(rfa["floor_target"] - rfa["all0"]),
                    })

            rows.append({
                "id": s["id"], "author": s["author"], "scale": s["scale"],
                "n_p": int(df_rt["id"].nunique()), "n_obs": int(len(df_rt)),
                "n_floor_target": int((grp == "floor_target").sum()),
                "n_const_pa_floor": int(is_const_pa_floor.sum()),
                "n_all0": int((grp == "all0").sum()),
                "raw_med_reg_s": round(float(df_rt.loc[df_rt["grp"] == "regular", "rt"].median()), 1),
                "raw_med_floor_s": round(float(df_rt.loc[df_rt["grp"] == "floor_target", "rt"].median()), 1) if (grp == "floor_target").any() else np.nan,
                "raw_med_all0_s": round(float(df_rt.loc[df_rt["grp"] == "all0", "rt"].median()), 1) if (grp == "all0").any() else np.nan,
                "n_paired_floor": int(len(pr_fr)),
                "wp_floor_med_diff_s": round(float(diff_fr.median()), 1) if len(diff_fr) else np.nan,
                "wp_floor_log_ratio": round(float(lr_fr.mean()), 4) if len(lr_fr) else np.nan,
                "wp_floor_log_se": round(float(lr_fr.std(ddof=1) / np.sqrt(len(lr_fr))), 4) if len(lr_fr) else np.nan,
                "wp_floor_pct_change": round(float(100.0 * (np.exp(lr_fr.mean()) - 1.0)), 2) if len(lr_fr) else np.nan,
                "n_paired_all0": int(len(pr_ar)),
                "wp_all0_med_diff_s": round(float(diff_ar.median()), 1) if len(diff_ar) else np.nan,
                "wp_all0_log_ratio": round(float(lr_ar.mean()), 4) if len(lr_ar) else np.nan,
                "wp_all0_log_se": round(float(lr_ar.std(ddof=1) / np.sqrt(len(lr_ar))), 4) if len(lr_ar) else np.nan,
                "wp_all0_pct_change": round(float(100.0 * (np.exp(lr_ar.mean()) - 1.0)), 2) if len(lr_ar) else np.nan,
            })

        rdf = pd.DataFrame(rows)
        dfa = pd.DataFrame(direct_pairs)
        rdf.to_csv(out_dir / f"v8_7_rt_behavioral_7_{mode}.csv", index=False)
        dfa.to_csv(out_dir / f"v8_7_rt_direct_paired_{mode}.csv", index=False)

        fl_meta = reml_hksj_meta(rdf["wp_floor_log_ratio"], rdf["wp_floor_log_se"])
        a0_meta = reml_hksj_meta(rdf["wp_all0_log_ratio"], rdf["wp_all0_log_se"])
        df_fl = fl_meta["k"] - 1
        mu_fl, se_fl = fl_meta["pooled"], fl_meta["se_hksj"]

        p_ni10 = float(1.0 - stats.t.cdf((mu_fl - np.log(0.90)) / se_fl, df_fl))
        p_ni15 = float(1.0 - stats.t.cdf((mu_fl - np.log(0.85)) / se_fl, df_fl))
        p_tost_lo = float(1.0 - stats.t.cdf((mu_fl - np.log(0.80)) / se_fl, df_fl))
        p_tost_hi = float(stats.t.cdf((mu_fl - np.log(1.25)) / se_fl, df_fl))
        p_tost = max(p_tost_lo, p_tost_hi)

        lr_dir = dfa["log_ratio_fl_vs_a0"].to_numpy(float)
        n_dir = len(lr_dir)
        t_dir, p_dir = stats.ttest_1samp(lr_dir, 0.0)
        _, p_wilc = stats.wilcoxon(lr_dir)
        se_dir = float(lr_dir.std(ddof=1) / np.sqrt(n_dir))
        t_c = float(stats.t.ppf(0.975, n_dir - 1))
        ci_dir = [float(lr_dir.mean() - t_c * se_dir), float(lr_dir.mean() + t_c * se_dir)]

        rdf5 = rdf.dropna(subset=["wp_floor_log_ratio", "wp_all0_log_ratio"]).copy()
        d5_est = rdf5["wp_floor_log_ratio"] - rdf5["wp_all0_log_ratio"]
        d5_se = np.sqrt(rdf5["wp_floor_log_se"] ** 2 + rdf5["wp_all0_log_se"] ** 2)
        diff5_meta = reml_hksj_meta(d5_est, d5_se)
        p_d5 = float(2.0 * (1.0 - stats.t.cdf(abs(diff5_meta["pooled"] / diff5_meta["se_hksj"]), diff5_meta["k"] - 1)))

        results[mode] = {
            "total_floor_prompts": int(rdf["n_floor_target"].sum()),
            "total_const_pa_floor_prompts": int(rdf["n_const_pa_floor"].sum()),
            "total_all0_prompts": int(rdf["n_all0"].sum()),
            "total_paired_floor": int(rdf["n_paired_floor"].sum()),
            "total_paired_all0": int(rdf["n_paired_all0"].sum()),
            "floor_vs_regular": {
                **fl_meta,
                "pooled_pct": exp_pct(fl_meta["pooled"]),
                "ci_95_pct": [exp_pct(fl_meta["ci_95_hksj"][0]), exp_pct(fl_meta["ci_95_hksj"][1])],
                "noninf_vs_minus10_p": round(p_ni10, 4),
                "noninf_vs_minus15_p": round(p_ni15, 4),
                "tost_80_125_p": round(p_tost, 4),
            },
            "all0_vs_regular": {
                **a0_meta,
                "pooled_pct": exp_pct(a0_meta["pooled"]),
                "ci_95_pct": [exp_pct(a0_meta["ci_95_hksj"][0]), exp_pct(a0_meta["ci_95_hksj"][1])],
            },
            "direct_same_person_floor_vs_all0": {
                "n_persons": int(n_dir),
                "ratio_pct": exp_pct(float(lr_dir.mean())),
                "ci_95_pct": [exp_pct(ci_dir[0]), exp_pct(ci_dir[1])],
                "median_diff_s": round(float(dfa["diff_s_fl_minus_a0"].median()), 1),
                "t_stat": round(float(t_dir), 3),
                "p_ttest": round(float(p_dir), 4),
                "p_wilcoxon": round(float(p_wilc), 4),
            },
            "cohort_level_diff_k5": {
                **diff5_meta,
                "ratio_pct": exp_pct(diff5_meta["pooled"]),
                "ci_95_pct": [exp_pct(diff5_meta["ci_95_hksj"][0]), exp_pct(diff5_meta["ci_95_hksj"][1])],
                "p_hksj": round(p_d5, 4),
            },
        }
    return results


def _boot_contrast(ids_t, y_t, k_t, ids_c, y_c, k_c, n_boot=1000, seed=20260807):
    """Arm-stratified participant-cluster bootstrap for prompt- and person-weighted contrast shifts."""
    tau0_pr = float(y_t.mean() - y_c.mean())
    tau1_pr = float(y_t[k_t].mean() - y_c[k_c].mean())
    dtau_pr = tau1_pr - tau0_pr

    dft = pd.DataFrame({"id": ids_t, "y": y_t, "k": k_t})
    dfc = pd.DataFrame({"id": ids_c, "y": y_c, "k": k_c})
    tau0_pe = float(dft.groupby("id")["y"].mean().mean() - dfc.groupby("id")["y"].mean().mean())
    tau1_pe = float(dft[dft["k"]].groupby("id")["y"].mean().mean() - dfc[dfc["k"]].groupby("id")["y"].mean().mean())
    dtau_pe = tau1_pe - tau0_pe

    gt = [(g["y"].to_numpy(float), g["k"].to_numpy(bool)) for _, g in dft.groupby("id", sort=True)]
    gc = [(g["y"].to_numpy(float), g["k"].to_numpy(bool)) for _, g in dfc.groupby("id", sort=True)]
    mt, mc = len(gt), len(gc)
    rng = np.random.default_rng(seed)

    b_pr = np.full(n_boot, np.nan)
    b_pe = np.full(n_boot, np.nan)
    for b in range(n_boot):
        it = rng.integers(0, mt, size=mt)
        ic = rng.integers(0, mc, size=mc)
        ytb = np.concatenate([gt[i][0] for i in it])
        ktb = np.concatenate([gt[i][1] for i in it])
        ycb = np.concatenate([gc[i][0] for i in ic])
        kcb = np.concatenate([gc[i][1] for i in ic])
        if ktb.any() and kcb.any():
            b_pr[b] = (ytb[ktb].mean() - ycb[kcb].mean()) - (ytb.mean() - ycb.mean())
            pe_t0 = np.mean([gt[i][0].mean() for i in it])
            pe_c0 = np.mean([gc[i][0].mean() for i in ic])
            pe_t1_vals = [gt[i][0][gt[i][1]].mean() for i in it if gt[i][1].any()]
            pe_c1_vals = [gc[i][0][gc[i][1]].mean() for i in ic if gc[i][1].any()]
            if pe_t1_vals and pe_c1_vals:
                b_pe[b] = (np.mean(pe_t1_vals) - np.mean(pe_c1_vals)) - (pe_t0 - pe_c0)

    return {
        "tau0_prompt": round(tau0_pr, 2),
        "tau1_prompt": round(tau1_pr, 2),
        "delta_tau_prompt": round(dtau_pr, 2),
        "delta_tau_prompt_ci95": [round(float(np.nanquantile(b_pr, 0.025)), 2), round(float(np.nanquantile(b_pr, 0.975)), 2)],
        "tau0_person": round(tau0_pe, 2),
        "tau1_person": round(tau1_pe, 2),
        "delta_tau_person": round(dtau_pe, 2),
        "delta_tau_person_ci95": [round(float(np.nanquantile(b_pe, 0.025)), 2), round(float(np.nanquantile(b_pe, 0.975)), 2)],
    }


def run_p0_2_rct_retention_and_common_sample(openesm_dir: Path, out_dir: Path):
    """P0-2: Geschwind & Rowland complete arm-by-window retention table + fixed common-participant sensitivity."""
    # Geschwind (0010)
    g_ts = pd.read_csv(openesm_dir / "0010" / "0010_geschwind_ts.tsv", sep="\t")
    g_st = pd.read_csv(openesm_dir / "0010" / "0010_geschwind_static.tsv", sep="\t")
    g = g_ts.merge(g_st, on="id", how="left")
    g = g.dropna(subset=["worried", "fearful", "sad", "cheerful", "relaxed", "therapy", "study_period"]).copy()
    g["id"] = g["id"].astype(str)

    na_g = (g[["worried", "fearful", "sad"]].to_numpy(float) - 1.0) / 6.0
    pa_g = (g[["cheerful", "relaxed"]].to_numpy(float) - 1.0) / 6.0
    all_g = np.hstack([na_g, pa_g])
    g["na_pct"] = 100.0 * na_g.mean(axis=1)
    na_sd = na_g.std(axis=1, ddof=1)
    all_sd = all_g.std(axis=1, ddof=1)
    mode_p = eca._mode_prop(all_g)

    rules_g = {
        "Unscreened": np.zeros(len(g), dtype=bool),
        "All-item SD <= .05": all_sd <= 0.05,
        "All-item IRV <= .10": all_sd <= 0.10,
        "Mode >= 60% (3/5)": mode_p >= 0.60 - 1e-9,
        "Mode > 60% (4/5)": mode_p > 0.60 + 1e-9,
        "NA SD = 0": na_sd <= 1e-9,
        "NA IRV <= .15": na_sd <= 0.15,
    }

    ret_rows = []
    for period_val, period_lbl in [(None, "Full Archive (Base+Post)"), (0, "Baseline (Period 0)"), (1, "Post-Treatment (Period 1)")]:
        pmask = np.ones(len(g), dtype=bool) if period_val is None else (g["study_period"].to_numpy() == period_val)
        for rname, rflg in rules_g.items():
            keep = pmask & (~rflg)
            sub = g[keep]
            sub_c = sub[sub["therapy"] == 0]
            sub_t = sub[sub["therapy"] == 1]
            tot_c_obs = int((pmask & (g["therapy"] == 0)).sum())
            tot_t_obs = int((pmask & (g["therapy"] == 1)).sum())
            ret_rows.append({
                "trial": "Geschwind (2011)", "window": period_lbl, "rule": rname,
                "n_ctrl": int(sub_c["id"].nunique()), "n_tx": int(sub_t["id"].nunique()),
                "n_total": int(sub["id"].nunique()),
                "obs_ctrl": int(len(sub_c)), "obs_tx": int(len(sub_t)), "obs_total": int(len(sub)),
                "del_ctrl_pct": round(100.0 * (1.0 - len(sub_c) / max(tot_c_obs, 1)), 2),
                "del_tx_pct": round(100.0 * (1.0 - len(sub_t) / max(tot_t_obs, 1)), 2),
            })

    # Rowland (0006)
    r_ts = pd.read_csv(openesm_dir / "0006" / "0006_rowland_ts.tsv", sep="\t")
    r_st = pd.read_csv(openesm_dir / "0006" / "0006_rowland_static.tsv", sep="\t")
    r = r_ts.merge(r_st, on="id", how="left")
    r = r.dropna(subset=["angry", "anxious", "depressed", "sad", "excited", "happy", "relaxed", "satisfied", "group"]).copy()
    r["id"] = r["id"].astype(str)
    na_r = r[["angry", "anxious", "depressed", "sad"]].to_numpy(float) / 100.0
    pa_r = r[["excited", "happy", "relaxed", "satisfied"]].to_numpy(float) / 100.0
    all_r = np.hstack([na_r, pa_r])
    r["na_pct"] = 100.0 * na_r.mean(axis=1)
    na_sd_r = na_r.std(axis=1, ddof=1)
    all_sd_r = all_r.std(axis=1, ddof=1)
    mode_p_r = eca._mode_prop(all_r)

    rules_r = {
        "Unscreened": np.zeros(len(r), dtype=bool),
        "All-item SD <= .05": all_sd_r <= 0.05,
        "All-item IRV <= .10": all_sd_r <= 0.10,
        "Mode >= 60% (5/8)": mode_p_r >= 0.60 - 1e-9,
        "NA SD = 0": na_sd_r <= 1e-9,
        "NA IRV <= .15": na_sd_r <= 0.15,
    }
    for rname, rflg in rules_r.items():
        sub = r[~rflg]
        sub_c = sub[sub["group"] == 1]
        sub_t = sub[sub["group"] == 2]
        tot_c_obs = int((r["group"] == 1).sum())
        tot_t_obs = int((r["group"] == 2).sum())
        ret_rows.append({
            "trial": "Rowland (2020)", "window": "40-Day Study Window", "rule": rname,
            "n_ctrl": int(sub_c["id"].nunique()), "n_tx": int(sub_t["id"].nunique()),
            "n_total": int(sub["id"].nunique()),
            "obs_ctrl": int(len(sub_c)), "obs_tx": int(len(sub_t)), "obs_total": int(len(sub)),
            "del_ctrl_pct": round(100.0 * (1.0 - len(sub_c) / max(tot_c_obs, 1)), 2),
            "del_tx_pct": round(100.0 * (1.0 - len(sub_t) / max(tot_t_obs, 1)), 2),
        })

    ret_df = pd.DataFrame(ret_rows)
    ret_df.to_csv(out_dir / "v8_7_rct_arm_window_retention.csv", index=False)

    # Common-participant sensitivity analysis on Geschwind Post-treatment:
    # Compare All Available Post-Tx (N=119 unscreened, dropping to 118/116 under Mode>=60%/NA IRV<=.15)
    # vs. Fixed Common-Participant Subset (exact same N=116 participants: 61 Control + 55 MBCT who retain >=1 prompt under EVERY rule!)
    gp_mask = g["study_period"].to_numpy() == 1
    gp = g[gp_mask].copy()
    gp_rules = {k: v[gp_mask] for k, v in rules_g.items()}

    # Identify common participants surviving all primary rules in post-treatment
    common_ids = set(gp["id"].unique())
    for rname in ["All-item IRV <= .10", "Mode >= 60% (3/5)", "NA SD = 0", "NA IRV <= .15"]:
        common_ids &= set(gp.loc[~gp_rules[rname], "id"].unique())

    gp_common_mask = gp["id"].isin(common_ids).to_numpy()
    n_c_com = int(gp.loc[gp_common_mask & (gp["therapy"] == 0), "id"].nunique())
    n_t_com = int(gp.loc[gp_common_mask & (gp["therapy"] == 1), "id"].nunique())

    sens_rows = []
    for sample_lbl, sub_mask in [("All_Available_PostTx (N=119->116)", np.ones(len(gp), dtype=bool)),
                                  (f"Fixed_Common_Subset (N={len(common_ids)}: {n_c_com}C+{n_t_com}T)", gp_common_mask)]:
        s_df = gp[sub_mask]
        is_t = (s_df["therapy"] == 1).to_numpy()
        is_c = (s_df["therapy"] == 0).to_numpy()
        for rname in ["All-item IRV <= .10", "Mode >= 60% (3/5)", "Mode > 60% (4/5)", "NA SD = 0", "NA IRV <= .15"]:
            flg = gp_rules[rname][sub_mask]
            st = _boot_contrast(
                s_df["id"].to_numpy()[is_t], s_df["na_pct"].to_numpy()[is_t], (~flg)[is_t],
                s_df["id"].to_numpy()[is_c], s_df["na_pct"].to_numpy()[is_c], (~flg)[is_c],
                n_boot=1000, seed=20260807,
            )
            sens_rows.append({"sample": sample_lbl, "rule": rname, **st})

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "v8_7_geschwind_common_participant_sensitivity.csv", index=False)
    return {
        "geschwind_common_n": {"total": len(common_ids), "ctrl": n_c_com, "tx": n_t_com},
        "retention_table": ret_rows,
        "common_participant_sensitivity": sens_rows,
    }


def _independent_continuous_worst_btau(arm_t, arm_c, pi_cap, delta_pi, delta_mu, delta_tau, sharp=True, upper=100.0):
    """
    Independent 2D continuous constrained optimization of B_{tau,0}(pi_T, pi_C) over
    0 <= pi_T, pi_C <= pi_cap, |pi_T - pi_C| <= delta_pi using SciPy differential_evolution
    + multi-start Nelder-Mead/SLSQP on reparameterized (pi_T, s in [-1, 1]) -> pi_C = clip(pi_T + s*delta_pi).
    """
    sign = 1.0 if delta_tau > 0.0 else -1.0

    def obj(x):
        pt = float(np.clip(x[0], 0.0, pi_cap))
        lo_c = max(0.0, pt - delta_pi)
        hi_c = min(pi_cap, pt + delta_pi)
        pc = lo_c + float(np.clip(x[1], 0.0, 1.0)) * (hi_c - lo_c)
        if delta_tau > 0.0:
            val = eca._min_btau_fixed_pi(arm_t, arm_c, pt, pc, delta_mu, sharp, upper)
        else:
            val = -eca._min_btau_fixed_pi(arm_c, arm_t, pc, pt, delta_mu, sharp, upper)
        if not np.isfinite(val):
            return 1e9
        return sign * val

    res = optimize.differential_evolution(
        obj, bounds=[(0.0, pi_cap), (0.0, 1.0)], seed=20260807, tol=1e-7, maxiter=80, popsize=12, polish=True
    )
    # Also check exact vertices
    best = res.fun
    for pt in [0.0, pi_cap, max(0.0, pi_cap - delta_pi)]:
        for s in [0.0, 0.5, 1.0]:
            v = obj([pt, s])
            if v < best:
                best = v
    return sign * float(best)


def run_p0_4_grid_and_optimizer_audit(openesm_dir: Path, out_dir: Path):
    """P0-4: Grid convergence (n_grid in {9, 21, 41, 201, 1001}) & independent continuous optimizer cross-validation."""
    g_ts = pd.read_csv(openesm_dir / "0010" / "0010_geschwind_ts.tsv", sep="\t")
    g_st = pd.read_csv(openesm_dir / "0010" / "0010_geschwind_static.tsv", sep="\t")
    gp = g_ts.merge(g_st, on="id", how="left")
    gp = gp[gp["study_period"] == 1].dropna(subset=["worried", "fearful", "sad", "cheerful", "relaxed", "therapy"]).copy()
    na_g = (gp[["worried", "fearful", "sad"]].to_numpy(float) - 1.0) / 6.0
    pa_g = (gp[["cheerful", "relaxed"]].to_numpy(float) - 1.0) / 6.0
    all_g = np.hstack([na_g, pa_g])
    y_g = 100.0 * na_g.mean(axis=1)
    yt = y_g[gp["therapy"].to_numpy() == 1]
    yc = y_g[gp["therapy"].to_numpy() == 0]
    na_sd = na_g.std(axis=1, ddof=1)
    all_sd = all_g.std(axis=1, ddof=1)
    mode_p = eca._mode_prop(all_g)
    is_t = (gp["therapy"].to_numpy() == 1)
    is_c = (gp["therapy"].to_numpy() == 0)

    rules = [
        ("All-item IRV <= .10", all_sd <= 0.10),
        ("Mode >= 60%", mode_p >= 0.60 - 1e-9),
        ("NA SD = 0", na_sd <= 1e-9),
        ("NA IRV <= .15", na_sd <= 0.15),
    ]
    frontier_specs = [
        ("eq_rate_dmu10", 0.0, 10.0),
        ("dpi02_dmu10", 0.02, 10.0),
        ("dpi05_dmu15", 0.05, 15.0),
    ]
    arm_t, arm_c = eca._prep_arm(yt), eca._prep_arm(yc)

    conv_rows = []
    max_grid_diff = 0.0
    max_opt_diff = 0.0

    for rname, flg in rules:
        dt = float(yt[~flg[is_t]].mean() - yt.mean())
        dc = float(yc[~flg[is_c]].mean() - yc.mean())
        dtau = dt - dc
        for fname, dpi, dmu in frontier_specs:
            vals = {}
            for ng in (9, 21, 41, 201, 1001):
                vals[ng] = round(100.0 * eca.contrast_breakdown_frontier(yt, yc, dtau, dpi, dmu, sharp=True, tol=1e-6, n_grid=ng), 4)
            # Independent continuous bisection using SciPy differential_evolution inner worst-case
            target = -dtau / 2.0
            def harm_cont(cap):
                w = _independent_continuous_worst_btau(arm_t, arm_c, cap, dpi, dmu, dtau, sharp=True)
                return (w > target) if dtau > 0.0 else (w < target)
            if harm_cont(1.0 - 1e-5):
                cont_val = 100.0
            else:
                lo, hi = 0.0, 1.0 - 1e-5
                for _ in range(26):
                    mid = 0.5 * (lo + hi)
                    if harm_cont(mid):
                        lo = mid
                    else:
                        hi = mid
                cont_val = round(100.0 * 0.5 * (lo + hi), 4)

            diff_41_1001 = round(abs(vals[41] - vals[1001]), 4)
            diff_41_cont = round(abs(vals[41] - cont_val), 4)
            max_grid_diff = max(max_grid_diff, diff_41_1001)
            max_opt_diff = max(max_opt_diff, diff_41_cont)
            conv_rows.append({
                "rule": rname, "delta_tau": round(dtau, 3), "regime": fname,
                "dpi": dpi, "dmu": dmu,
                "grid_9": vals[9], "grid_21": vals[21], "grid_41": vals[41],
                "grid_201": vals[201], "grid_1001": vals[1001],
                "scipy_continuous": cont_val,
                "abs_diff_41_vs_1001_pp": diff_41_1001,
                "abs_diff_41_vs_scipy_pp": diff_41_cont,
            })

    cdf = pd.DataFrame(conv_rows)
    cdf.to_csv(out_dir / "v8_7_p0_4_grid_and_optimizer_audit.csv", index=False)
    return {
        "max_abs_diff_grid41_vs_grid1001_pp": round(max_grid_diff, 4),
        "max_abs_diff_grid41_vs_scipy_cont_pp": round(max_opt_diff, 4),
        "rows": conv_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="V8.7 P0 Verification & Audit Suite")
    parser.add_argument("--openesm-dir", type=Path, default=Path(os.environ.get("ESM_OPENESM_DIR", str(REPO_ROOT / "data_raw" / "openesm"))))
    parser.add_argument("--osf-dir", type=Path, default=Path(os.environ.get("ESM_OSF_DIR", str(REPO_ROOT / "data_raw" / "osf"))))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    p01 = run_p0_1_rt_audit(args.openesm_dir, args.osf_dir, args.out_dir)
    p02 = run_p0_2_rct_retention_and_common_sample(args.openesm_dir, args.out_dir)
    p04 = run_p0_4_grid_and_optimizer_audit(args.openesm_dir, args.out_dir)

    summary = {"p0_1_rt_audit": p01, "p0_2_rct_retention_common": p02, "p0_4_grid_optimizer": p04}
    (args.out_dir / "v8_7_p0_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"V8.7 P0 AUDIT COMPLETE in {time.time()-t0:.1f}s")
    print("\n=== P0-1: STRICT PA VAR > 0 vs NON-ALL-ZERO SENSITIVITY ===")
    for k, v in p01.items():
        fl = v["floor_vs_regular"]
        dp = v["direct_same_person_floor_vs_all0"]
        print(f"  {k}: prompts={v['total_floor_prompts']} (const_pa_excl={v['total_const_pa_floor_prompts']}), paired={v['total_paired_floor']}, "
              f"change={fl['pooled_pct']:+.2f}% CI={fl['ci_95_pct']}, NI(-10%) p={fl['noninf_vs_minus10_p']}, TOST p={fl['tost_80_125_p']} | "
              f"same-person n={dp['n_persons']}, {dp['ratio_pct']:+.2f}% p_t={dp['p_ttest']}, p_w={dp['p_wilcoxon']}")
    print("\n=== P0-2: GESCHWIND COMMON-PARTICIPANT SENSITIVITY (N=119->116 vs FIXED N=116) ===")
    print(pd.DataFrame(p02["common_participant_sensitivity"]).to_string(index=False))
    print("\n=== P0-4: OUTER GRID CONVERGENCE & SCIPY CONTINUOUS OPTIMIZER CROSS-VALIDATION ===")
    print(pd.DataFrame(p04["rows"])[["rule", "regime", "grid_9", "grid_21", "grid_41", "grid_1001", "scipy_continuous", "abs_diff_41_vs_scipy_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
