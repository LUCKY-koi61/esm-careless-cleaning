#!/usr/bin/env python3
"""
V8.7 P1 Methodological Enhancements Suite:
  1. P1-1: Matched within-cohort increments for fixed-total-item K in {4, 5, 6, 8} across
           the mode-count threshold n_NA >= ceil(c*K) (direction concordance, median, IQR, Wilcoxon).
  2. P1-2: Mode threshold & comparison-operator 2D sensitivity experiment:
           - Part A: Geschwind 5-item battery (Mode >=50%, >=60%, >60%, >=70%, >=80%, =100%)
                     with unified arm-stratified participant-cluster bootstrap 95% CIs (B = 1,000).
           - Part B: Cross-cohort 12-dataset x fixed-K x 5-rule (Mode >=50%, >=60%, >60%, >=70%, >=80%)
                     2D sensitivity grid validating the general law n_NA >= m(c, K).
  3. P1-3: Full 36-regime (1,080 cohorts) Study 2 robustness audit adding direct co-activation
           constructs (MIN(PA, NA), c50, c67 -> 12/36 vs. 32/36 dissociation) + Monte Carlo SEs
           and 95% paired RMSE-difference CIs per regime.
  4. P1-4: Four Alternative Data-Generating Mechanisms (Alternative DGMs, 60 reps each)
           testing robustness beyond fixed |eta| + 1.4/+1.3 Gaussian rounding:
             (1) Random moderate mixed-emotion amplitudes (no upper-ceiling pile-up),
             (2) Markov time-persistent mixed-emotion states,
             (3) Non-equidistant ordinal probit/GRM response thresholds,
             (4) Fatigue- and state-dependent careless-responding probability.
  5. Temporal Adjacency Validation: Within-person adjacent-prompt (t-1, t+1 on same day)
           NA & PA trajectories surrounding floor-NA (PA var > 0) vs. all-item zero-SD prompts
           across openESM cohorts with explicit (day, beep) indexing (REML-HKSJ pooled).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import esm_careless_audit as eca
from run_v8_7_p0_audit import reml_hksj_meta, _boot_contrast


def load_12_rich_cohorts(openesm_dir: Path, osf_dir: Path):
    """Load all 12 multi-valence cohorts with >= 4 NA and >= 4 PA items (no external JSON dependency)."""
    specs_openesm = [
        ("0003", "Hawks", ["nervous", "afraid", "distressed", "scared", "upset", "depressed", "worried", "hopeless", "irritated"],
         ["enthusiastic", "excited", "alert", "determined", "inspired"], 1.0, 5.0, "Likert_5pt"),
        ("0006", "Rowland", ["angry", "anxious", "depressed", "sad"],
         ["happy", "excited", "relaxed", "satisfied"], 0.0, 100.0, "VAS"),
        ("0034", "Reeves", ["afraid", "angry", "guilty", "ashamed", "upset", "fatigued"],
         ["felt_enthusiastic", "happy", "content", "calm"], 0.0, 100.0, "VAS"),
        ("0044", "Mostajabi (S3)", ["ashamed", "nervous", "hostile", "sad", "angry"],
         ["happy", "proud", "content", "excited", "relaxed"], 0.0, 100.0, "VAS"),
        ("0045", "Kullar", ["angry", "irritated", "nervous", "sad", "stressed"],
         ["enthusiastic", "happy", "pleased", "relaxed"], 1.0, 7.0, "Likert_7pt"),
    ]
    out = []
    for did, auth, na_c, pa_c, lo, hi, stype in specs_openesm:
        ts = [p for p in (openesm_dir / did).glob("*_ts.tsv") if p.stat().st_size > 1000][0]
        df = pd.read_csv(ts, sep="\t", low_memory=False)
        out.append((did, auth, df, "id", na_c, pa_c, lo, hi, stype))

    d37 = pd.read_csv(osf_dir / "0037_fisher2019.csv")
    out.append(("0037", "Fisher", d37, "id",
                ["angry", "restless", "down", "bored", "stressed", "irritable", "nervous", "tired", "frustrated"],
                ["calm", "happy", "enthusiastic", "comfortable"], 0.0, 100.0, "VAS"))

    for did, auth, fn in [("0042", "Mostajabi (S1)", "0042_mostajabi_s1.csv"),
                          ("0043", "Mostajabi (S2)", "0043_mostajabi_s2.csv")]:
        d = pd.read_csv(osf_dir / fn, low_memory=False)
        out.append((did, auth, d, "participantID",
                    ["ashamed.now", "nervous.now", "hostile.now", "sad.now", "angry.now"],
                    ["happy.now", "proud.now", "confident.now", "excited.now", "relaxed.now"], 0.0, 100.0, "VAS"))

    import pyreadstat
    d58, _ = pyreadstat.read_sav(str(osf_dir / "0058_gainey.sav"))
    out.append(("0058", "Naragon-Gainey", d58, "ID",
                ["Irritable", "Upset", "AfraidAnx", "Sad"],
                ["Active", "Interested", "Excited", "Strong"], 1.0, 5.0, "Likert_5pt"))

    d62 = pd.read_csv(osf_dir / "0062_neubauer_esm.csv", low_memory=False)
    na62 = ["AF05_02", "AF05_03", "AF05_05", "AF05_07", "AF05_09"]
    pa62 = ["AF05_01", "AF05_04", "AF05_06", "AF05_08", "AF05_10"]
    for c in na62 + pa62:
        d62[c] = pd.to_numeric(d62[c], errors="coerce")
        d62.loc[(d62[c] < 1.0) | (d62[c] > 7.0), c] = np.nan
    out.append(("0062", "Neubauer", d62, "id", na62, pa62, 1.0, 7.0, "Likert_7pt"))

    d64 = pd.read_csv(osf_dir / "0064_wright_s3.csv", sep=";", low_memory=False)
    out.append(("0064", "Wright", d64, "UsrID",
                ["Afrd", "Ashmd", "Dstrsd", "Glty", "Hstl", "Irrble", "Jttry", "Nrvs", "Scrd", "Upst", "Frghtnd", "Angry", "Dsgstd", "Sad", "Blue", "Dwnhrtd", "Lnly"],
                ["Actv", "Alrt", "Attntv", "Dtrmnd", "Enthstc", "Exctd", "Insprd", "Intrstd", "Prd"], 3.0, 7.0, "Likert_5pt"))

    d70 = pd.read_csv(osf_dir / "0070_vanhalem_expl.dat", sep="\t", encoding="latin1", low_memory=False)
    out.append(("0070", "van Halem", d70, "id",
                ["Prikkelbaar", "Geirriteerd", "Verveeld", "Nerveus", "Verdrietig", "Boos", "Somber", "Onzeker", "Angstig", "Bezorgd", "Gestrest"],
                ["Pleasant", "Enthousiast", "Ontspannen", "Tevreden", "Energiek", "Kalm", "Vrolijk", "Gelukkig"], 0.0, 100.0, "VAS"))

    cleaned = []
    for did, auth, df, id_c, na_c, pa_c, lo, hi, stype in sorted(out, key=lambda x: x[0]):
        sub = df.copy()
        for c in na_c + pa_c:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub = sub.dropna(subset=na_c + pa_c).copy()
        ok = np.ones(len(sub), dtype=bool)
        for c in na_c + pa_c:
            ok &= (sub[c] >= lo - 1e-6) & (sub[c] <= hi + 1e-6)
        sub = sub[ok].copy()
        na01 = (sub[na_c].to_numpy(float) - lo) / (hi - lo)
        pa01 = (sub[pa_c].to_numpy(float) - lo) / (hi - lo)
        y_full = 100.0 * na01.mean(axis=1)
        cleaned.append({
            "id": did, "author": auth, "scale": stype,
            "n_p": int(sub[id_c].nunique()), "n_obs": int(len(sub)),
            "na01": na01, "pa01": pa01, "y_full": y_full, "ey0": float(y_full.mean()),
        })
    return cleaned


def run_p1_1_fixed_k_paired_increments(out_dir: Path):
    """P1-1: Within-cohort paired increments across the mode-count threshold from fixed-K cohort CSV."""
    df = pd.read_csv(out_dir / "v8_4_fixed_k_battery_by_cohort.csv")
    pairs = [
        (4, 2, 3, "2 -> 3 NA (K=4, ceil(.6*4)=3)"),
        (5, 2, 3, "2 -> 3 NA (K=5, ceil(.6*5)=3)"),
        (6, 3, 4, "3 -> 4 NA (K=6, ceil(.6*6)=4)"),
        (8, 4, 5, "4 -> 5 NA (K=8, ceil(.6*8)=5)"),
    ]
    rows = []
    for K, k_lo, k_hi, lbl in pairs:
        sub_lo = df[(df["K"] == K) & (df["k_na"] == k_lo)].set_index("id")
        sub_hi = df[(df["K"] == K) & (df["k_na"] == k_hi)].set_index("id")
        common = sorted(set(sub_lo.index) & set(sub_hi.index))
        d_na = sub_hi.loc[common, "m60_d_na"] - sub_lo.loc[common, "m60_d_na"]
        d_del = sub_hi.loc[common, "m60_del"] - sub_lo.loc[common, "m60_del"]
        d_min = sub_hi.loc[common, "m60_d_min"] - sub_lo.loc[common, "m60_d_min"]
        _, p_w = stats.wilcoxon(d_na, alternative="greater")
        rows.append({
            "K": K, "transition": lbl,
            "n_matched_cohorts": int(len(common)),
            "n_increased": int((d_na > 0).sum()),
            "pct_increased": round(100.0 * float((d_na > 0).mean()), 1),
            "med_pre_d_na": round(float(sub_lo.loc[common, "m60_d_na"].median()), 2),
            "med_post_d_na": round(float(sub_hi.loc[common, "m60_d_na"].median()), 2),
            "med_paired_inc_d_na": round(float(d_na.median()), 2),
            "iqr_paired_inc_d_na": [round(float(d_na.quantile(0.25)), 2), round(float(d_na.quantile(0.75)), 2)],
            "range_paired_inc_d_na": [round(float(d_na.min()), 2), round(float(d_na.max()), 2)],
            "med_paired_inc_del_pct": round(float(d_del.median()), 2),
            "iqr_paired_inc_del_pct": [round(float(d_del.quantile(0.25)), 2), round(float(d_del.quantile(0.75)), 2)],
            "med_paired_inc_d_min": round(float(d_min.median()), 2),
            "wilcoxon_p_greater": round(float(p_w), 5),
        })
    pd.DataFrame(rows).to_csv(out_dir / "v8_7_p1_1_fixed_k_paired_increments.csv", index=False)
    return rows


def run_p1_2_mode_threshold_2d(openesm_dir: Path, osf_dir: Path, out_dir: Path):
    """P1-2: Mode threshold & operator 2D sensitivity (Geschwind RCT + 12-cohort fixed-K matrix)."""
    # Part A: Geschwind 5-item (3 NA + 2 PA) operator & threshold sensitivity with unified bootstrap CIs
    g_ts = pd.read_csv(openesm_dir / "0010" / "0010_geschwind_ts.tsv", sep="\t")
    g_st = pd.read_csv(openesm_dir / "0010" / "0010_geschwind_static.tsv", sep="\t")
    gp = g_ts.merge(g_st, on="id", how="left")
    gp = gp[gp["study_period"] == 1].dropna(subset=["worried", "fearful", "sad", "cheerful", "relaxed", "therapy"]).copy()
    gp["id"] = gp["id"].astype(str)
    na_g = (gp[["worried", "fearful", "sad"]].to_numpy(float) - 1.0) / 6.0
    pa_g = (gp[["cheerful", "relaxed"]].to_numpy(float) - 1.0) / 6.0
    all_g = np.hstack([na_g, pa_g])
    y_g = 100.0 * na_g.mean(axis=1)
    mp = eca._mode_prop(all_g)
    is_t = (gp["therapy"] == 1).to_numpy()
    is_c = (gp["therapy"] == 0).to_numpy()

    g_rules = [
        ("Unscreened", 0, np.zeros(len(gp), dtype=bool)),
        ("Mode >= 50% (3/5)", 3, mp >= 0.50 - 1e-9),
        ("Mode >= 60% (3/5)", 3, mp >= 0.60 - 1e-9),
        ("Mode > 60% (4/5)", 4, mp > 0.60 + 1e-9),
        ("Mode >= 70% (4/5)", 4, mp >= 0.70 - 1e-9),
        ("Mode >= 80% (4/5)", 4, mp >= 0.80 - 1e-9),
        ("Mode = 100% (5/5)", 5, mp >= 1.00 - 1e-9),
    ]
    g_rows = []
    for rlbl, req_m, flg in g_rules:
        st = _boot_contrast(
            gp["id"].to_numpy()[is_t], y_g[is_t], (~flg)[is_t],
            gp["id"].to_numpy()[is_c], y_g[is_c], (~flg)[is_c],
            n_boot=1000, seed=20260807,
        )
        g_rows.append({
            "rule": rlbl, "req_matches_out_of_5": req_m,
            "n_na_ge_req": bool(3 >= req_m and req_m > 0),
            "del_tx_pct": round(100.0 * float(flg[is_t].mean()), 2),
            "del_ctrl_pct": round(100.0 * float(flg[is_c].mean()), 2),
            "n_tx_kept": int(gp.loc[is_t & (~flg), "id"].nunique()),
            "n_ctrl_kept": int(gp.loc[is_c & (~flg), "id"].nunique()),
            **st,
        })
    pd.DataFrame(g_rows).to_csv(out_dir / "v8_7_p1_2_geschwind_mode_operator.csv", index=False)

    # Part B: 2D Sensitivity Matrix across 12 rich cohorts x fixed K in {4, 5, 6, 8} x 5 mode rules
    clean = load_12_rich_cohorts(openesm_dir, osf_dir)
    mode_rules = [
        ("Mode >= 50%", lambda mp_arr, k: mp_arr >= 0.50 - 1e-9, lambda k: math.ceil(0.50 * k)),
        ("Mode >= 60%", lambda mp_arr, k: mp_arr >= 0.60 - 1e-9, lambda k: math.ceil(0.60 * k)),
        ("Mode > 60%",  lambda mp_arr, k: mp_arr > 0.60 + 1e-9,  lambda k: math.floor(0.60 * k) + 1),
        ("Mode >= 70%", lambda mp_arr, k: mp_arr >= 0.70 - 1e-9, lambda k: math.ceil(0.70 * k)),
        ("Mode >= 80%", lambda mp_arr, k: mp_arr >= 0.80 - 1e-9, lambda k: math.ceil(0.80 * k)),
    ]
    k_specs = [
        (4, [(2, 2), (3, 1), (4, 0)]),
        (5, [(2, 3), (3, 2), (4, 1)]),
        (6, [(2, 4), (3, 3), (4, 2)]),
        (8, [(3, 5), (4, 4), (5, 3)]),
    ]

    rng = np.random.default_rng(20260807)
    rows_2d = []
    for K, pairs in k_specs:
        for k_na, k_pa in pairs:
            for c in clean:
                if c["na01"].shape[1] < k_na or c["pa01"].shape[1] < k_pa:
                    continue
                tot = math.comb(c["na01"].shape[1], k_na) * (math.comb(c["pa01"].shape[1], k_pa) if k_pa > 0 else 1)
                if tot <= 40:
                    na_c = list(itertools.combinations(range(c["na01"].shape[1]), k_na))
                    pa_c = list(itertools.combinations(range(c["pa01"].shape[1]), k_pa)) if k_pa > 0 else [()]
                    combos = list(itertools.product(na_c, pa_c))
                else:
                    seen, combos = set(), []
                    while len(combos) < 40:
                        nix = tuple(sorted(rng.choice(c["na01"].shape[1], size=k_na, replace=False).tolist()))
                        pix = tuple(sorted(rng.choice(c["pa01"].shape[1], size=k_pa, replace=False).tolist())) if k_pa > 0 else ()
                        if (nix, pix) not in seen:
                            seen.add((nix, pix))
                            combos.append((nix, pix))

                # Evaluate all 5 mode rules simultaneously on the exact same draws
                rule_del = {rn: [] for rn, _, _ in mode_rules}
                rule_dna = {rn: [] for rn, _, _ in mode_rules}
                for nix, pix in combos:
                    arr = np.hstack([c["na01"][:, nix], c["pa01"][:, pix]]) if k_pa > 0 else c["na01"][:, nix]
                    ar = np.round(arr, 4)
                    eq = (ar[:, :, None] == ar[:, None, :]).sum(axis=2).max(axis=1)
                    mp_arr = eq / float(K)
                    for rn, fn, _ in mode_rules:
                        f = fn(mp_arr, K)
                        rule_del[rn].append(100.0 * float(f.mean()))
                        if (~f).sum() >= 5:
                            rule_dna[rn].append(float(c["y_full"][~f].mean() - c["ey0"]))
                for rn, _, m_fn in mode_rules:
                    req_m = m_fn(K)
                    rows_2d.append({
                        "K": K, "k_na": k_na, "k_pa": k_pa, "na_share_pct": round(100.0 * k_na / K, 1),
                        "rule": rn, "req_matches": req_m, "triggers_floor": bool(k_na >= req_m),
                        "id": c["id"], "author": c["author"],
                        "del_pct": round(float(np.mean(rule_del[rn])), 2),
                        "d_na": round(float(np.mean(rule_dna[rn])), 2) if rule_dna[rn] else np.nan,
                    })

    df2d = pd.DataFrame(rows_2d)
    agg2d = df2d.groupby(["K", "k_na", "k_pa", "na_share_pct", "rule", "req_matches", "triggers_floor"], sort=True).agg(
        n_cohorts=("id", "nunique"),
        med_del_pct=("del_pct", "median"),
        med_d_na=("d_na", "median"),
        iqr_d_na_lo=("d_na", lambda s: float(s.quantile(0.25))),
        iqr_d_na_hi=("d_na", lambda s: float(s.quantile(0.75))),
    ).reset_index()
    agg2d.to_csv(out_dir / "v8_7_p1_2_mode_2d_sensitivity_summary.csv", index=False)
    df2d.to_csv(out_dir / "v8_7_p1_2_mode_2d_sensitivity_by_cohort.csv", index=False)

    # Check overall separation by triggers_floor (n_NA >= m(c, K))
    trig_yes = agg2d[agg2d["triggers_floor"]]["med_d_na"]
    trig_no = agg2d[~agg2d["triggers_floor"]]["med_d_na"]
    return {
        "geschwind_operator_rows": g_rows,
        "matrix_2d_summary": agg2d.to_dict("records"),
        "law_validation": {
            "n_cells_trigger_true": int(len(trig_yes)),
            "med_d_na_when_trigger_true": round(float(trig_yes.median()), 2),
            "range_d_na_when_trigger_true": [round(float(trig_yes.min()), 2), round(float(trig_yes.max()), 2)],
            "n_cells_trigger_false": int(len(trig_no)),
            "med_d_na_when_trigger_false": round(float(trig_no.median()), 2),
            "range_d_na_when_trigger_false": [round(float(trig_no.min()), 2), round(float(trig_no.max()), 2)],
        },
    }


def _eval_estimands_fast(na, pa, keep, lo=1.0, hi=5.0):
    """Self-contained person-weighted estimands: Mean NA, r_wp(PA, NA), MIN(PA, NA), c50, c67."""
    rng_s = hi - lo
    na_p = np.where(keep, 100.0 * (na.mean(axis=-1) - lo) / rng_s, np.nan)
    pa_p = np.where(keep, 100.0 * (pa.mean(axis=-1) - lo) / rng_s, np.nan)
    N = na.shape[0]
    na_flat = na_p.reshape(N, -1)
    pa_flat = pa_p.reshape(N, -1)
    cnt = np.isfinite(na_flat).sum(axis=1)
    ok = cnt >= 4

    mean_na = float(np.nanmean(np.nanmean(na_flat[ok], axis=1)))
    min_pn = float(np.nanmean(np.nanmean(np.fmin(na_flat[ok], pa_flat[ok]), axis=1)))
    c50 = float(np.nanmean(np.nanmean(((na_flat[ok] >= 50.0) & (pa_flat[ok] >= 50.0)).astype(float) * 100.0 * np.where(np.isfinite(na_flat[ok]), 1.0, np.nan), axis=1)))
    c67 = float(np.nanmean(np.nanmean(((na_flat[ok] >= 200.0 / 3.0) & (pa_flat[ok] >= 200.0 / 3.0)).astype(float) * 100.0 * np.where(np.isfinite(na_flat[ok]), 1.0, np.nan), axis=1)))

    # Within-person r(PA, NA)
    r_vals = []
    for i in np.where(ok)[0]:
        m = np.isfinite(na_flat[i]) & np.isfinite(pa_flat[i])
        vn, vp = na_flat[i, m], pa_flat[i, m]
        if len(vn) >= 4 and vn.std() > 1e-9 and vp.std() > 1e-9:
            r_vals.append(float(np.corrcoef(vn, vp)[0, 1]))
    r_wp = float(np.mean(r_vals)) if r_vals else np.nan
    return {"mean_na": mean_na, "r_wp": r_wp, "min_pana": min_pn, "c50": c50, "c67": c67}


def _paired_rmse_diff_ci(err_screened: np.ndarray, err_none: np.ndarray):
    """Delta-method / replicate-level paired bootstrap CI for RMSE(screened) - RMSE(none) and ratio."""
    r_s = float(np.sqrt(np.mean(err_screened ** 2)))
    r_0 = float(np.sqrt(np.mean(err_none ** 2)))
    diff = r_s - r_0
    ratio = r_s / max(r_0, 1e-12)
    # Replicate-level bootstrap (B=2000) for MC SE and 95% paired CI
    rng = np.random.default_rng(20260807)
    n = len(err_screened)
    idx = rng.integers(0, n, size=(2000, n))
    rs_b = np.sqrt(np.mean(err_screened[idx] ** 2, axis=1))
    r0_b = np.sqrt(np.mean(err_none[idx] ** 2, axis=1))
    diff_b = rs_b - r0_b
    rat_b = rs_b / np.maximum(r0_b, 1e-12)
    return {
        "rmse_none": round(r_0, 4),
        "rmse_scr": round(r_s, 4),
        "ratio": round(ratio, 3),
        "ratio_ci95": [round(float(np.quantile(rat_b, 0.025)), 3), round(float(np.quantile(rat_b, 0.975)), 3)],
        "diff": round(diff, 4),
        "diff_mc_se": round(float(np.std(diff_b, ddof=1)), 4),
        "diff_ci95": [round(float(np.quantile(diff_b, 0.025)), 4), round(float(np.quantile(diff_b, 0.975)), 4)],
    }


def _inject_cr(rng, clean_na, clean_pa, cr_profile="mixed5", cr_rate=0.10, lo=1.0, hi=5.0, state_dep_p=None):
    N, D, B, j_na = clean_na.shape
    j_pa = clean_pa.shape[-1]
    rng_s = hi - lo
    mid = (lo + hi) / 2.0
    obs_na, obs_pa = clean_na.copy(), clean_pa.copy()
    if state_dep_p is None:
        prop = np.clip(rng.beta(0.8, 0.8 * (1.0 - cr_rate) / cr_rate, size=N), 0.0, 0.75)
        p_mat = np.clip(prop[:, None, None] * (cr_rate / max(prop.mean(), 1e-6)), 0.0, 0.90)
    else:
        p_mat = state_dep_p
    is_cr = rng.random((N, D, B)) < p_mat
    u = rng.random((N, D, B))
    cuts = {
        "mixed5": (0.15, 0.30, 0.50, 0.70),
        "straight_dom": (0.40, 0.60, 0.85, 0.85),
        "random_dom": (0.15, 0.15, 0.30, 0.30),
    }[cr_profile]
    m1 = is_cr & (u < cuts[0])
    if m1.any():
        c = rng.integers(int(lo + 0.25 * rng_s), int(lo + 0.75 * rng_s) + 1, size=m1.sum())[:, None]
        obs_na[m1], obs_pa[m1] = c, c
    m2 = is_cr & (u >= cuts[0]) & (u < cuts[1])
    if m2.any():
        c = np.where(rng.random(m2.sum()) < 0.5, lo, hi)[:, None]
        obs_na[m2], obs_pa[m2] = c, c
    m3 = is_cr & (u >= cuts[1]) & (u < cuts[2])
    if m3.any():
        c = rng.integers(int(lo + 0.25 * rng_s), int(lo + 0.75 * rng_s) + 1, size=m3.sum())[:, None]
        na_p = np.repeat(c, j_na, axis=1).astype(float)
        pa_p = np.repeat(c, j_pa, axis=1).astype(float)
        pa_p[:, -1] = np.clip(pa_p[:, -1] + rng.choice([-1.0, 1.0], size=m3.sum()), lo, hi)
        obs_na[m3], obs_pa[m3] = na_p, pa_p
    m4 = is_cr & (u >= cuts[2]) & (u < cuts[3])
    if m4.any():
        obs_na[m4] = np.clip(np.rint(mid + rng.normal(0, 0.12 * rng_s, size=(m4.sum(), j_na))), lo, hi)
        obs_pa[m4] = np.clip(np.rint(mid + rng.normal(0, 0.12 * rng_s, size=(m4.sum(), j_pa))), lo, hi)
    m5 = is_cr & (u >= cuts[3])
    if m5.any():
        obs_na[m5] = rng.integers(int(lo), int(hi) + 1, size=(m5.sum(), j_na))
        obs_pa[m5] = rng.integers(int(lo), int(hi) + 1, size=(m5.sum(), j_pa))
    return obs_na, obs_pa


def run_p1_3_and_p1_4_simulations(out_dir: Path):
    """P1-3 (36-regime c67 vs r_wp + MC SE/CI) and P1-4 (4 Alternative DGMs, 60 reps each)."""
    # First analyze existing 36-regime CSV for exact c67 breakdown AND recompute MC SEs on all 36 regimes
    p_mix_grid = [0.05, 0.10, 0.20, 0.30]
    rho_grid = [-0.20, -0.50, -0.80]
    cr_profiles = ["mixed5", "straight_dom", "random_dom"]
    reps = 30

    rows_36 = []
    for c_idx, cr_p in enumerate(cr_profiles):
        for r_idx, rho in enumerate(rho_grid):
            for m_idx, pmx in enumerate(p_mix_grid):
                errs_none = {k: [] for k in ("mean_na", "r_wp", "min_pana", "c50", "c67")}
                errs_irv = {k: [] for k in ("mean_na", "r_wp", "min_pana", "c50", "c67")}
                errs_sd0 = {k: [] for k in ("mean_na", "r_wp", "min_pana", "c50", "c67")}
                errs_uni = {k: [] for k in ("mean_na", "r_wp", "min_pana", "c50", "c67")}
                for rep in range(reps):
                    rng = np.random.default_rng(np.random.SeedSequence([20260804, c_idx, r_idx, m_idx, rep]))
                    N, D, B, j_na, j_pa = 200, 10, 5, 4, 4
                    trait = rng.standard_normal(N)
                    phi = np.clip(0.35 + 0.12 * rng.standard_normal(N), 0.05, 0.75)
                    mu_na = -1.35 + 0.85 * trait
                    mu_pa = 0.65 - 0.60 * trait
                    eta_na = np.zeros((N, D, B))
                    eta_pa = np.zeros((N, D, B))
                    z1 = rng.standard_normal((N, D, B))
                    z2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * rng.standard_normal((N, D, B))
                    eta_na[:, :, 0], eta_pa[:, :, 0] = z1[:, :, 0], z2[:, :, 0]
                    innov = np.sqrt(1.0 - phi ** 2)[:, None]
                    for b in range(1, B):
                        eta_na[:, :, b] = phi[:, None] * eta_na[:, :, b - 1] + innov * z1[:, :, b]
                        eta_pa[:, :, b] = phi[:, None] * eta_pa[:, :, b - 1] + innov * z2[:, :, b]
                    is_mix = rng.random((N, D, B)) < pmx
                    eta_na = np.where(is_mix, np.abs(eta_na) + 1.4, eta_na)
                    eta_pa = np.where(is_mix, np.abs(eta_pa) + 1.3, eta_pa)
                    step = 4.0 / 4.2
                    lat_na = (3.0 + step * (mu_na[:, None, None] + 0.85 * eta_na))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_na))
                    lat_pa = (3.0 + step * (mu_pa[:, None, None] + 0.85 * eta_pa))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_pa))
                    c_na = np.clip(np.rint(lat_na), 1.0, 5.0)
                    c_pa = np.clip(np.rint(lat_pa), 1.0, 5.0)
                    o_na, o_pa = _inject_cr(rng, c_na, c_pa, cr_p, 0.10, 1.0, 5.0)
                    fk = np.ones((N, D, B), dtype=bool)
                    tr = _eval_estimands_fast(c_na, c_pa, fk)
                    all01 = np.concatenate([(o_na - 1.0) / 4.0, (o_pa - 1.0) / 4.0], axis=-1)
                    asd = all01.std(axis=-1, ddof=1)
                    nsd = ((o_na - 1.0) / 4.0).std(axis=-1, ddof=1)
                    for store, mk in [(errs_none, fk), (errs_irv, ~(asd <= 0.10)), (errs_sd0, ~(asd <= 1e-9)), (errs_uni, ~(nsd <= 1e-9))]:
                        ev = _eval_estimands_fast(o_na, o_pa, mk)
                        for k in store:
                            store[k].append(ev[k] - tr[k])

                st_mean = _paired_rmse_diff_ci(np.array(errs_irv["mean_na"]), np.array(errs_none["mean_na"]))
                st_rwp = _paired_rmse_diff_ci(np.array(errs_irv["r_wp"]), np.array(errs_none["r_wp"]))
                st_min = _paired_rmse_diff_ci(np.array(errs_irv["min_pana"]), np.array(errs_none["min_pana"]))
                st_c67 = _paired_rmse_diff_ci(np.array(errs_irv["c67"]), np.array(errs_none["c67"]))
                st_sd0_m = _paired_rmse_diff_ci(np.array(errs_sd0["mean_na"]), np.array(errs_none["mean_na"]))
                st_sd0_r = _paired_rmse_diff_ci(np.array(errs_sd0["r_wp"]), np.array(errs_none["r_wp"]))
                st_uni_min = _paired_rmse_diff_ci(np.array(errs_uni["min_pana"]), np.array(errs_none["min_pana"]))
                st_uni_r = _paired_rmse_diff_ci(np.array(errs_uni["r_wp"]), np.array(errs_none["r_wp"]))
                rows_36.append({
                    "cr_profile": cr_p, "rho_pn": rho, "p_mix": pmx,
                    "irv_mean_ratio": st_mean["ratio"], "irv_mean_diff_ci_lo": st_mean["diff_ci95"][0], "irv_mean_diff_ci_hi": st_mean["diff_ci95"][1],
                    "irv_rwp_ratio": st_rwp["ratio"], "irv_rwp_diff_ci_lo": st_rwp["diff_ci95"][0], "irv_rwp_diff_ci_hi": st_rwp["diff_ci95"][1],
                    "irv_min_ratio": st_min["ratio"],
                    "irv_c67_ratio": st_c67["ratio"], "irv_c67_diff_ci_lo": st_c67["diff_ci95"][0], "irv_c67_diff_ci_hi": st_c67["diff_ci95"][1],
                    "irv_opposing_rwp": bool(st_mean["ratio"] < 1.0 and st_rwp["ratio"] > 1.0),
                    "irv_opposing_rwp_sig": bool(st_mean["diff_ci95"][1] < 0.0 and st_rwp["diff_ci95"][0] > 0.0),
                    "irv_worsens_c67": bool(st_c67["ratio"] > 1.0),
                    "sd0_opposing_rwp": bool(st_sd0_m["ratio"] < 1.0 and st_sd0_r["ratio"] > 1.0),
                    "uni_mirror_opposing": bool(st_uni_min["ratio"] > 1.0 and st_uni_r["ratio"] < 1.0),
                })

    df36 = pd.DataFrame(rows_36)
    df36.to_csv(out_dir / "v8_7_p1_3_sim_robustness_36_with_mc_ci.csv", index=False)

    # P1-4: 4 Alternative DGMs (60 reps each, N=200, D=10, B=5, 4 NA + 4 PA, 10% CR, p_mix=0.20)
    alt_dgms = [
        ("Alt1_RandomModerateMix", "Random continuous mixed-emotion intensity N(0.85, 0.45^2) without fixed +1.4/+1.3 pile-up"),
        ("Alt2_MarkovPersistentMix", "Time-persistent mixed states (Markov persistence P(mix_t|mix_{t-1})=0.50, marginal ~20%)"),
        ("Alt3_OrdinalProbitThresholds", "Non-equidistant ordinal probit/GRM measurement thresholds ([-1.5, -0.4, 0.5, 1.4])"),
        ("Alt4_FatigueStateDepCR", "Fatigue- and NA-state-dependent careless responding (higher CR late in study & at low/high states)"),
    ]
    alt_rows = []
    reps_alt = 60
    for d_idx, (dname, ddesc) in enumerate(alt_dgms):
        errs = {m: {k: [] for k in ("mean_na", "r_wp", "min_pana", "c50", "c67")} for m in ("none", "irv10", "sd0", "uni_na0")}
        fpr_mix_irv = []
        for rep in range(reps_alt):
            rng = np.random.default_rng(np.random.SeedSequence([20260807, 900 + d_idx, rep]))
            N, D, B, j_na, j_pa = 200, 10, 5, 4, 4
            trait = rng.standard_normal(N)
            phi = np.clip(0.35 + 0.12 * rng.standard_normal(N), 0.05, 0.75)
            mu_na = -1.35 + 0.85 * trait
            mu_pa = 0.65 - 0.60 * trait
            rho = -0.50
            eta_na = np.zeros((N, D, B))
            eta_pa = np.zeros((N, D, B))
            z1 = rng.standard_normal((N, D, B))
            z2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * rng.standard_normal((N, D, B))
            eta_na[:, :, 0], eta_pa[:, :, 0] = z1[:, :, 0], z2[:, :, 0]
            innov = np.sqrt(1.0 - phi ** 2)[:, None]
            for b in range(1, B):
                eta_na[:, :, b] = phi[:, None] * eta_na[:, :, b - 1] + innov * z1[:, :, b]
                eta_pa[:, :, b] = phi[:, None] * eta_pa[:, :, b - 1] + innov * z2[:, :, b]

            if dname == "Alt2_MarkovPersistentMix":
                # Two-state Markov chain across prompts within day: p11 = 0.50, p01 = 0.125 -> stationary p_mix = 0.20
                is_mix = np.zeros((N, D, B), dtype=bool)
                is_mix[:, :, 0] = rng.random((N, D)) < 0.20
                for b in range(1, B):
                    p_tr = np.where(is_mix[:, :, b - 1], 0.50, 0.125)
                    is_mix[:, :, b] = rng.random((N, D)) < p_tr
            else:
                is_mix = rng.random((N, D, B)) < 0.20

            if dname == "Alt1_RandomModerateMix":
                amp_na = np.clip(rng.normal(0.95, 0.45, size=(N, D, B)), 0.15, 2.2)
                amp_pa = np.clip(rng.normal(0.85, 0.45, size=(N, D, B)), 0.15, 2.2)
                eta_na = np.where(is_mix, 0.5 * np.abs(eta_na) + amp_na, eta_na)
                eta_pa = np.where(is_mix, 0.5 * np.abs(eta_pa) + amp_pa, eta_pa)
            else:
                eta_na = np.where(is_mix, np.abs(eta_na) + 1.4, eta_na)
                eta_pa = np.where(is_mix, np.abs(eta_pa) + 1.3, eta_pa)

            if dname == "Alt3_OrdinalProbitThresholds":
                # Latent item responses -> non-equidistant ordinal probit thresholds -> 1..5
                lat_na = (mu_na[:, None, None] + 0.85 * eta_na)[:, :, :, None] + 0.45 * rng.standard_normal((N, D, B, j_na))
                lat_pa = (mu_pa[:, None, None] + 0.85 * eta_pa)[:, :, :, None] + 0.45 * rng.standard_normal((N, D, B, j_pa))
                cuts_ord = np.array([-1.35, -0.35, 0.55, 1.45])
                c_na = (np.digitize(lat_na, cuts_ord) + 1).astype(float)
                c_pa = (np.digitize(lat_pa, cuts_ord) + 1).astype(float)
            else:
                step = 4.0 / 4.2
                lat_na = (3.0 + step * (mu_na[:, None, None] + 0.85 * eta_na))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_na))
                lat_pa = (3.0 + step * (mu_pa[:, None, None] + 0.85 * eta_pa))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_pa))
                c_na = np.clip(np.rint(lat_na), 1.0, 5.0)
                c_pa = np.clip(np.rint(lat_pa), 1.0, 5.0)

            state_p = None
            if dname == "Alt4_FatigueStateDepCR":
                # CR increases with study day (fatigue) and slightly with high latent NA (burden)
                day_grid = np.linspace(-1.0, 1.0, D)[None, :, None]
                na_z = np.clip((eta_na - eta_na.mean()) / (eta_na.std() + 1e-6), -2.5, 2.5)
                lin = -2.35 + 0.55 * day_grid + 0.35 * na_z
                raw_p = 1.0 / (1.0 + np.exp(-lin))
                state_p = np.clip(raw_p * (0.10 / max(raw_p.mean(), 1e-6)), 0.01, 0.65)

            o_na, o_pa = _inject_cr(rng, c_na, c_pa, "mixed5", 0.10, 1.0, 5.0, state_dep_p=state_p)
            fk = np.ones((N, D, B), dtype=bool)
            tr = _eval_estimands_fast(c_na, c_pa, fk)
            all01 = np.concatenate([(o_na - 1.0) / 4.0, (o_pa - 1.0) / 4.0], axis=-1)
            asd = all01.std(axis=-1, ddof=1)
            nsd = ((o_na - 1.0) / 4.0).std(axis=-1, ddof=1)
            fpr_mix_irv.append(float((asd <= 0.10)[is_mix].mean()) * 100.0)
            for m, mk in [("none", fk), ("irv10", ~(asd <= 0.10)), ("sd0", ~(asd <= 1e-9)), ("uni_na0", ~(nsd <= 1e-9))]:
                ev = _eval_estimands_fast(o_na, o_pa, mk)
                for k in errs[m]:
                    errs[m][k].append(ev[k] - tr[k])

        for rule_k, rule_lbl in [("irv10", "All-item IRV <= .10"), ("sd0", "All-item SD = 0"), ("uni_na0", "Unipolar NA SD = 0")]:
            st_m = _paired_rmse_diff_ci(np.array(errs[rule_k]["mean_na"]), np.array(errs["none"]["mean_na"]))
            st_r = _paired_rmse_diff_ci(np.array(errs[rule_k]["r_wp"]), np.array(errs["none"]["r_wp"]))
            st_mn = _paired_rmse_diff_ci(np.array(errs[rule_k]["min_pana"]), np.array(errs["none"]["min_pana"]))
            st_c6 = _paired_rmse_diff_ci(np.array(errs[rule_k]["c67"]), np.array(errs["none"]["c67"]))
            alt_rows.append({
                "dgm": dname, "description": ddesc, "rule": rule_lbl, "reps": reps_alt,
                "irv_fpr_on_mixed_pct": round(float(np.mean(fpr_mix_irv)), 1) if rule_k == "irv10" else np.nan,
                "mean_na_none": st_m["rmse_none"], "mean_na_scr": st_m["rmse_scr"],
                "mean_na_ratio": st_m["ratio"], "mean_na_diff_ci95": st_m["diff_ci95"],
                "r_wp_none": st_r["rmse_none"], "r_wp_scr": st_r["rmse_scr"],
                "r_wp_ratio": st_r["ratio"], "r_wp_diff_ci95": st_r["diff_ci95"],
                "min_pana_none": st_mn["rmse_none"], "min_pana_scr": st_mn["rmse_scr"],
                "min_pana_ratio": st_mn["ratio"], "min_pana_diff_ci95": st_mn["diff_ci95"],
                "c67_none": st_c6["rmse_none"], "c67_scr": st_c6["rmse_scr"],
                "c67_ratio": st_c6["ratio"], "c67_diff_ci95": st_c6["diff_ci95"],
            })

    df_alt = pd.DataFrame(alt_rows)
    df_alt.to_csv(out_dir / "v8_7_p1_4_alternative_dgms.csv", index=False)

    # Summarize c67 by p_mix
    c67_by_pmix = df36.groupby("p_mix").agg(
        n_regimes=("irv_worsens_c67", "count"),
        n_c67_worsened=("irv_worsens_c67", "sum"),
        med_c67_ratio=("irv_c67_ratio", "median"),
        n_rwp_opposing=("irv_opposing_rwp", "sum"),
        med_rwp_ratio=("irv_rwp_ratio", "median"),
    ).reset_index().to_dict("records")

    return {
        "n_irv_opposing_rwp": int(df36["irv_opposing_rwp"].sum()),
        "n_irv_opposing_rwp_mc_sig": int(df36["irv_opposing_rwp_sig"].sum()),
        "n_irv_worsens_c67": int(df36["irv_worsens_c67"].sum()),
        "c67_by_pmix": c67_by_pmix,
        "alt_dgms_irv10": [r for r in alt_rows if r["rule"] == "All-item IRV <= .10"],
    }


def run_temporal_adjacency_validation(openesm_dir: Path, osf_dir: Path, out_dir: Path):
    """
    Temporal Adjacency Validation across openESM cohorts with explicit (day, beep) indexing:
    Tests whether prompts immediately adjacent (beep t-1 or t+1 on the SAME day) to a strict
    floor-NA prompt (PA variance > 0) exhibit lower NA and higher PA than the same respondent's
    non-adjacent regular prompts — BOTH including all adjacent prompts AND strictly restricting
    to non-floor adjacent prompts (eliminating mechanical carry-over of consecutive floor states).
    """
    specs = [
        ("0003", "Hawks", openesm_dir / "0003", "id", "day", "beep",
         ["nervous", "afraid", "distressed", "scared", "upset", "depressed", "worried", "hopeless", "irritated"],
         ["enthusiastic", "excited", "alert", "determined", "inspired"], 1.0, 5.0),
        ("0006", "Rowland", openesm_dir / "0006", "id", "day", "beep",
         ["angry", "anxious", "depressed", "sad"], ["happy", "excited", "relaxed", "satisfied"], 0.0, 100.0),
        ("0010", "Geschwind", openesm_dir / "0010", "id", "day", "beep",
         ["worried", "fearful", "sad"], ["cheerful", "relaxed"], 1.0, 7.0),
        ("0011", "Kuppens", openesm_dir / "0011", "id", "day", "beep",
         ["angry", "depressed", "sad", "anxious"], ["relaxed", "happy"], 1.0, 100.0),
        ("0014", "Habets", openesm_dir / "0014", "id", "day", "beep",
         ["down", "frightened", "tense", "tired"], ["well", "cheerful", "relaxed"], 1.0, 7.0),
        ("0033", "Fisher", openesm_dir / "0033", "id", "day", "beep",
         ["irritable", "restless", "worried", "guilty", "afraid", "angry", "hopeless", "down"],
         ["energetic", "enthusiastic", "content"], 0.0, 100.0),
        ("0034", "Reeves", openesm_dir / "0034", "id", "day", "beep",
         ["afraid", "angry", "guilty", "ashamed", "upset", "fatigued"],
         ["felt_enthusiastic", "happy", "content", "calm"], 0.0, 100.0),
        ("0035", "Soyster", openesm_dir / "0035", "id", "day", "beep",
         ["stressed", "depressed", "angry"], ["comfortable", "calm", "enthusiastic", "happy"], 0.0, 100.0),
        ("0044", "Mostajabi (S3)", openesm_dir / "0044", "id", "day", "beep",
         ["ashamed", "nervous", "hostile", "sad", "angry"], ["happy", "proud", "content", "excited", "relaxed"], 0.0, 100.0),
        ("0045", "Kullar", openesm_dir / "0045", "id", "day", "beep",
         ["angry", "irritated", "nervous", "sad", "stressed"], ["enthusiastic", "happy", "pleased", "relaxed"], 1.0, 7.0),
        ("0053", "Stevens", openesm_dir / "0053", "id", "day", "beep",
         ["anxious", "guilty", "depressed"], ["confident", "happy", "inspired"], 0.0, 100.0),
        ("0059", "Blanke", openesm_dir / "0059", "id", "day", "beep",
         ["downhearted", "distressed", "nervous"], ["happy", "content", "relaxed"], 0.0, 6.0),
    ]

    # Also add OSF cohorts with explicit same-day (day, beep) indexing: 0062 Neubauer & 0063 van Woerkom
    osf_adj_specs = [
        ("0062", "Neubauer", osf_dir / "0062_neubauer_esm.csv", "id", "day0", "beep",
         ["AF05_02", "AF05_03", "AF05_05", "AF05_07", "AF05_09"],
         ["AF05_01", "AF05_04", "AF05_06", "AF05_08", "AF05_10"], 1.0, 7.0),
        ("0063", "van Woerkom", osf_dir / "0063_vanwoerkom.csv", "id", "day.nr", "beep.nr",
         ["na.1", "na.2", "na.3"], ["pa.1", "pa.2", "pa.3"], 1.0, 7.0),
    ]

    rows = []
    all_adj_sources = []
    for did, auth, ddir, id_c, day_c, beep_c, na_c, pa_c, lo, hi in specs:
        ts = [p for p in ddir.glob("*_ts.tsv") if p.stat().st_size > 1000][0]
        all_adj_sources.append((did, auth, pd.read_csv(ts, sep="\t", low_memory=False), id_c, day_c, beep_c, na_c, pa_c, lo, hi))
    for did, auth, fpath, id_c, day_c, beep_c, na_c, pa_c, lo, hi in osf_adj_specs:
        df_o = pd.read_csv(fpath, low_memory=False)
        if did == "0062":
            for c in na_c + pa_c:
                df_o[c] = pd.to_numeric(df_o[c], errors="coerce")
                df_o.loc[(df_o[c] < 1.0) | (df_o[c] > 7.0), c] = np.nan
        all_adj_sources.append((did, auth, df_o, id_c, day_c, beep_c, na_c, pa_c, lo, hi))

    for did, auth, df, id_c, day_c, beep_c, na_c, pa_c, lo, hi in all_adj_sources:
        for c in na_c + pa_c + [day_c, beep_c]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        sub = df.dropna(subset=[id_c, day_c, beep_c] + na_c + pa_c).copy()
        ok = np.ones(len(sub), dtype=bool)
        for c in na_c + pa_c:
            ok &= (sub[c] >= lo - 1e-6) & (sub[c] <= hi + 1e-6)
        sub = sub[ok].copy()
        sub[id_c] = sub[id_c].astype(str)
        sub = sub.sort_values([id_c, day_c, beep_c]).reset_index(drop=True)

        na01 = (sub[na_c].to_numpy(float) - lo) / (hi - lo)
        pa01 = (sub[pa_c].to_numpy(float) - lo) / (hi - lo)
        all01 = np.hstack([na01, pa01])
        sub["na_pct"] = 100.0 * na01.mean(axis=1)
        sub["pa_pct"] = 100.0 * pa01.mean(axis=1)
        na_sd = na01.std(axis=1, ddof=1)
        pa_sd = pa01.std(axis=1, ddof=1)
        all_sd = all01.std(axis=1, ddof=1)

        is_floor_strict = (na_sd <= 1e-9) & (sub["na_pct"].to_numpy() <= 1e-6) & (pa_sd > 1e-9)
        is_all0 = all_sd <= 1e-9
        sub["is_fl"] = is_floor_strict
        sub["is_a0"] = is_all0

        # Same-person, same-day immediate predecessor/successor (|beep_t - beep_{t+-1}| == 1)
        same_id_prev = sub[id_c] == sub[id_c].shift(1)
        same_day_prev = sub[day_c] == sub[day_c].shift(1)
        adj_prev = same_id_prev & same_day_prev & ((sub[beep_c] - sub[beep_c].shift(1)) == 1)

        same_id_next = sub[id_c] == sub[id_c].shift(-1)
        same_day_next = sub[day_c] == sub[day_c].shift(-1)
        adj_next = same_id_next & same_day_next & ((sub[beep_c].shift(-1) - sub[beep_c]) == 1)

        adj_to_fl = (adj_prev & sub["is_fl"].shift(1).fillna(False)) | (adj_next & sub["is_fl"].shift(-1).fillna(False))
        # Strict non-floor neighbors: prompts adjacent to floor-NA that are NOT themselves floor-NA or all0
        strict_nbr = adj_to_fl & (~sub["is_fl"]) & (~sub["is_a0"])
        non_adj_reg = (~adj_to_fl) & (~sub["is_fl"]) & (~sub["is_a0"])

        sub["cat"] = np.where(strict_nbr, "adj_nonfloor", np.where(non_adj_reg, "nonadj_reg", "other"))
        pm_na = sub[sub["cat"].isin(["adj_nonfloor", "nonadj_reg"])].groupby([id_c, "cat"])["na_pct"].mean().unstack()
        pm_pa = sub[sub["cat"].isin(["adj_nonfloor", "nonadj_reg"])].groupby([id_c, "cat"])["pa_pct"].mean().unstack()

        if "adj_nonfloor" in pm_na.columns and "nonadj_reg" in pm_na.columns:
            pr_na = pm_na[["adj_nonfloor", "nonadj_reg"]].dropna()
            pr_pa = pm_pa[["adj_nonfloor", "nonadj_reg"]].dropna()
            if len(pr_na) >= 5:
                dna = pr_na["adj_nonfloor"] - pr_na["nonadj_reg"]
                dpa = pr_pa["adj_nonfloor"] - pr_pa["nonadj_reg"]
                rows.append({
                    "id": did, "author": auth, "n_paired": int(len(pr_na)),
                    "n_adj_prompts": int(strict_nbr.sum()),
                    "wp_adj_na_diff_pp": round(float(dna.mean()), 2),
                    "wp_adj_na_se": round(float(dna.std(ddof=1) / np.sqrt(len(dna))), 2),
                    "wp_adj_pa_diff_pp": round(float(dpa.mean()), 2),
                    "wp_adj_pa_se": round(float(dpa.std(ddof=1) / np.sqrt(len(dpa))), 2),
                })

    tdf = pd.DataFrame(rows)
    tdf.to_csv(out_dir / "v8_7_temporal_adjacency_12.csv", index=False)
    na_meta = reml_hksj_meta(tdf["wp_adj_na_diff_pp"], tdf["wp_adj_na_se"])
    pa_meta = reml_hksj_meta(tdf["wp_adj_pa_diff_pp"], tdf["wp_adj_pa_se"])
    return {
        "n_cohorts": int(len(tdf)),
        "total_paired_participants": int(tdf["n_paired"].sum()),
        "total_strict_adjacent_prompts": int(tdf["n_adj_prompts"].sum()),
        "adj_na_reml_hksj": na_meta,
        "adj_pa_reml_hksj": pa_meta,
        "cohorts": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="V8.7 P1 Methodological Enhancements Suite")
    parser.add_argument("--openesm-dir", type=Path, default=Path(os.environ.get("ESM_OPENESM_DIR", str(REPO_ROOT / "data_raw" / "openesm"))))
    parser.add_argument("--osf-dir", type=Path, default=Path(os.environ.get("ESM_OSF_DIR", str(REPO_ROOT / "data_raw" / "osf"))))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    p11 = run_p1_1_fixed_k_paired_increments(args.out_dir)
    p12 = run_p1_2_mode_threshold_2d(args.openesm_dir, args.osf_dir, args.out_dir)
    p13_14 = run_p1_3_and_p1_4_simulations(args.out_dir)
    temp_adj = run_temporal_adjacency_validation(args.openesm_dir, args.osf_dir, args.out_dir)

    summary = {
        "p1_1_fixed_k_paired": p11,
        "p1_2_mode_threshold_2d": p12,
        "p1_3_and_p1_4_sims": p13_14,
        "temporal_adjacency": temp_adj,
    }
    (args.out_dir / "v8_7_p1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"V8.7 P1 ENHANCEMENTS COMPLETE in {time.time()-t0:.1f}s")
    print("\n=== P1-1: MATCHED WITHIN-COHORT INCREMENTS (FIXED K) ===")
    print(pd.DataFrame(p11)[["K", "transition", "n_matched_cohorts", "n_increased", "med_paired_inc_d_na", "iqr_paired_inc_d_na", "wilcoxon_p_greater"]].to_string(index=False))
    print("\n=== P1-2A: GESCHWIND MODE OPERATOR & THRESHOLD SENSITIVITY (UNIFIED BOOTSTRAP 95% CI) ===")
    print(pd.DataFrame(p12["geschwind_operator_rows"])[["rule", "del_tx_pct", "del_ctrl_pct", "tau1_prompt", "delta_tau_prompt", "delta_tau_prompt_ci95", "delta_tau_person", "delta_tau_person_ci95"]].to_string(index=False))
    print("\n=== P1-2B: GENERAL LAW n_NA >= m(c, K) ACROSS 12 COHORTS x FIXED K x 5 MODE RULES ===")
    print(json.dumps(p12["law_validation"], indent=2))
    print("\n=== P1-3: 36-REGIME DISSOCIATION (r_wp vs DIRECT c67 CO-ACTIVATION) ===")
    print(f"  r_wp opposing: {p13_14['n_irv_opposing_rwp']}/36 (MC 95% CI sig: {p13_14['n_irv_opposing_rwp_mc_sig']}/36) | c67 worsened: {p13_14['n_irv_worsens_c67']}/36")
    print(pd.DataFrame(p13_14["c67_by_pmix"]).to_string(index=False))
    print("\n=== P1-4: ALTERNATIVE DGMs (ALL-ITEM IRV <= .10, 60 REPS EACH) ===")
    print(pd.DataFrame(p13_14["alt_dgms_irv10"])[["dgm", "irv_fpr_on_mixed_pct", "mean_na_ratio", "mean_na_diff_ci95", "r_wp_ratio", "r_wp_diff_ci95", "min_pana_ratio", "c67_ratio"]].to_string(index=False))
    print("\n=== TEMPORAL ADJACENCY VALIDATION (STRICT NON-FLOOR SAME-DAY NEIGHBORS OF FLOOR-NA) ===")
    print(f"  k={temp_adj['n_cohorts']} cohorts, N={temp_adj['total_paired_participants']} paired participants, {temp_adj['total_strict_adjacent_prompts']:,} strict non-floor adjacent prompts")
    print("  Adjacent NA diff (pp):", temp_adj["adj_na_reml_hksj"])
    print("  Adjacent PA diff (pp):", temp_adj["adj_pa_reml_hksj"])


if __name__ == "__main__":
    main()
