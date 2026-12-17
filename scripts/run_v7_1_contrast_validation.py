#!/usr/bin/env python3
"""
V7.1 Between-Group Contrast Partial-Identification Validation:
  Part 1 (Study 1D): Ground-truth Monte Carlo RCT simulation (4 scenarios x 200 cohorts = 800 RCTs)
         evaluating prompt-weighted, participant-weighted, and random-intercept LMM contrasts,
         and validating Eqs. (5a)-(5d) three-tier finite-sample inference.
  Part 2 (Empirical): 2,000-draw arm-stratified participant-cluster bootstrap two-arm breakdown
         frontiers on Geschwind (post-treatment & 4-cell DiD) and Rowland (40-day) trials.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from esm_careless_audit import (
    _mode_prop,
    _prep_arm,
    _trimmed_tail_mean,
    _worst_btau_over_strip,
    breakdown_point_sharp,
    classify_risk_tier,
    contrast_breakdown_frontier,
    contrast_breakdown_nondiff,
    contrast_breakdown_range,
    contrast_breakdown_sharp,
    min_differential_pi_at_ceiling,
)
from run_v7_locked import ROW_NA, ROW_PA, clusters, inputs, masks


def _reml_ri_contrast(y: np.ndarray, arm: np.ndarray, pid: np.ndarray) -> float:
    """Exact REML random-intercept LMM treatment contrast Y_ij = b0 + b1*T_i + u_i + e_ij."""
    uniq, inv = np.unique(pid, return_inverse=True)
    m = len(uniq)
    n_i = np.bincount(inv).astype(float)
    s_i = np.bincount(inv, weights=y)
    ybar_i = s_i / n_i
    t_i = np.bincount(inv, weights=arm) / n_i
    # Within-person sum of squares
    ss_w = float(np.sum((y - ybar_i[inv]) ** 2))
    N = float(len(y))
    if m < 4 or N <= m:
        return float("nan")

    def neg_reml(log_rho: float) -> float:
        # rho = sigma_u^2 / sigma_e^2 >= 0
        rho = float(np.exp(log_rho))
        w = n_i / (1.0 + n_i * rho)
        w0 = float(np.sum(w[t_i < 0.5]))
        w1 = float(np.sum(w[t_i >= 0.5]))
        if w0 <= 0 or w1 <= 0:
            return 1e18
        mu0 = float(np.sum(w[t_i < 0.5] * ybar_i[t_i < 0.5]) / w0)
        mu1 = float(np.sum(w[t_i >= 0.5] * ybar_i[t_i >= 0.5]) / w1)
        mu_hat = np.where(t_i >= 0.5, mu1, mu0)
        rss = ss_w + float(np.sum(w * (ybar_i - mu_hat) ** 2))
        sigma2 = max(rss / (N - 2.0), 1e-12)
        logdet_v = float(np.sum(np.log(1.0 + n_i * rho)))
        logdet_xvx = float(np.log(w0) + np.log(w1))
        return 0.5 * ((N - 2.0) * np.log(sigma2) + logdet_v + logdet_xvx)

    res = minimize_scalar(neg_reml, bounds=(-12.0, 8.0), method="bounded")
    rho_hat = float(np.exp(res.x))
    # Also check boundary rho = 0
    if neg_reml(-30.0) < res.fun:
        rho_hat = 0.0
    w = n_i / (1.0 + n_i * rho_hat)
    w0 = float(np.sum(w[t_i < 0.5]))
    w1 = float(np.sum(w[t_i >= 0.5]))
    mu0 = float(np.sum(w[t_i < 0.5] * ybar_i[t_i < 0.5]) / w0)
    mu1 = float(np.sum(w[t_i >= 0.5] * ybar_i[t_i >= 0.5]) / w1)
    return mu1 - mu0


def _simulate_cohort(
    rng: np.random.Generator,
    scenario: str,
    n_per_arm: int = 60,
    n_prompts_base: int = 40,
) -> Dict[str, object]:
    """
    Generate a 2-arm ESM RCT (3 NA + 2 PA items on 1-7 Likert, matching Geschwind's 60% NA battery).
    Scenarios:
      R1_parallel_null: tau_A = 0, pi_T = pi_C = 0.10, identical midpoint careless.
      R2_effective_nondiff: treatment lowers NA by ~8 pp (more floor remission), pi_T = pi_C = 0.10, identical careless.
      R3_differential_careless: treatment lowers NA by ~8 pp, BUT pi_T = 0.04, pi_C = 0.16 (delta_pi=0.12)
                                and careless means differ (mu_CT ~ 30, mu_CC ~ 75, delta_mu~45),
                                creating cases where screening actually reduces contrast bias!
      R4_unequal_compliance: treatment lowers NA by ~8 pp, unequal prompt counts n_i in [12, 60]
                             negatively correlated with trait NA (calmer people answer more),
                             heterogeneous person carelessness pi_i ~ Beta(2, 18).
    """
    pids, arms, na_rows, pa_rows, c_flags, y_att_rows = [], [], [], [], [], []
    pid_counter = 0

    for arm in (0, 1):
        # Latent person trait distress (higher = more NA)
        z_p = rng.normal(0.0, 0.9, size=n_per_arm)
        if scenario == "R4_unequal_compliance":
            # Calmer participants complete substantially more prompts
            n_list = np.clip(np.round(36 - 14 * z_p + rng.normal(0, 5, n_per_arm)), 12, 60).astype(int)
            pi_list = rng.beta(2.0, 18.0, size=n_per_arm)  # mean 0.10, SD ~0.065
        else:
            n_list = np.full(n_per_arm, n_prompts_base, dtype=int)
            if scenario == "R3_differential_careless":
                pi_val = 0.04 if arm == 1 else 0.16
            else:
                pi_val = 0.10
            pi_list = np.full(n_per_arm, pi_val)

        for i in range(n_per_arm):
            ni = int(n_list[i])
            pi_i = float(pi_list[i])
            # Attentive NA latent score (right-skewed via censored normal -> 1..7 Likert)
            # Control mean NA ~ 22 pp; Effective treatment shifts latent down -> mean NA ~ 14 pp (~ -8 pp)
            shift = -0.78 if (arm == 1 and scenario != "R1_parallel_null") else 0.0
            lat_na = 1.65 + shift + 0.85 * z_p[i] + rng.normal(0.0, 1.15, size=ni)
            # Floor-remission moments map to item=1
            na_att = np.clip(np.round(lat_na[:, None] + rng.normal(0.0, 0.55, size=(ni, 3))), 1, 7)
            # Attentive PA negatively correlated with NA
            lat_pa = 5.4 - 0.55 * (lat_na - 1.5) + rng.normal(0.0, 0.8, size=ni)
            pa_att = np.clip(np.round(lat_pa[:, None] + rng.normal(0.0, 0.65, size=(ni, 2))), 1, 7)

            # True attentive composite NA on 0-100 scale
            y_att = 100.0 * (na_att.mean(axis=1) - 1.0) / 6.0

            # Inject careless prompts
            is_c = rng.random(ni) < pi_i
            na_obs = na_att.copy()
            pa_obs = pa_att.copy()
            nc = int(is_c.sum())
            if nc > 0:
                if scenario == "R3_differential_careless":
                    if arm == 0:
                        # Control arm careless responses sit high (random 4..7 or straightlining 6)
                        st = rng.random(nc) < 0.5
                        na_c = np.where(st[:, None], 6.0, rng.integers(4, 8, size=(nc, 3)))
                        pa_c = np.where(st[:, None], 6.0, rng.integers(4, 8, size=(nc, 2)))
                    else:
                        # Treatment arm careless responses sit low-mid (straightlining 2 or random 1..4)
                        st = rng.random(nc) < 0.5
                        na_c = np.where(st[:, None], 2.0, rng.integers(1, 5, size=(nc, 3)))
                        pa_c = np.where(st[:, None], 2.0, rng.integers(1, 5, size=(nc, 2)))
                else:
                    # Non-differential careless: 50% midpoint straightlining (4), 50% uniform random (1..7)
                    st = rng.random(nc) < 0.5
                    na_c = np.where(st[:, None], 4.0, rng.integers(1, 8, size=(nc, 3)))
                    pa_c = np.where(st[:, None], 4.0, rng.integers(1, 8, size=(nc, 2)))
                na_obs[is_c] = na_c
                pa_obs[is_c] = pa_c

            pids.append(np.full(ni, pid_counter, dtype=int))
            arms.append(np.full(ni, arm, dtype=int))
            na_rows.append(na_obs)
            pa_rows.append(pa_obs)
            c_flags.append(is_c)
            y_att_rows.append(y_att)
            pid_counter += 1

    pid = np.concatenate(pids)
    arm = np.concatenate(arms)
    na = np.vstack(na_rows)
    pa = np.vstack(pa_rows)
    is_c = np.concatenate(c_flags)
    y_att = np.concatenate(y_att_rows)
    y = 100.0 * (na.mean(axis=1) - 1.0) / 6.0

    # Compute ground-truth attentive estimands (C = 0)
    att_mask = ~is_c
    tau_true_prompt = float(y[att_mask & (arm == 1)].mean() - y[att_mask & (arm == 0)].mean())
    df_att = pd.DataFrame({"pid": pid[att_mask], "arm": arm[att_mask], "y": y[att_mask]})
    pm_att = df_att.groupby(["arm", "pid"])["y"].mean()
    tau_true_person = float(pm_att.loc[1].mean() - pm_att.loc[0].mean())
    tau_true_lmm = _reml_ri_contrast(y[att_mask], arm[att_mask], pid[att_mask])

    # Screening rules (exact Table 1 definitions)
    ns = na.std(axis=1, ddof=1) / 6.0
    both = np.column_stack([(na - 1.0) / 6.0, (pa - 1.0) / 6.0])
    sd_all = both.std(axis=1, ddof=1)
    rules = {
        "NA SD = 0": ns == 0.0,
        "NA IRV <= 0.15": ns <= 0.15,
        "All-item mode >= 0.60": _mode_prop(both) >= 0.60,
        "All-item IRV <= 0.10": sd_all <= 0.10,
    }

    return {
        "pid": pid, "arm": arm, "y": y, "is_c": is_c,
        "tau_true": (tau_true_prompt, tau_true_person, tau_true_lmm),
        "rules": rules,
    }


def _eval_estimands(y: np.ndarray, arm: np.ndarray, pid: np.ndarray, keep: np.ndarray) -> Tuple[float, float, float]:
    yk, ak, pk = y[keep], arm[keep], pid[keep]
    tau_pr = float(yk[ak == 1].mean() - yk[ak == 0].mean())
    dfk = pd.DataFrame({"pid": pk, "arm": ak, "y": yk})
    pm = dfk.groupby(["arm", "pid"])["y"].mean()
    tau_pe = float(pm.loc[1].mean() - pm.loc[0].mean())
    tau_lm = _reml_ri_contrast(yk, ak, pk)
    return tau_pr, tau_pe, tau_lm


def _single_harm_at_pi(arm: Tuple[np.ndarray, np.ndarray, float], delta: float, pi: float) -> bool:
    if abs(delta) <= 1e-12:
        return False
    ys, pref, ey = arm
    fac = pi / (1.0 - pi)
    if delta > 0.0:
        b0_lo = fac * (_trimmed_tail_mean(ys, pref, pi, "lower") - ey)
        return b0_lo > -delta / 2.0
    b0_hi = fac * (_trimmed_tail_mean(ys, pref, pi, "upper") - ey)
    return b0_hi < -delta / 2.0


def _frontier_harm_at_pi(
    arm_t: Tuple[np.ndarray, np.ndarray, float],
    arm_c: Tuple[np.ndarray, np.ndarray, float],
    dtau: float,
    pi: float,
    dpi: float,
    dmu: float,
    sharp: bool = True,
) -> bool:
    if abs(dtau) <= 1e-12:
        return False
    w = _worst_btau_over_strip(arm_t, arm_c, pi, dpi, dmu, dtau, sharp=sharp, n_grid=9)
    if not np.isfinite(w):
        return True
    target = -dtau / 2.0
    return (w > target) if dtau > 0.0 else (w < target)


def run_study_1d(n_cohorts: int = 200, n_boot_sim: int = 200, seed: int = 20260715) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    scenarios = ["R1_parallel_null", "R2_effective_nondiff", "R3_differential_careless", "R4_unequal_compliance"]
    pi_ceil = 0.15
    out = {}
    for sc in scenarios:
        records = []
        for c_idx in range(n_cohorts):
            sim = _simulate_cohort(rng, sc)
            pid, arm, y = sim["pid"], sim["arm"], sim["y"]
            t_pr, t_pe, t_lm = sim["tau_true"]
            u_pr, u_pe, u_lm = _eval_estimands(y, arm, pid, np.ones(len(y), dtype=bool))
            err0_pr, err0_pe, err0_lm = abs(u_pr - t_pr), abs(u_pe - t_pe), abs(u_lm - t_lm)

            # Pre-group clusters per arm for fast arm-stratified bootstrap
            arm_clusters = {}
            for a_val in (0, 1):
                mask_a = arm == a_val
                df_a = pd.DataFrame({"pid": pid[mask_a], "idx": np.flatnonzero(mask_a)})
                arm_clusters[a_val] = [g["idx"].to_numpy() for _, g in df_a.groupby("pid", sort=True)]
            m0, m1 = len(arm_clusters[0]), len(arm_clusters[1])
            b_idx0 = rng.integers(0, m0, size=(n_boot_sim, m0))
            b_idx1 = rng.integers(0, m1, size=(n_boot_sim, m1))

            # Pre-compute bootstrap arm arrays & prep_arm ONCE per cohort (shared across all 4 rules!)
            boot_prepped = []
            for b in range(n_boot_sim):
                i0 = np.concatenate([arm_clusters[0][k] for k in b_idx0[b]])
                i1 = np.concatenate([arm_clusters[1][k] for k in b_idx1[b]])
                boot_prepped.append((i0, i1, _prep_arm(y[i1]), _prep_arm(y[i0])))

            yt, yc = y[arm == 1], y[arm == 0]
            tau0 = float(yt.mean() - yc.mean())

            for rname, flg in sim["rules"].items():
                keep = ~flg
                if not (keep & (arm == 1)).any() or not (keep & (arm == 0)).any():
                    continue
                s_pr, s_pe, s_lm = _eval_estimands(y, arm, pid, keep)
                err1_pr, err1_pe, err1_lm = abs(s_pr - t_pr), abs(s_pe - t_pe), abs(s_lm - t_lm)

                dt = float(y[keep & (arm == 1)].mean() - yt.mean())
                dc = float(y[keep & (arm == 0)].mean() - yc.mean())
                dtau = dt - dc

                # Point estimates of diagnostics
                bp_single_t = 100.0 * breakdown_point_sharp(yt, dt)
                bp_nd = 100.0 * contrast_breakdown_nondiff(tau0, dtau)
                bp_fr = 100.0 * contrast_breakdown_frontier(yt, yc, dtau, delta_pi=0.02, delta_mu=10.0, sharp=True)
                bp_unr_s = 100.0 * contrast_breakdown_sharp(yt, yc, dtau)
                bp_unr_r = 100.0 * contrast_breakdown_range(tau0, dtau)

                # Exact Tier 1 check at pi_max = 15% via monotonicity (lo95 > 15% <=> >97.5% draws exceed 15%)
                h_single = h_nd = h_fr = h_us = n_valid = 0
                for i0, i1, at_b, ac_b in boot_prepped:
                    k0, k1 = keep[i0], keep[i1]
                    if not k0.any() or not k1.any():
                        continue
                    n_valid += 1
                    dtb = float(y[i1][k1].mean() - at_b[2])
                    dcb = float(y[i0][k0].mean() - ac_b[2])
                    dtau_b = dtb - dcb
                    tau0_b = at_b[2] - ac_b[2]
                    if _single_harm_at_pi(at_b, dtb, pi_ceil):
                        h_single += 1
                    if contrast_breakdown_nondiff(tau0_b, dtau_b) > pi_ceil:
                        h_nd += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 0.02, 10.0, True):
                        h_fr += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 1.0, 100.0, True):
                        h_us += 1

                # Two-sided 95% percentile CI lower bound > pi_ceil <=> proportion exceeding pi_ceil > 0.975
                thresh = 0.975 * n_valid
                records.append({
                    "rule": rname,
                    "del_t": float(100.0 * flg[arm == 1].mean()),
                    "del_c": float(100.0 * flg[arm == 0].mean()),
                    "dt": dt, "dc": dc, "dtau": dtau,
                    "err0_pr": err0_pr, "err1_pr": err1_pr, "harm_pr": int(err1_pr > err0_pr),
                    "err0_pe": err0_pe, "err1_pe": err1_pe, "harm_pe": int(err1_pe > err0_pe),
                    "err0_lm": err0_lm, "err1_lm": err1_lm, "harm_lm": int(err1_lm > err0_lm),
                    "bp_single_t": bp_single_t, "bp_nd": bp_nd, "bp_fr": bp_fr,
                    "bp_unr_s": bp_unr_s, "bp_unr_r": bp_unr_r,
                    "t1_single_15": int(h_single > thresh),
                    "t1_nd_15": int(h_nd > thresh),
                    "t1_fr_15": int(h_fr > thresh),
                    "t1_unr_15": int(h_us > thresh),
                })

        rdf = pd.DataFrame(records)
        sc_summary = {}
        for rname, g in rdf.groupby("rule", sort=False):
            def pr_metrics(veto_col: str, harm_col: str = "harm_pr") -> Dict[str, float]:
                v = g[veto_col].to_numpy(bool)
                h = g[harm_col].to_numpy(bool)
                tp = int((v & h).sum())
                fp = int((v & ~h).sum())
                fn = int((~v & h).sum())
                tn = int((~v & ~h).sum())
                return {
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "veto_pct": round(100.0 * v.mean(), 1),
                    "precision_pct": round(100.0 * tp / (tp + fp), 1) if (tp + fp) > 0 else None,
                    "recall_pct": round(100.0 * tp / (tp + fn), 1) if (tp + fn) > 0 else None,
                }
            sc_summary[rname] = {
                "n": int(len(g)),
                "del_t_pct": round(float(g["del_t"].mean()), 1),
                "del_c_pct": round(float(g["del_c"].mean()), 1),
                "mean_dt": round(float(g["dt"].mean()), 2),
                "mean_dc": round(float(g["dc"].mean()), 2),
                "mean_dtau": round(float(g["dtau"].mean()), 2),
                "mae0_prompt": round(float(g["err0_pr"].mean()), 2),
                "mae1_prompt": round(float(g["err1_pr"].mean()), 2),
                "mae0_person": round(float(g["err0_pe"].mean()), 2),
                "mae1_person": round(float(g["err1_pe"].mean()), 2),
                "mae0_lmm": round(float(g["err0_lm"].mean()), 2),
                "mae1_lmm": round(float(g["err1_lm"].mean()), 2),
                "harm_rate_prompt_pct": round(100.0 * float(g["harm_pr"].mean()), 1),
                "harm_rate_person_pct": round(100.0 * float(g["harm_pe"].mean()), 1),
                "harm_rate_lmm_pct": round(100.0 * float(g["harm_lm"].mean()), 1),
                "mean_bp_single_t": round(float(g["bp_single_t"].mean()), 2),
                "mean_bp_nd": round(float(g["bp_nd"].mean()), 2),
                "mean_bp_fr": round(float(g["bp_fr"].mean()), 2),
                "mean_bp_unr_sharp": round(float(g["bp_unr_s"].mean()), 2),
                "mean_bp_unr_range": round(float(g["bp_unr_r"].mean()), 2),
                "tier1_single_15": pr_metrics("t1_single_15"),
                "tier1_nondiff_15": pr_metrics("t1_nd_15"),
                "tier1_frontier_15": pr_metrics("t1_fr_15"),
                "tier1_unr_15": pr_metrics("t1_unr_15"),
                "tier1_nondiff_15_vs_person": pr_metrics("t1_nd_15", "harm_pe"),
                "tier1_nondiff_15_vs_lmm": pr_metrics("t1_nd_15", "harm_lm"),
            }
        out[sc] = sc_summary
        print(f"Finished scenario {sc} ({n_cohorts} cohorts)")
    return out


def _frontier_prepped(
    arm_t: Tuple[np.ndarray, np.ndarray, float],
    arm_c: Tuple[np.ndarray, np.ndarray, float],
    delta_tau: float,
    delta_pi: float,
    delta_mu: float,
    sharp: bool = True,
    tol: float = 1e-4,
) -> float:
    if abs(delta_tau) <= 1e-12:
        return 0.0
    if delta_pi <= 1e-12 and delta_mu <= 1e-12:
        return contrast_breakdown_nondiff(arm_t[2] - arm_c[2], delta_tau)
    if not sharp and delta_pi >= 1.0 - 1e-12 and delta_mu >= 100.0 - 1e-12:
        return contrast_breakdown_range(arm_t[2] - arm_c[2], delta_tau, 100.0)
    target = -delta_tau / 2.0

    def harm_holds(cap: float) -> bool:
        w = _worst_btau_over_strip(arm_t, arm_c, cap, delta_pi, delta_mu, delta_tau, sharp=sharp, n_grid=9)
        if not np.isfinite(w):
            return True
        return (w > target) if delta_tau > 0.0 else (w < target)

    if harm_holds(1.0 - 1e-6):
        return 1.0
    lo, hi = 0.0, 1.0 - 1e-6
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if harm_holds(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def run_empirical_two_arm(
    rowland_dir: Path,
    geschwind_dir: Path,
    n_boot: int = 2000,
) -> Dict[str, object]:
    """2,000-draw arm-stratified cluster bootstrap two-arm breakdown frontiers for Geschwind and Rowland."""
    specs = [
        ("nondiff", 0.0, 0.0),
        ("eq_rate_dmu10", 0.0, 10.0),
        ("dpi02_dmu10", 0.02, 10.0),
        ("unrestricted", 1.0, 100.0),
    ]

    def eval_trial(df: pd.DataFrame, y: np.ndarray, flags: Dict[str, np.ndarray], arm_col: str, treat_val: int, seed: int):
        idx, groups, samples = clusters(df, arm_col, seed, n_boot)
        arm_vals = sorted(df[arm_col].unique())
        t_pos = arm_vals.index(treat_val)
        c_pos = 1 - t_pos
        ends = np.r_[0, np.cumsum([len(x) for x in idx])]
        ys = y[np.concatenate(idx)]
        is_t = (df[arm_col] == treat_val).to_numpy()
        is_c = ~is_t
        yt, yc = y[is_t], y[is_c]
        arm_t0, arm_c0 = _prep_arm(yt), _prep_arm(yc)
        tau0 = float(yt.mean() - yc.mean())

        # Precompute sorted arm arrays & bootstrap index slices ONCE for all rules
        boot_cache = []
        for b in range(n_boot):
            it = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in samples[t_pos][b]])
            ic = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in samples[c_pos][b]])
            boot_cache.append((it, ic, _prep_arm(ys[it]), _prep_arm(ys[ic])))

        res = {
            "tau0_prompt": round(tau0, 3),
            "mu0_t": round(float(yt.mean()), 2),
            "mu0_c": round(float(yc.mean()), 2),
            "p_floor_t_pct": round(float(100.0 * (yt <= 1e-6).mean()), 2),
            "p_floor_c_pct": round(float(100.0 * (yc <= 1e-6).mean()), 2),
            "p_ceil_t_pct": round(float(100.0 * (yt >= 100.0 - 1e-6).mean()), 3),
            "p_ceil_c_pct": round(float(100.0 * (yc >= 100.0 - 1e-6).mean()), 3),
            "rules": {},
        }
        for name, flg in flags.items():
            fs = flg[np.concatenate(idx)]
            dt = float(y[is_t & ~flg].mean() - yt.mean())
            dc = float(y[is_c & ~flg].mean() - yc.mean())
            dtau = dt - dc
            cancel_pct = 100.0 * (1.0 - abs(dtau) / max(abs(dt), abs(dc), 1e-12))

            pt = {}
            for lbl, dpi, dmu in specs:
                pt[lbl + "_sharp"] = 100.0 * _frontier_prepped(arm_t0, arm_c0, dtau, dpi, dmu, sharp=True, tol=1e-5)
                pt[lbl + "_range"] = 100.0 * _frontier_prepped(arm_t0, arm_c0, dtau, dpi, dmu, sharp=False, tol=1e-5)
            dpi_star_0 = 100.0 * min_differential_pi_at_ceiling(yt, yc, dtau, 0.15, 0.0, sharp=True)
            dpi_star_10 = 100.0 * min_differential_pi_at_ceiling(yt, yc, dtau, 0.15, 10.0, sharp=True)

            # Bootstrap draws
            dtau_b = np.empty(n_boot)
            bmap = {k: np.empty(n_boot) for k in pt}
            for b, (it, ic, at_b, ac_b) in enumerate(boot_cache):
                kt = ~fs[it]
                kc = ~fs[ic]
                dt_b = float(ys[it][kt].mean() - at_b[2])
                dc_b = float(ys[ic][kc].mean() - ac_b[2])
                dtau_val = dt_b - dc_b
                dtau_b[b] = dtau_val
                for lbl, dpi, dmu in specs:
                    bmap[lbl + "_sharp"][b] = 100.0 * _frontier_prepped(at_b, ac_b, dtau_val, dpi, dmu, sharp=True)
                    bmap[lbl + "_range"][b] = 100.0 * _frontier_prepped(at_b, ac_b, dtau_val, dpi, dmu, sharp=False)

            frontiers = {}
            for k, v in pt.items():
                lo, hi = float(np.percentile(bmap[k], 2.5)), float(np.percentile(bmap[k], 97.5))
                frontiers[k] = {
                    "point_pct": round(v, 2),
                    "ci_95_pct": [round(lo, 2), round(hi, 2)],
                    "tier_15": classify_risk_tier(v, lo, 15.0),
                    "tier_10": classify_risk_tier(v, lo, 10.0),
                    "tier_5": classify_risk_tier(v, lo, 5.0),
                }
            res["rules"][name] = {
                "del_t_pct": round(float(100.0 * flg[is_t].mean()), 1),
                "del_c_pct": round(float(100.0 * flg[is_c].mean()), 1),
                "delta_t": round(dt, 2),
                "delta_c": round(dc, 2),
                "delta_tau": round(dtau, 2),
                "delta_tau_ci_95": [round(float(np.percentile(dtau_b, 2.5)), 2), round(float(np.percentile(dtau_b, 97.5)), 2)],
                "cancellation_pct": round(float(cancel_pct), 1),
                "min_dpi_star_dmu0_pct": round(dpi_star_0, 2),
                "min_dpi_star_dmu10_pct": round(dpi_star_10, 2),
                "frontiers": frontiers,
            }
        return res

    # 1. Geschwind post-treatment
    gna, gpa = ["worried", "fearful", "sad"], ["cheerful", "relaxed"]
    gd, _, _ = inputs(geschwind_dir, "0010_geschwind", gna + gpa, "therapy")
    gd_post = gd.loc[gd.study_period == 1].reset_index(drop=True)
    gy, _, _, gflags = masks(gd_post, gna, gpa, 1, 7)
    gflags_sel = {k: v for k, v in gflags.items() if k not in ("NA IRV <= 0.05", "NA IRV <= 0.10")}
    gesch_post = eval_trial(gd_post, gy, gflags_sel, "therapy", 1, seed=20260702)

    # Full frontier surface for Figure 6 Panel b (Geschwind NA IRV <= 0.15)
    gis_t = (gd_post.therapy == 1).to_numpy()
    gis_c = ~gis_t
    gyt, gyc = gy[gis_t], gy[gis_c]
    flg15 = gflags_sel["NA IRV <= 0.15"]
    dtau15 = float((gy[gis_t & ~flg15].mean() - gyt.mean()) - (gy[gis_c & ~flg15].mean() - gyc.mean()))
    dmu_grid = [0, 5, 10, 15, 20, 30, 50, 100]
    dpi_grid = [0.0, 0.02, 0.04, 0.05, 1.0]
    surface = {}
    for dpi in dpi_grid:
        surface[f"{dpi:.2f}"] = {
            "sharp": [round(100.0 * contrast_breakdown_frontier(gyt, gyc, dtau15, dpi, float(dm), sharp=True), 2) for dm in dmu_grid],
            "range": [round(100.0 * contrast_breakdown_frontier(gyt, gyc, dtau15, dpi, float(dm), sharp=False), 2) for dm in dmu_grid],
        }

    # 2. Geschwind 4-cell prompt-weighted DiD
    gy_all, _, _, gflags_all = masks(gd, gna, gpa, 1, 7)
    idx_all, grp_all, samp_all = clusters(gd, "therapy", 20260703, n_boot)
    ends_all = np.r_[0, np.cumsum([len(x) for x in idx_all])]
    ys_all = gy_all[np.concatenate(idx_all)]
    per_all = gd.study_period.to_numpy()[np.concatenate(idx_all)]
    c11 = (gd.therapy == 1) & (gd.study_period == 1)
    c10 = (gd.therapy == 1) & (gd.study_period == 0)
    c01 = (gd.therapy == 0) & (gd.study_period == 1)
    c00 = (gd.therapy == 0) & (gd.study_period == 0)
    did0 = float((gy_all[c11].mean() - gy_all[c10].mean()) - (gy_all[c01].mean() - gy_all[c00].mean()))
    gesch_did = {"did0_prompt": round(did0, 3), "rules": {}}
    for name in gflags_sel:
        flg = gflags_all[name]
        fs_all = flg[np.concatenate(idx_all)]
        did1 = float((gy_all[c11 & ~flg].mean() - gy_all[c10 & ~flg].mean()) - (gy_all[c01 & ~flg].mean() - gy_all[c00 & ~flg].mean()))
        ddid = did1 - did0
        nd_did = 100.0 * contrast_breakdown_nondiff(did0, ddid)
        ddid_b = np.empty(n_boot)
        nd_b = np.empty(n_boot)
        for b in range(n_boot):
            ic = np.concatenate([np.arange(ends_all[i], ends_all[i + 1]) for i in samp_all[0][b]])
            it = np.concatenate([np.arange(ends_all[i], ends_all[i + 1]) for i in samp_all[1][b]])
            ytb, ptb, ftb = ys_all[it], per_all[it], fs_all[it]
            ycb, pcb, fcb = ys_all[ic], per_all[ic], fs_all[ic]
            d0b = (ytb[ptb == 1].mean() - ytb[ptb == 0].mean()) - (ycb[pcb == 1].mean() - ycb[pcb == 0].mean())
            d1b = (ytb[(ptb == 1) & ~ftb].mean() - ytb[(ptb == 0) & ~ftb].mean()) - (ycb[(pcb == 1) & ~fcb].mean() - ycb[(pcb == 0) & ~fcb].mean())
            ddid_b[b] = d1b - d0b
            nd_b[b] = 100.0 * contrast_breakdown_nondiff(float(d0b), float(d1b - d0b))
        lo_nd = float(np.percentile(nd_b, 2.5))
        hi_nd = float(np.percentile(nd_b, 97.5))
        gesch_did["rules"][name] = {
            "did1_prompt": round(did1, 2),
            "delta_did": round(ddid, 2),
            "delta_did_ci_95": [round(float(np.percentile(ddid_b, 2.5)), 2), round(float(np.percentile(ddid_b, 97.5)), 2)],
            "nondiff_bp_pct": round(nd_did, 2),
            "nondiff_ci_95_pct": [round(lo_nd, 2), round(hi_nd, 2)],
            "nondiff_tier_15": classify_risk_tier(nd_did, lo_nd, 15.0),
        }

    # 3. Rowland 40-day
    df_r, _, _ = inputs(rowland_dir, "0006_rowland", ROW_NA + ROW_PA, "group")
    yr, _, _, rflags = masks(df_r, ROW_NA, ROW_PA, 0, 100)
    row_res = eval_trial(df_r, yr, rflags, "group", 2, seed=20260701)

    return {
        "geschwind_post": gesch_post,
        "geschwind_post_surface": {"dmu_grid": dmu_grid, "dpi_grid": dpi_grid, "curves": surface},
        "geschwind_did": gesch_did,
        "rowland_40d": row_res,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rowland", type=Path, required=True)
    ap.add_argument("--geschwind", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-cohorts", type=int, default=200)
    ap.add_argument("--n-boot-emp", type=int, default=2000)
    args = ap.parse_args()

    print("Running Study 1D: Known-Truth Monte Carlo RCT Simulation...")
    sim_res = run_study_1d(n_cohorts=args.n_cohorts)
    print("Running Empirical Two-Arm Breakdown Frontiers (2,000 bootstrap draws)...")
    emp_res = run_empirical_two_arm(args.rowland, args.geschwind, n_boot=args.n_boot_emp)

    payload = {"study_1d_rct_sim": sim_res, "empirical_two_arm": emp_res}
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
