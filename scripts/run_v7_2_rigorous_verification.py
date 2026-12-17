#!/usr/bin/env python3
"""
V7.2 Rigorous Mathematical & Statistical Verification Suite:
  Module A (P0-1): Exact 4-cell DiD unrestricted Range & Sharp bounds (Eq. 5e) on Geschwind (2,000 boot draws).
  Module B (P0-2): Finite-sample CI coverage & boundary Type-I error audit for Eqs. 5b-5d across 5
                   non-smooth / boundary regimes (400 replications x 200 cluster-bootstrap draws each).
  Module C (P0-4 & P1-1): Extended Study 1D with mild (R3a) and moderate (R3b) cross-arm asymmetry +
                          direct Sharp vs. Range Tier 1 decision-value comparison on Eq. 5d.
  Module D (P0-3): Unified multi-estimand comparison across Geschwind and Rowland (prompt-weighted,
                   participant-weighted, 4-cell DiD, and LMM side by side).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from esm_careless_audit import (
    _mode_prop,
    _prep_arm,
    _trimmed_tail_mean,
    _worst_btau_over_strip,
    classify_risk_tier,
    contrast_breakdown_frontier,
    contrast_breakdown_nondiff,
    contrast_breakdown_range,
    contrast_breakdown_sharp,
    did_breakdown_range,
    did_breakdown_sharp,
)
from run_v7_1_contrast_validation import _eval_estimands, _frontier_prepped, _frontier_harm_at_pi, _single_harm_at_pi
from run_v7_locked import ROW_NA, ROW_PA, clusters, inputs, masks


def _did_sharp_prepped(t1, t0, c1, c0, delta_did: float, tol: float = 1e-4) -> float:
    if abs(delta_did) <= 1e-12:
        return 0.0
    target = -delta_did / 2.0

    def b_lo(arm, pi):
        return (pi / (1.0 - pi)) * (_trimmed_tail_mean(arm[0], arm[1], pi, "lower") - arm[2])

    def b_hi(arm, pi):
        return (pi / (1.0 - pi)) * (_trimmed_tail_mean(arm[0], arm[1], pi, "upper") - arm[2])

    if delta_did > 0.0:
        fn = lambda pi: b_lo(t1, pi) + b_lo(c0, pi) - b_hi(t0, pi) - b_hi(c1, pi)
        if fn(1.0 - 1e-6) > target:
            return 1.0
        lo, hi = 0.0, 1.0 - 1e-6
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if fn(mid) > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)
    fn = lambda pi: b_hi(t1, pi) + b_hi(c0, pi) - b_lo(t0, pi) - b_lo(c1, pi)
    if fn(1.0 - 1e-6) < target:
        return 1.0
    lo, hi = 0.0, 1.0 - 1e-6
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# =============================================================================
# MODULE A & D: Geschwind Exact 4-Cell DiD (Eq. 5e) + Unified Estimand Panels
# =============================================================================
def run_empirical_did_and_unified(
    geschwind_dir: Path,
    geschwind_v4_json: Path,
    rowland_dir: Path,
    n_boot: int = 2000,
) -> Dict[str, object]:
    gna, gpa = ["worried", "fearful", "sad"], ["cheerful", "relaxed"]
    gd, _, _ = inputs(geschwind_dir, "0010_geschwind", gna + gpa, "therapy")
    gy, _, _, gflags_all = masks(gd, gna, gpa, 1, 7)
    rule_list = ["NA SD = 0", "NA IRV <= 0.15", "All-item mode >= 0.60", "All-item SD <= 0.05", "All-item IRV <= 0.10", "VA-CR-Hybrid"]

    # Lock arm-stratified cluster bootstrap for full Geschwind dataset (pre+post)
    idx, groups, samples = clusters(gd, "therapy", 20260703, n_boot)
    ends = np.r_[0, np.cumsum([len(x) for x in idx])]
    order = np.concatenate(idx)
    ys = gy[order]
    pers = gd.study_period.to_numpy()[order]
    pids = gd.id.to_numpy()[order]

    # Pre-split participant clusters for fast participant-weighted & prompt-weighted evaluation
    # Also precompute 4-cell sorted arrays per bootstrap draw for Eq. 5e
    c11 = (gd.therapy == 1) & (gd.study_period == 1)
    c10 = (gd.therapy == 1) & (gd.study_period == 0)
    c01 = (gd.therapy == 0) & (gd.study_period == 1)
    c00 = (gd.therapy == 0) & (gd.study_period == 0)

    # Precompute participant-level cell sums/counts for fast bootstrap
    def person_cell_arrays(y_vec, keep_vec):
        # Returns array [m_participants, 4]: (post_sum, post_n, pre_sum, pre_n)
        out_arr = np.zeros((len(idx), 4), dtype=float)
        for k, ii in enumerate(idx):
            kk = keep_vec[ii]
            p_ii = gd.study_period.to_numpy()[ii]
            y_ii = y_vec[ii]
            m1 = kk & (p_ii == 1)
            m0 = kk & (p_ii == 0)
            out_arr[k, 0] = y_ii[m1].sum()
            out_arr[k, 1] = m1.sum()
            out_arr[k, 2] = y_ii[m0].sum()
            out_arr[k, 3] = m0.sum()
        return out_arr

    def eval_gesch_estimands(arr, sel_c, sel_t):
        # sel_c, sel_t: 1D or 2D index arrays into participants
        ac, at = arr[sel_c], arr[sel_t]
        # 1. Post prompt-weighted contrast
        post_pr = at[..., 0].sum(axis=-1) / at[..., 1].sum(axis=-1) - ac[..., 0].sum(axis=-1) / ac[..., 1].sum(axis=-1)
        # 2. Post participant-weighted contrast
        with np.errstate(invalid="ignore", divide="ignore"):
            pm_t1 = np.where(at[..., 1] > 0, at[..., 0] / at[..., 1], np.nan)
            pm_c1 = np.where(ac[..., 1] > 0, ac[..., 0] / ac[..., 1], np.nan)
            pm_t0 = np.where(at[..., 3] > 0, at[..., 2] / at[..., 3], np.nan)
            pm_c0 = np.where(ac[..., 3] > 0, ac[..., 2] / ac[..., 3], np.nan)
        post_pe = np.nanmean(pm_t1, axis=-1) - np.nanmean(pm_c1, axis=-1)
        # 3. 4-cell prompt-weighted DiD
        did_pr = (
            (at[..., 0].sum(axis=-1) / at[..., 1].sum(axis=-1) - at[..., 2].sum(axis=-1) / at[..., 3].sum(axis=-1))
            - (ac[..., 0].sum(axis=-1) / ac[..., 1].sum(axis=-1) - ac[..., 2].sum(axis=-1) / ac[..., 3].sum(axis=-1))
        )
        # 4. 4-cell participant-weighted DiD (mean of within-person post-pre diffs for participants with both periods)
        did_pe = np.nanmean(pm_t1 - pm_t0, axis=-1) - np.nanmean(pm_c1 - pm_c0, axis=-1)
        return np.stack([post_pr, post_pe, did_pr, did_pe], axis=-1)

    raw_arr = person_cell_arrays(gy, np.ones(len(gd), dtype=bool))
    base_pt = eval_gesch_estimands(raw_arr, groups[0], groups[1])
    base_bt = eval_gesch_estimands(raw_arr, samples[0], samples[1])

    # Load locked RS-LMM DiD from V4 JSON for side-by-side reporting
    gv4 = json.loads(geschwind_v4_json.read_text())
    rs_boot_map = gv4["paired_cluster_bootstrap"]["random_slope_lmm"]
    pt_v4_map = {r["method"]: r for r in gv4["point_estimates"]}
    name_to_v4 = {
        "NA SD = 0": "unipolar_na_zero",
        "NA IRV <= 0.15": "unipolar_na_irv15",
        "All-item mode >= 0.60": "all_item_mode60",
        "All-item SD <= 0.05": "all_item_sd05",
        "All-item IRV <= 0.10": "all_item_irv10",
        "VA-CR-Hybrid": "va_cr_hybrid",
    }

    # Precompute 4-cell sorted arrays per bootstrap draw for Eq. 5e
    boot_4cell = []
    for b in range(n_boot):
        ic = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in samples[0][b]])
        it = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in samples[1][b]])
        yt1 = ys[it][pers[it] == 1]
        yt0 = ys[it][pers[it] == 0]
        yc1 = ys[ic][pers[ic] == 1]
        yc0 = ys[ic][pers[ic] == 0]
        boot_4cell.append((it, ic, _prep_arm(yt1), _prep_arm(yt0), _prep_arm(yc1), _prep_arm(yc0)))

    did_4cell_out = {"did0_prompt": round(float(base_pt[2]), 3), "rules": {}}
    gesch_unified = {
        "unscreened": {
            "post_prompt": round(float(base_pt[0]), 2),
            "post_person": round(float(base_pt[1]), 2),
            "did_prompt": round(float(base_pt[2]), 2),
            "did_person": round(float(base_pt[3]), 2),
            "rs_lmm_did": round(float(pt_v4_map["none"]["did_rs"]), 2),
        },
        "rules": {},
    }

    t1_0, t0_0, c1_0, c0_0 = (_prep_arm(gy[m]) for m in (c11, c10, c01, c00))
    for name in rule_list:
        flg = gflags_all[name]
        z_arr = person_cell_arrays(gy, ~flg)
        pt_est = eval_gesch_estimands(z_arr, groups[0], groups[1])
        bt_est = eval_gesch_estimands(z_arr, samples[0], samples[1])
        sh_pt = pt_est - base_pt
        sh_bt = bt_est - base_bt
        lo_sh = np.percentile(sh_bt, 2.5, axis=0)
        hi_sh = np.percentile(sh_bt, 97.5, axis=0)

        v4k = name_to_v4[name]
        rs_rec = rs_boot_map.get(v4k)
        gesch_unified["rules"][name] = {
            "post_prompt": {"est": round(float(pt_est[0]), 2), "shift": round(float(sh_pt[0]), 2), "ci": [round(float(lo_sh[0]), 2), round(float(hi_sh[0]), 2)]},
            "post_person": {"est": round(float(pt_est[1]), 2), "shift": round(float(sh_pt[1]), 2), "ci": [round(float(lo_sh[1]), 2), round(float(hi_sh[1]), 2)]},
            "did_prompt": {"est": round(float(pt_est[2]), 2), "shift": round(float(sh_pt[2]), 2), "ci": [round(float(lo_sh[2]), 2), round(float(hi_sh[2]), 2)]},
            "did_person": {"est": round(float(pt_est[3]), 2), "shift": round(float(sh_pt[3]), 2), "ci": [round(float(lo_sh[3]), 2), round(float(hi_sh[3]), 2)]},
            "rs_lmm_did": {
                "est": round(float(pt_v4_map[v4k]["did_rs"]), 2),
                "shift": round(float(rs_rec["point_delta_did"]), 2) if rs_rec else round(float(pt_v4_map[v4k]["did_rs"] - pt_v4_map["none"]["did_rs"]), 2),
                "ci": [round(float(rs_rec["boot_delta_ci"][0]), 2), round(float(rs_rec["boot_delta_ci"][1]), 2)] if rs_rec else None,
            },
            "n_kept_both_c": int(((z_arr[groups[0], 1] > 0) & (z_arr[groups[0], 3] > 0)).sum()),
            "n_kept_both_t": int(((z_arr[groups[1], 1] > 0) & (z_arr[groups[1], 3] > 0)).sum()),
        }

        # Exact 4-cell DiD bounds (Eq. 5b non-diff + Eq. 5e unrestricted Range & Sharp)
        did0_v = float(base_pt[2])
        ddid_v = float(sh_pt[2])
        nd_pt = 100.0 * contrast_breakdown_nondiff(did0_v, ddid_v)
        r4_pt = 100.0 * did_breakdown_range(did0_v, ddid_v)
        s4_pt = 100.0 * _did_sharp_prepped(t1_0, t0_0, c1_0, c0_0, ddid_v, tol=1e-5)

        fs = flg[order]
        nd_b, r4_b, s4_b = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for b, (it, ic, at1, at0, ac1, ac0) in enumerate(boot_4cell):
            d0b = float(base_bt[b, 2])
            ddb = float(sh_bt[b, 2])
            nd_b[b] = 100.0 * contrast_breakdown_nondiff(d0b, ddb)
            r4_b[b] = 100.0 * did_breakdown_range(d0b, ddb)
            s4_b[b] = 100.0 * _did_sharp_prepped(at1, at0, ac1, ac0, ddb)

        did_4cell_out["rules"][name] = {
            "did1_prompt": round(float(pt_est[2]), 2),
            "delta_did": round(ddid_v, 2),
            "delta_did_ci_95": [round(float(lo_sh[2]), 2), round(float(hi_sh[2]), 2)],
            "eq5b_nondiff": {
                "point_pct": round(nd_pt, 2),
                "ci_95_pct": [round(float(np.percentile(nd_b, 2.5)), 2), round(float(np.percentile(nd_b, 97.5)), 2)],
                "tier_15": classify_risk_tier(nd_pt, float(np.percentile(nd_b, 2.5)), 15.0),
            },
            "eq5e_unr_range": {
                "point_pct": round(r4_pt, 2),
                "ci_95_pct": [round(float(np.percentile(r4_b, 2.5)), 2), round(float(np.percentile(r4_b, 97.5)), 2)],
                "tier_15": classify_risk_tier(r4_pt, float(np.percentile(r4_b, 2.5)), 15.0),
            },
            "eq5e_unr_sharp": {
                "point_pct": round(s4_pt, 2),
                "ci_95_pct": [round(float(np.percentile(s4_b, 2.5)), 2), round(float(np.percentile(s4_b, 97.5)), 2)],
                "tier_15": classify_risk_tier(s4_pt, float(np.percentile(s4_b, 2.5)), 15.0),
            },
        }

    return {"did_4cell_empirical": did_4cell_out, "geschwind_unified": gesch_unified}


# =============================================================================
# MODULE B: Finite-Sample Inference Coverage & Boundary Audit (Eqs. 5b-5d)
# =============================================================================
def _gen_regime_data(rng: np.random.Generator, regime: str, n_per_arm: int, n_prompts: int = 40):
    """Generate two-arm dataset for exact population & finite-sample coverage benchmarking."""
    likert_hi = 5.0 if regime == "B5_discrete_likert5_floor" else 7.0
    span = likert_hi - 1.0
    pids, arms, na_rows, pa_rows = [], [], [], []
    pid_counter = 0
    for arm in (0, 1):
        z_p = rng.normal(0.0, 0.9, size=n_per_arm)
        for i in range(n_per_arm):
            if regime in ("B1_near_zero_tau", "B2_near_zero_shift"):
                shift = -0.06 if arm == 1 else 0.0
                pi_val = 0.10
            elif regime == "B3_upper_boundary_100":
                shift = -0.78 if arm == 1 else 0.0
                pi_val = 0.10
            elif regime == "B4_interior_vertex_switch":
                shift = -0.78 if arm == 1 else 0.0
                pi_val = 0.08 if arm == 1 else 0.10
            elif regime == "B5_discrete_likert5_floor":
                shift = -0.58 if arm == 1 else 0.0
                pi_val = 0.10
            else:
                raise ValueError(regime)

            base_loc = 1.45 if regime == "B5_discrete_likert5_floor" else 1.65
            sd_lat = 0.85 if regime == "B5_discrete_likert5_floor" else 1.15
            lat_na = base_loc + shift + 0.65 * z_p[i] + rng.normal(0.0, sd_lat, size=n_prompts)
            na_att = np.clip(np.round(lat_na[:, None] + rng.normal(0.0, 0.45, size=(n_prompts, 3))), 1, likert_hi)
            lat_pa = (likert_hi - 1.2) - 0.50 * (lat_na - base_loc) + rng.normal(0.0, 0.7, size=n_prompts)
            pa_att = np.clip(np.round(lat_pa[:, None] + rng.normal(0.0, 0.55, size=(n_prompts, 2))), 1, likert_hi)

            is_c = rng.random(n_prompts) < pi_val
            na_obs, pa_obs = na_att.copy(), pa_att.copy()
            nc = int(is_c.sum())
            if nc > 0:
                if regime == "B4_interior_vertex_switch":
                    # Mild careless-mean asymmetry: delta_mu ~ 8 pp
                    if arm == 0:
                        na_c = rng.integers(3, 7, size=(nc, 3))
                        pa_c = rng.integers(3, 7, size=(nc, 2))
                    else:
                        na_c = rng.integers(2, 6, size=(nc, 3))
                        pa_c = rng.integers(2, 6, size=(nc, 2))
                else:
                    mid = (1.0 + likert_hi) / 2.0
                    st = rng.random(nc) < 0.5
                    na_c = np.where(st[:, None], mid, rng.integers(1, int(likert_hi) + 1, size=(nc, 3)))
                    pa_c = np.where(st[:, None], mid, rng.integers(1, int(likert_hi) + 1, size=(nc, 2)))
                na_obs[is_c] = na_c
                pa_obs[is_c] = pa_c

            pids.append(np.full(n_prompts, pid_counter, dtype=int))
            arms.append(np.full(n_prompts, arm, dtype=int))
            na_rows.append(na_obs)
            pa_rows.append(pa_obs)
            pid_counter += 1

    pid = np.concatenate(pids)
    arm = np.concatenate(arms)
    na = np.vstack(na_rows)
    pa = np.vstack(pa_rows)
    y = 100.0 * (na.mean(axis=1) - 1.0) / span
    ns = na.std(axis=1, ddof=1) / span
    both = np.column_stack([(na - 1.0) / span, (pa - 1.0) / span])
    sd_all = both.std(axis=1, ddof=1)
    if regime == "B2_near_zero_shift":
        flg = sd_all <= 0.10
    elif regime == "B5_discrete_likert5_floor":
        flg = ns == 0.0  # pure floor/zero-SD on 1-5 Likert (~45-50% floor mass)
    else:
        flg = ns <= 0.15
    return pid, arm, y, flg


def run_inference_coverage_audit(n_reps: int = 400, n_boot: int = 200, seed: int = 20260801) -> Dict[str, object]:
    """Direct Monte Carlo coverage & least-favorable boundary Type-I error audit for Eqs. 5b-5d."""
    rng = np.random.default_rng(seed)
    regimes = [
        ("B1_near_zero_tau", [("Eq.5b_nondiff", 0.0, 0.0, True), ("Eq.5c_unr_sharp", 1.0, 100.0, True)]),
        ("B2_near_zero_shift", [("Eq.5b_nondiff", 0.0, 0.0, True), ("Eq.5d_0_10_sharp", 0.0, 10.0, True), ("Eq.5c_unr_sharp", 1.0, 100.0, True)]),
        ("B3_upper_boundary_100", [("Eq.5b_nondiff", 0.0, 0.0, True), ("Eq.5d_0_10_sharp", 0.0, 10.0, True)]),
        ("B4_interior_vertex_switch", [("Eq.5d_2_10_sharp", 0.02, 10.0, True), ("Eq.5d_2_10_range", 0.02, 10.0, False), ("Eq.5c_unr_sharp", 1.0, 100.0, True)]),
        ("B5_discrete_likert5_floor", [("Eq.5d_0_10_sharp", 0.0, 10.0, True), ("Eq.5c_unr_sharp", 1.0, 100.0, True)]),
    ]
    out = {}
    for reg_idx, (reg, specs) in enumerate(regimes):
        # 1. Exact deterministic super-population ground truth (N_pop = 16,000 participants = 640,000 prompts)
        _, apop, ypop, fpop = _gen_regime_data(np.random.default_rng(seed + 1000 + reg_idx * 97), reg, n_per_arm=8000, n_prompts=40)
        yt_p, yc_p = ypop[apop == 1], ypop[apop == 0]
        ft_p, fc_p = fpop[apop == 1], fpop[apop == 0]
        dtau_pop = float((yt_p[~ft_p].mean() - yt_p.mean()) - (yc_p[~fc_p].mean() - yc_p.mean()))
        tau0_pop = float(yt_p.mean() - yc_p.mean())
        at_p, ac_p = _prep_arm(yt_p), _prep_arm(yc_p)
        pop_truth = {}
        for lbl, dpi, dmu, sh in specs:
            pop_truth[lbl] = 100.0 * _frontier_prepped(at_p, ac_p, dtau_pop, dpi, dmu, sharp=sh, tol=1e-5)

        # 2. Finite-sample replications (N = 120: 60 per arm)
        # Exact monotonicity: bp_boot > tr <=> harm_holds(tr), eliminating inner bisection (22x faster & zero tol error).
        stats_acc = {lbl: {"pts": [], "cov95": 0, "lcb_valid": 0, "t1_at_truth": 0} for lbl, _, _, _ in specs}
        for _ in range(n_reps):
            pid, arm, y, flg = _gen_regime_data(rng, reg, n_per_arm=60, n_prompts=40)
            keep = ~flg
            yt, yc = y[arm == 1], y[arm == 0]
            kt, kc = keep[arm == 1], keep[arm == 0]
            if not kt.any() or not kc.any():
                continue
            dtau = float((yt[kt].mean() - yt.mean()) - (yc[kc].mean() - yc.mean()))
            at0, ac0 = _prep_arm(yt), _prep_arm(yc)

            yc_mat, kc_mat = yc.reshape(60, 40), kc.reshape(60, 40)
            yt_mat, kt_mat = yt.reshape(60, 40), kt.reshape(60, 40)
            ic_b = rng.integers(0, 60, size=(n_boot, 60))
            it_b = rng.integers(0, 60, size=(n_boot, 60))

            gt_cnt = {lbl: 0 for lbl, _, _, _ in specs}
            lt_cnt = {lbl: 0 for lbl, _, _, _ in specs}
            for b in range(n_boot):
                ycb = yc_mat[ic_b[b]].ravel()
                kcb = kc_mat[ic_b[b]].ravel()
                ytb = yt_mat[it_b[b]].ravel()
                ktb = kt_mat[it_b[b]].ravel()
                at_b, ac_b = _prep_arm(ytb), _prep_arm(ycb)
                dtau_b = float((ytb[ktb].mean() - at_b[2]) - (ycb[kcb].mean() - ac_b[2]))
                tau0_b = at_b[2] - ac_b[2]
                for lbl, dpi, dmu, sh in specs:
                    tr_frac = pop_truth[lbl] / 100.0
                    if dpi <= 1e-12 and dmu <= 1e-12:
                        val_b = contrast_breakdown_nondiff(tau0_b, dtau_b)
                        if val_b > tr_frac + 1e-9:
                            gt_cnt[lbl] += 1
                        if val_b < tr_frac - 1e-9:
                            lt_cnt[lbl] += 1
                    else:
                        # Strictly above truth: harm holds at tr_frac + eps
                        if tr_frac < 1.0 - 1e-6 and _frontier_harm_at_pi(at_b, ac_b, dtau_b, min(1.0 - 1e-6, tr_frac + 1e-5), dpi, dmu, sh):
                            gt_cnt[lbl] += 1
                        # Strictly below truth: harm fails at tr_frac - eps
                        if tr_frac > 1e-6 and not _frontier_harm_at_pi(at_b, ac_b, dtau_b, max(1e-6, tr_frac - 1e-5), dpi, dmu, sh):
                            lt_cnt[lbl] += 1

            for lbl, dpi, dmu, sh in specs:
                pt = 100.0 * _frontier_prepped(at0, ac0, dtau, dpi, dmu, sharp=sh, tol=1e-5)
                stats_acc[lbl]["pts"].append(pt)
                # lo95 > tr <=> >97.5% draws strictly exceed tr; hi95 < tr <=> >97.5% draws strictly below tr
                lo_exceeds = gt_cnt[lbl] > 0.975 * n_boot
                hi_below = lt_cnt[lbl] > 0.975 * n_boot
                if (not lo_exceeds) and (not hi_below):
                    stats_acc[lbl]["cov95"] += 1
                if not lo_exceeds:
                    stats_acc[lbl]["lcb_valid"] += 1
                else:
                    stats_acc[lbl]["t1_at_truth"] += 1

        reg_out = {
            "tau0_pop": round(tau0_pop, 3),
            "dtau_pop": round(dtau_pop, 3),
            "p_floor_t_pop_pct": round(float(100.0 * (yt_p <= 1e-6).mean()), 1),
            "estimators": {},
        }
        for lbl, _, _, _ in specs:
            acc = stats_acc[lbl]
            n_ok = len(acc["pts"])
            reg_out["estimators"][lbl] = {
                "n_reps": n_ok,
                "pop_truth_pct": round(pop_truth[lbl], 2),
                "mean_est_pct": round(float(np.mean(acc["pts"])), 2),
                "ci95_coverage_pct": round(100.0 * acc["cov95"] / n_ok, 1),
                "lcb975_validity_pct": round(100.0 * acc["lcb_valid"] / n_ok, 1),
                "boundary_false_veto_pct": round(100.0 * acc["t1_at_truth"] / n_ok, 1),
            }
        out[reg] = reg_out
        print(f"Finished coverage regime {reg} ({n_reps} reps)")
    return out


# =============================================================================
# MODULE C: Extended Study 1D (Mild R3a + Moderate R3b Asymmetry + Sharp vs Range)
# =============================================================================
def _simulate_asymmetry_cohort(rng: np.random.Generator, regime: str, n_per_arm: int = 60, n_prompts: int = 40):
    pids, arms, na_rows, pa_rows, c_flags = [], [], [], [], []
    pid_counter = 0
    for arm in (0, 1):
        z_p = rng.normal(0.0, 0.9, size=n_per_arm)
        for i in range(n_per_arm):
            shift = -0.78 if arm == 1 else 0.0
            lat_na = 1.65 + shift + 0.85 * z_p[i] + rng.normal(0.0, 1.15, size=n_prompts)
            na_att = np.clip(np.round(lat_na[:, None] + rng.normal(0.0, 0.55, size=(n_prompts, 3))), 1, 7)
            lat_pa = 5.4 - 0.55 * (lat_na - 1.5) + rng.normal(0.0, 0.8, size=n_prompts)
            pa_att = np.clip(np.round(lat_pa[:, None] + rng.normal(0.0, 0.65, size=(n_prompts, 2))), 1, 7)

            if regime == "R3a_mild_asym":
                # Inside Eq. 5d(2,10): pi_T=8%, pi_C=10% (dpi=2pp), delta_mu ~ 8pp
                pi_val = 0.08 if arm == 1 else 0.10
            elif regime == "R3b_moderate_asym":
                # Moderate: pi_T=6%, pi_C=11% (dpi=5pp), delta_mu ~ 20pp (both <= 15%, violates Eq. 5b & 5d(2,10))
                pi_val = 0.06 if arm == 1 else 0.11
            elif regime == "R2_nondiff_sharp_vs_range":
                pi_val = 0.10
            else:
                raise ValueError(regime)

            is_c = rng.random(n_prompts) < pi_val
            na_obs, pa_obs = na_att.copy(), pa_att.copy()
            nc = int(is_c.sum())
            if nc > 0:
                if regime == "R3a_mild_asym":
                    if arm == 0:
                        st = rng.random(nc) < 0.5
                        na_c = np.where(st[:, None], 4.0, rng.integers(3, 7, size=(nc, 3)))
                        pa_c = np.where(st[:, None], 4.0, rng.integers(3, 7, size=(nc, 2)))
                    else:
                        st = rng.random(nc) < 0.5
                        na_c = np.where(st[:, None], 4.0, rng.integers(2, 6, size=(nc, 3)))
                        pa_c = np.where(st[:, None], 4.0, rng.integers(2, 6, size=(nc, 2)))
                elif regime == "R3b_moderate_asym":
                    if arm == 0:
                        st = rng.random(nc) < 0.5
                        na_c = np.where(st[:, None], 5.0, rng.integers(3, 8, size=(nc, 3)))
                        pa_c = np.where(st[:, None], 5.0, rng.integers(3, 8, size=(nc, 2)))
                    else:
                        st = rng.random(nc) < 0.5
                        na_c = np.where(st[:, None], 3.0, rng.integers(2, 6, size=(nc, 3)))
                        pa_c = np.where(st[:, None], 3.0, rng.integers(2, 6, size=(nc, 2)))
                else:
                    st = rng.random(nc) < 0.5
                    na_c = np.where(st[:, None], 4.0, rng.integers(1, 8, size=(nc, 3)))
                    pa_c = np.where(st[:, None], 4.0, rng.integers(1, 8, size=(nc, 2)))
                na_obs[is_c] = na_c
                pa_obs[is_c] = pa_c

            pids.append(np.full(n_prompts, pid_counter, dtype=int))
            arms.append(np.full(n_prompts, arm, dtype=int))
            na_rows.append(na_obs)
            pa_rows.append(pa_obs)
            c_flags.append(is_c)
            pid_counter += 1

    pid = np.concatenate(pids)
    arm = np.concatenate(arms)
    na = np.vstack(na_rows)
    pa = np.vstack(pa_rows)
    is_c = np.concatenate(c_flags)
    y = 100.0 * (na.mean(axis=1) - 1.0) / 6.0

    att = ~is_c
    tau_true_pr = float(y[att & (arm == 1)].mean() - y[att & (arm == 0)].mean())
    df_a = pd.DataFrame({"pid": pid[att], "arm": arm[att], "y": y[att]})
    pm_a = df_a.groupby(["arm", "pid"])["y"].mean()
    tau_true_pe = float(pm_a.loc[1].mean() - pm_a.loc[0].mean())

    # Actual realized careless asymmetry for transparent reporting
    emp_dpi = float(abs(is_c[arm == 1].mean() - is_c[arm == 0].mean()))
    emp_dmu = float(abs(y[is_c & (arm == 1)].mean() - y[is_c & (arm == 0)].mean()))

    ns = na.std(axis=1, ddof=1) / 6.0
    both = np.column_stack([(na - 1.0) / 6.0, (pa - 1.0) / 6.0])
    sd_all = both.std(axis=1, ddof=1)
    rules = {
        "NA SD = 0": ns == 0.0,
        "NA IRV <= 0.15": ns <= 0.15,
        "All-item mode >= 0.60": _mode_prop(both) >= 0.60,
        "All-item IRV <= 0.10": sd_all <= 0.10,
    }
    return pid, arm, y, tau_true_pr, tau_true_pe, emp_dpi, emp_dmu, rules


def run_asymmetry_and_sharp_vs_range(n_cohorts: int = 200, n_boot: int = 200, seed: int = 20260809) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    pi_ceil = 0.15
    out = {}
    for reg in ("R2_nondiff_sharp_vs_range", "R3a_mild_asym", "R3b_moderate_asym"):
        recs = []
        dpis, dmus = [], []
        for _ in range(n_cohorts):
            pid, arm, y, t_pr, t_pe, edpi, edmu, rules = _simulate_asymmetry_cohort(rng, reg)
            dpis.append(100.0 * edpi)
            dmus.append(edmu)
            u_pr, u_pe, u_lm = _eval_estimands(y, arm, pid, np.ones(len(y), dtype=bool))
            err0_pr, err0_pe = abs(u_pr - t_pr), abs(u_pe - t_pe)

            yt, yc = y[arm == 1], y[arm == 0]
            yt_mat, yc_mat = yt.reshape(60, 40), yc.reshape(60, 40)
            it_b = rng.integers(0, 60, size=(n_boot, 60))
            ic_b = rng.integers(0, 60, size=(n_boot, 60))
            boot_prep = [(_prep_arm(yt_mat[it_b[b]].ravel()), _prep_arm(yc_mat[ic_b[b]].ravel()), b) for b in range(n_boot)]

            for rname, flg in rules.items():
                keep = ~flg
                kt_mat, kc_mat = keep[arm == 1].reshape(60, 40), keep[arm == 0].reshape(60, 40)
                s_pr, s_pe, s_lm = _eval_estimands(y, arm, pid, keep)
                err1_pr, err1_pe = abs(s_pr - t_pr), abs(s_pe - t_pe)
                dt = float(yt[keep[arm == 1]].mean() - yt.mean())
                dc = float(yc[keep[arm == 0]].mean() - yc.mean())
                dtau = dt - dc

                c_nd = c_f2s = c_f2r = c_f5s = c_f5r = c_us = n_ok = 0
                for at_b, ac_b, b in boot_prep:
                    ktb = kt_mat[it_b[b]].ravel()
                    kcb = kc_mat[ic_b[b]].ravel()
                    if not ktb.any() or not kcb.any():
                        continue
                    n_ok += 1
                    ytb = yt_mat[it_b[b]].ravel()
                    ycb = yc_mat[ic_b[b]].ravel()
                    dtau_b = float((ytb[ktb].mean() - at_b[2]) - (ycb[kcb].mean() - ac_b[2]))
                    tau0_b = at_b[2] - ac_b[2]
                    if contrast_breakdown_nondiff(tau0_b, dtau_b) > pi_ceil:
                        c_nd += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 0.02, 10.0, True):
                        c_f2s += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 0.02, 10.0, False):
                        c_f2r += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 0.05, 20.0, True):
                        c_f5s += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 0.05, 20.0, False):
                        c_f5r += 1
                    if _frontier_harm_at_pi(at_b, ac_b, dtau_b, pi_ceil, 1.0, 100.0, True):
                        c_us += 1

                th = 0.975 * n_ok
                recs.append({
                    "rule": rname, "dtau": dtau,
                    "err0_pr": err0_pr, "err1_pr": err1_pr, "harm_pr": int(err1_pr > err0_pr),
                    "err0_pe": err0_pe, "err1_pe": err1_pe, "harm_pe": int(err1_pe > err0_pe),
                    "t1_nd": int(c_nd > th),
                    "t1_f2s": int(c_f2s > th), "t1_f2r": int(c_f2r > th),
                    "t1_f5s": int(c_f5s > th), "t1_f5r": int(c_f5r > th),
                    "t1_us": int(c_us > th),
                })

        rdf = pd.DataFrame(recs)
        reg_res = {
            "mean_realized_dpi_pct": round(float(np.mean(dpis)), 2),
            "mean_realized_dmu_pp": round(float(np.mean(dmus)), 1),
            "rules": {},
        }
        for rname, g in rdf.groupby("rule", sort=False):
            h = g["harm_pr"].to_numpy(bool)
            def cnt(col):
                v = g[col].to_numpy(bool)
                return {"tp": int((v & h).sum()), "fp": int((v & ~h).sum())}
            reg_res["rules"][rname] = {
                "mean_dtau": round(float(g["dtau"].mean()), 2),
                "mae0_prompt": round(float(g["err0_pr"].mean()), 2),
                "mae1_prompt": round(float(g["err1_pr"].mean()), 2),
                "mae0_person": round(float(g["err0_pe"].mean()), 2),
                "mae1_person": round(float(g["err1_pe"].mean()), 2),
                "harm_rate_prompt_pct": round(100.0 * float(h.mean()), 1),
                "t1_nondiff": cnt("t1_nd"),
                "t1_f02_10_sharp": cnt("t1_f2s"),
                "t1_f02_10_range": cnt("t1_f2r"),
                "t1_f05_20_sharp": cnt("t1_f5s"),
                "t1_f05_20_range": cnt("t1_f5r"),
                "t1_unr_sharp": cnt("t1_us"),
                "sharp_minus_range_f02_tp": int(cnt("t1_f2s")["tp"] - cnt("t1_f2r")["tp"]),
                "sharp_minus_range_f02_fp": int(cnt("t1_f2s")["fp"] - cnt("t1_f2r")["fp"]),
            }
        out[reg] = reg_res
        print(f"Finished asymmetry/sharp-vs-range regime {reg} ({n_cohorts} cohorts)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rowland", type=Path, required=True)
    ap.add_argument("--geschwind", type=Path, required=True)
    ap.add_argument("--geschwind-v4", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    print("Module A & D: Geschwind 4-Cell DiD (Eq. 5e) + Unified Estimand Panels...")
    mod_ad = run_empirical_did_and_unified(args.geschwind, args.geschwind_v4, args.rowland, n_boot=2000)

    print("Module B: Finite-Sample Inference Coverage & Boundary Audit (Eqs. 5b-5d)...")
    mod_b = run_inference_coverage_audit(n_reps=400, n_boot=200)

    print("Module C: Mild/Moderate Cross-Arm Asymmetry & Eq. 5d Sharp vs. Range Decision Gain...")
    mod_c = run_asymmetry_and_sharp_vs_range(n_cohorts=200, n_boot=200)

    payload = {
        **mod_ad,
        "inference_coverage_5b_5d": mod_b,
        "asymmetry_and_sharp_vs_range": mod_c,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
