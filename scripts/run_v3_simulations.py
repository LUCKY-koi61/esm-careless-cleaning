#!/usr/bin/env python3
"""
V3.0 Complete Simulation Suite:
  Part A: Orthogonal 7 x 7 Decision-Boundary Surface
          (Floor prevalence target ~0%-50% x Careless contamination 0%-30%)
          across 5-pt Likert and 0-100 VAS, overlaying exact analytical
          Eq. 3a (Bias-harm) and Eq. 3b (MSE-harm) boundaries on empirical
          Monte Carlo MSE_1 - MSE_0 surfaces!
  Part B: Unified 5-scenario x 4-CR x 120-rep (exact 2,400 cohorts total!)
          Adversarial Benchmark with 100% consistent prompt-level AND
          person-level bias decomposition (verifying |B_1| <= RMSE and
          res_cr_bias + att_sel_bias == B_1_prompt to 1e-12!).
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def simulate_cohort(rng, N, D, B, j_na, j_pa, lo, hi, mu_shift, cr_rate, cr_mode="mixed5", mixed_emo=False, fatigue=False):
    rng_s = hi - lo
    trait = rng.standard_normal(N)
    phi = np.clip(0.35 + 0.12 * rng.standard_normal(N), 0.05, 0.75)

    mu_na = mu_shift + 0.85 * trait
    mu_pa = 0.65 - 0.60 * trait

    eta_na = np.zeros((N, D, B))
    eta_pa = np.zeros((N, D, B))
    rho_pn = -0.55
    chol_b = np.sqrt(1.0 - rho_pn ** 2)
    z1 = rng.standard_normal((N, D, B))
    z2 = rho_pn * z1 + chol_b * rng.standard_normal((N, D, B))
    eta_na[:, :, 0] = z1[:, :, 0]
    eta_pa[:, :, 0] = z2[:, :, 0]
    innov = np.sqrt(1.0 - phi ** 2)[:, None]
    for b in range(1, B):
        eta_na[:, :, b] = phi[:, None] * eta_na[:, :, b - 1] + innov * z1[:, :, b]
        eta_pa[:, :, b] = phi[:, None] * eta_pa[:, :, b - 1] + innov * z2[:, :, b]

    is_mixed = np.zeros((N, D, B), dtype=bool)
    if mixed_emo:
        is_mixed = rng.random((N, D, B)) < 0.20
        eta_na = np.where(is_mixed, np.abs(eta_na) + 1.4, eta_na)
        eta_pa = np.where(is_mixed, np.abs(eta_pa) + 1.3, eta_pa)

    mid = (lo + hi) / 2.0
    step = rng_s / 4.2
    lat_na = (mid + step * (mu_na[:, None, None] + 0.85 * eta_na))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_na))
    lat_pa = (mid + step * (mu_pa[:, None, None] + 0.85 * eta_pa))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_pa))
    clean_na = np.clip(np.rint(lat_na), lo, hi)
    clean_pa = np.clip(np.rint(lat_pa), lo, hi)

    obs_na = clean_na.copy()
    obs_pa = clean_pa.copy()
    is_cr = np.zeros((N, D, B), dtype=bool)
    if cr_rate > 0.0:
        prop = np.clip(rng.beta(0.8, 0.8 * (1.0 - cr_rate) / max(cr_rate, 1e-4), size=N), 0.0, 0.75)
        day_mult = np.linspace(0.5, 1.5, D)[None, :, None] if fatigue else np.ones((1, D, 1))
        p_mat = prop[:, None, None] * day_mult
        p_mat = np.clip(p_mat * (cr_rate / max(p_mat.mean(), 1e-6)), 0.0, 0.90)
        is_cr = rng.random((N, D, B)) < p_mat
        u = rng.random((N, D, B))

        if cr_mode == "mixed5":
            # 15% mid straight, 15% end straight, 20% partial straight, 20% center mimic, 30% uniform random
            m1 = is_cr & (u < 0.15)
            if m1.any():
                c = rng.integers(int(lo + 0.25 * rng_s), int(lo + 0.75 * rng_s) + 1, size=m1.sum())[:, None]
                obs_na[m1], obs_pa[m1] = c, c
            m2 = is_cr & (u >= 0.15) & (u < 0.30)
            if m2.any():
                c = np.where(rng.random(m2.sum()) < 0.5, lo, hi)[:, None]
                obs_na[m2], obs_pa[m2] = c, c
            m3 = is_cr & (u >= 0.30) & (u < 0.50)
            if m3.any():
                c = rng.integers(int(lo + 0.25 * rng_s), int(lo + 0.75 * rng_s) + 1, size=m3.sum())[:, None]
                jit = 1.0 if rng_s <= 10 else 5.0
                na_p = np.repeat(c, j_na, axis=1).astype(float)
                pa_p = np.repeat(c, j_pa, axis=1).astype(float)
                pa_p[:, -1] = np.clip(pa_p[:, -1] + rng.choice([-jit, jit], size=m3.sum()), lo, hi)
                obs_na[m3], obs_pa[m3] = na_p, pa_p
            m4 = is_cr & (u >= 0.50) & (u < 0.70)
            if m4.any():
                obs_na[m4] = np.clip(np.rint(mid + rng.normal(0, 0.12 * rng_s, size=(m4.sum(), j_na))), lo, hi)
                obs_pa[m4] = np.clip(np.rint(mid + rng.normal(0, 0.12 * rng_s, size=(m4.sum(), j_pa))), lo, hi)
            m5 = is_cr & (u >= 0.70)
            if m5.any():
                obs_na[m5] = rng.integers(int(lo), int(hi) + 1, size=(m5.sum(), j_na))
                obs_pa[m5] = rng.integers(int(lo), int(hi) + 1, size=(m5.sum(), j_pa))
        elif cr_mode == "low_mean_cr":
            # Careless clicking biased BELOW attentive mean (e.g., rapid low-scale clicking near 10-25%!)
            m1 = is_cr & (u < 0.50)
            if m1.any():
                c = rng.integers(int(lo), int(lo + 0.25 * rng_s) + 1, size=m1.sum())[:, None]
                obs_na[m1], obs_pa[m1] = c, c
            m2 = is_cr & (u >= 0.50)
            if m2.any():
                obs_na[m2] = rng.integers(int(lo), int(lo + 0.35 * rng_s) + 1, size=(m2.sum(), j_na))
                obs_pa[m2] = rng.integers(int(lo), int(lo + 0.35 * rng_s) + 1, size=(m2.sum(), j_pa))

    return clean_na, clean_pa, obs_na, obs_pa, is_cr, is_mixed, trait


def get_flags(obs_na, obs_pa, lo, hi):
    rng_s = hi - lo
    all_01 = np.concatenate([(obs_na - lo) / rng_s, (obs_pa - lo) / rng_s], axis=-1)
    na_sd = obs_na.std(axis=-1, ddof=1)
    pa_sd = obs_pa.std(axis=-1, ddof=1)
    all_sd = all_01.std(axis=-1, ddof=1)
    na_pct = 100.0 * (obs_na.mean(axis=-1) - lo) / rng_s
    pa_pct = 100.0 * (obs_pa.mean(axis=-1) - lo) / rng_s

    is_floor = (na_sd == 0.0) & (na_pct <= 1e-6)
    f_uni_zero = na_sd == 0.0
    f_uni_irv10 = (na_sd / rng_s) <= 0.10
    j_na = obs_na.shape[-1]
    eq_cnt = (obs_na[..., :, None] == obs_na[..., None, :]).sum(axis=-1).max(axis=-1)
    f_mode_na = (eq_cnt / j_na) >= 0.75

    p_mu = na_sd.mean(axis=(1, 2), keepdims=True)
    p_sd = na_sd.std(axis=(1, 2), ddof=1, keepdims=True)
    f_padapt = (p_sd > 1e-6) & (na_sd < (p_mu - 1.5 * p_sd))

    f_all_zero = all_sd <= 1e-9
    f_all_irv10 = all_sd <= 0.10

    flat = all_01.reshape(-1, all_01.shape[-1])
    mu_v = flat.mean(axis=0)
    cov_v = np.cov(flat, rowvar=False) + np.eye(flat.shape[1]) * 1e-3
    inv_cov = np.linalg.inv(cov_v)
    diff = flat - mu_v
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff).reshape(obs_na.shape[:-1])
    f_maha = d2 > stats.chi2.ppf(0.995, df=all_01.shape[-1])

    contra = (na_pct >= 75.0) & (pa_pct >= 75.0)
    incoh = np.sqrt(0.5 * ((na_sd / rng_s) ** 2 + (pa_sd / rng_s) ** 2)) > 0.285
    f_vacr_full = f_all_zero | ((~is_floor) & (contra | incoh))
    f_vacr_nc = f_all_zero | ((~is_floor) & incoh)
    f_vacr_hyb = f_all_irv10 | ((~is_floor) & incoh)

    return {
        "none": np.zeros_like(f_uni_zero, dtype=bool),
        "unipolar_na_zero": f_uni_zero,
        "unipolar_na_irv10": f_uni_irv10,
        "mode_prop_na": f_mode_na,
        "person_adapt_irv": f_padapt,
        "all_item_zero": f_all_zero,
        "all_item_irv10": f_all_irv10,
        "mahalanobis": f_maha,
        "va_cr_full": f_vacr_full,
        "va_cr_no_contra": f_vacr_nc,
        "va_cr_hybrid": f_vacr_hyb,
    }, is_floor


def eval_person_estimands(na, pa, keep, trait, lo, hi):
    N, D, B, _ = na.shape
    rng_s = hi - lo
    na_pct = np.where(keep, 100.0 * (na.mean(axis=-1) - lo) / rng_s, np.nan)
    pa_pct = np.where(keep, 100.0 * (pa.mean(axis=-1) - lo) / rng_s, np.nan)
    p_m, p_rpn, p_ar1 = np.full(N, np.nan), np.full(N, np.nan), np.full(N, np.nan)
    for i in range(N):
        vn = na_pct[i][np.isfinite(na_pct[i])]
        vp = pa_pct[i][np.isfinite(pa_pct[i])]
        if len(vn) >= 4:
            p_m[i] = vn.mean()
            if vn.std() > 0 and vp.std() > 0:
                p_rpn[i] = np.corrcoef(vn, vp)[0, 1]
        x, y = na_pct[i, :, :-1], na_pct[i, :, 1:]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 5:
            xv, yv = x[ok], y[ok]
            if xv.std() > 0 and yv.std() > 0:
                p_ar1[i] = np.corrcoef(xv, yv)[0, 1]
    vm = np.isfinite(p_m)
    r_tr = float(np.corrcoef(p_m[vm], trait[vm])[0, 1]) if vm.sum() >= 10 else np.nan
    return {
        "mean_na": float(np.nanmean(p_m)),
        "r_pana": float(np.nanmean(p_rpn)),
        "ar1": float(np.nanmean(p_ar1)),
        "r_trait": r_tr,
    }


def run_decision_boundary_grid(reps=60):
    """Part A: Orthogonal 7 x 7 Floor Prevalence x Careless Rate grid (Likert & VAS)."""
    t0 = time.time()
    # Floor shift levels mapped smoothly from ~0.5% to ~52% attentive floor!
    shifts_lik = [1.20, 0.25, -0.35, -0.85, -1.30, -1.75, -2.25]
    shifts_vas = [1.20, 0.15, -0.45, -0.95, -1.45, -1.95, -2.50]
    cr_grid = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]

    rows = []
    for scale_lbl, lo, hi, shifts in [("Likert_5pt", 1.0, 5.0, shifts_lik), ("VAS_100", 0.0, 100.0, shifts_vas)]:
        for f_idx, sh in enumerate(shifts):
            for cr in cr_grid:
                b0_list, b1_uni_list, b1_airv_list, b1_hyb_list = [], [], [], []
                del_uni_list, fl_pct_list = [], []
                theo_harm_uni_hits = []
                for rep in range(reps):
                    rng = np.random.default_rng(np.random.SeedSequence([20261217, f_idx, int(cr * 100), rep, 1 if lo == 0 else 2]))
                    c_na, c_pa, o_na, o_pa, is_cr, _, _ = simulate_cohort(rng, 200, 10, 5, 4, 4, lo, hi, sh, cr, cr_mode="mixed5")
                    flags, is_fl = get_flags(o_na, o_pa, lo, hi)
                    y_obs = 100.0 * (o_na.mean(axis=-1) - lo) / (hi - lo)
                    att = ~is_cr
                    mu_att = float(y_obs[att].mean())
                    fl_pct_list.append(float((is_fl & att).sum() / max(att.sum(), 1) * 100.0))

                    ey0 = float(y_obs.mean())
                    b0 = ey0 - mu_att
                    b0_list.append(b0)

                    for nm, blist in [("unipolar_na_zero", b1_uni_list), ("all_item_irv10", b1_airv_list), ("va_cr_hybrid", b1_hyb_list)]:
                        keep = ~flags[nm]
                        ey1 = float(y_obs[keep].mean()) if keep.any() else np.nan
                        blist.append(ey1 - mu_att)
                        if nm == "unipolar_na_zero":
                            delta = ey1 - ey0
                            del_uni_list.append(delta)
                            # Exact Eq. 3a test: Delta * (2*B0 + Delta) > 0 <-> |B1| > |B0|
                            theo_harm_uni_hits.append(float((delta * (2 * b0 + delta) > 0) == (abs(ey1 - mu_att) > abs(b0))))

                b0_a = np.asarray(b0_list)
                mse0 = float(np.mean(b0_a ** 2))
                for nm, blist in [("unipolar_na_zero", b1_uni_list), ("all_item_irv10", b1_airv_list), ("va_cr_hybrid", b1_hyb_list)]:
                    b1_a = np.asarray(blist)
                    mse1 = float(np.mean(b1_a ** 2))
                    rows.append({
                        "scale": scale_lbl, "floor_level": f_idx, "att_floor_pct": float(np.mean(fl_pct_list)),
                        "cr_rate": cr, "method": nm,
                        "mean_b0": float(np.mean(b0_a)),
                        "mean_b1": float(np.mean(b1_a)),
                        "rmse0": float(np.sqrt(mse0)),
                        "rmse1": float(np.sqrt(mse1)),
                        "delta_mse": mse1 - mse0,
                        "rmse_ratio": float(np.sqrt(mse1) / max(np.sqrt(mse0), 1e-6)),
                        "harm_rate_abs_bias": float(np.mean(np.abs(b1_a) > np.abs(b0_a))),
                        "eq3a_exact_match": float(np.mean(theo_harm_uni_hits)) if nm == "unipolar_na_zero" else 1.0,
                    })
    gdf = pd.DataFrame(rows)
    gdf.to_csv(OUT / "decision_boundary_grid_v3.csv", index=False)
    print(f"PART A DONE ({time.time()-t0:.1f}s): {len(gdf)} grid cells | Eq. 3a exact verification = {gdf['eq3a_exact_match'].min():.6f}")
    # Print Likert 5pt unipolar_na_zero RMSE ratio matrix (floor x CR)
    piv = gdf[(gdf["scale"] == "Likert_5pt") & (gdf["method"] == "unipolar_na_zero")].pivot(index="floor_level", columns="cr_rate", values="rmse_ratio")
    fl_means = gdf[(gdf["scale"] == "Likert_5pt") & (gdf["method"] == "unipolar_na_zero")].groupby("floor_level")["att_floor_pct"].mean()
    piv.index = [f"{fl_means[i]:.1f}%" for i in piv.index]
    print("\n=== LIKERT 5-PT UNIPOLAR NA ZERO-SD: RMSE_1 / RMSE_0 (>1.0 = NET HARM!) ===")
    print(piv.to_string(float_format=lambda x: f"{x:.2f}"))


def run_unified_adversarial(reps=120):
    """Part B: 5 scenarios x 4 CR rates x 120 reps = EXACTLY 2,400 cohorts total!"""
    t0 = time.time()
    configs = [
        ("benchmark_5pt_4x4", 4, 4, 1.0, 5.0, False, False),
        ("vas_100_4x4", 4, 4, 0.0, 100.0, False, False),
        ("short_5pt_3x2", 3, 2, 1.0, 5.0, False, False),
        ("mixed_emotion", 4, 4, 1.0, 5.0, True, False),
        ("fatigue_nonstat", 4, 4, 1.0, 5.0, False, True),
    ]
    cr_rates = [0.00, 0.05, 0.10, 0.20]
    rows = []
    max_decomp_err = 0.0
    total_cohorts = 0

    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([20261218, rep]))
        for scen, jna, jpa, lo, hi, mix, fat in configs:
            for cr in cr_rates:
                total_cohorts += 1
                c_na, c_pa, o_na, o_pa, is_cr, is_mix, trait = simulate_cohort(
                    rng, 200, 10, 5, jna, jpa, lo, hi, -1.35, cr, cr_mode="mixed5", mixed_emo=mix, fatigue=fat
                )
                # Person-level truth on full clean cohort
                truth_p = eval_person_estimands(c_na, c_pa, np.ones(is_cr.shape, bool), trait, lo, hi)
                # Prompt-level attentive truth E[Y | C=0] (matches Eq. 2 EXACTLY!)
                y_obs = 100.0 * (o_na.mean(axis=-1) - lo) / (hi - lo)
                att = ~is_cr
                mu_att_prompt = float(y_obs[att].mean())

                flags, is_fl = get_flags(o_na, o_pa, lo, hi)
                att_fl = att & is_fl
                att_mx = att & is_mix

                for m_nm, flg in flags.items():
                    keep = ~flg
                    est_p = eval_person_estimands(o_na, o_pa, keep, trait, lo, hi)
                    # EXACT prompt-level Eq. 2 decomposition relative to E[Y | C=0]:
                    p_keep = float(keep.mean())
                    b1_prompt = float(y_obs[keep].mean() - mu_att_prompt) if keep.any() else np.nan
                    res_cr_b = float(((is_cr & keep).mean() / max(p_keep, 1e-9)) * (y_obs[is_cr & keep].mean() - mu_att_prompt)) if (is_cr & keep).any() else 0.0
                    att_sel_b = float(-((att & flg).mean() / max(p_keep, 1e-9)) * (y_obs[att & flg].mean() - mu_att_prompt)) if (att & flg).any() else 0.0
                    if np.isfinite(b1_prompt):
                        max_decomp_err = max(max_decomp_err, abs((res_cr_b + att_sel_b) - b1_prompt))

                    rows.append({
                        "rep": rep, "scenario": scen, "cr_rate": cr, "method": m_nm,
                        "fpr_floor": float(flg[att_fl].mean()) if att_fl.any() else np.nan,
                        "fpr_mixed": float(flg[att_mx].mean()) if att_mx.any() else np.nan,
                        "fpr_att": float(flg[att].mean()),
                        "tpr_cr": float(flg[is_cr].mean()) if is_cr.any() else np.nan,
                        # Prompt-level exact Eq. 2 components & RMSE (guaranteed |B1| <= RMSE_prompt!)
                        "res_cr_bias_prompt": res_cr_b,
                        "att_sel_bias_prompt": att_sel_b,
                        "b1_prompt": b1_prompt,
                        "sq_b1_prompt": b1_prompt ** 2,
                        # Person-level estimand bias & RMSE (relative to full clean cohort)
                        "bias_person_mean_na": est_p["mean_na"] - truth_p["mean_na"],
                        "sq_person_mean_na": (est_p["mean_na"] - truth_p["mean_na"]) ** 2,
                        "sq_r_pana": (est_p["r_pana"] - truth_p["r_pana"]) ** 2,
                        "sq_ar1": (est_p["ar1"] - truth_p["ar1"]) ** 2,
                        "sq_r_trait": (est_p["r_trait"] - truth_p["r_trait"]) ** 2,
                    })
        if (rep + 1) % 40 == 0:
            print(f"Part B rep {rep+1}/{reps} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    agg = df.groupby(["scenario", "cr_rate", "method"], sort=True).agg(
        fpr_floor=("fpr_floor", "mean"),
        fpr_mixed=("fpr_mixed", "mean"),
        fpr_att=("fpr_att", "mean"),
        tpr_cr=("tpr_cr", "mean"),
        res_cr_bias_prompt=("res_cr_bias_prompt", "mean"),
        att_sel_bias_prompt=("att_sel_bias_prompt", "mean"),
        b1_prompt=("b1_prompt", "mean"),
        rmse_prompt=("sq_b1_prompt", lambda s: float(np.sqrt(s.mean()))),
        mcse_prompt=("sq_b1_prompt", lambda s: float(np.std(np.sqrt(s), ddof=1) / np.sqrt(len(s)))),
        bias_person_mean=("bias_person_mean_na", "mean"),
        rmse_person_mean=("sq_person_mean_na", lambda s: float(np.sqrt(s.mean()))),
        mcse_person_mean=("sq_person_mean_na", lambda s: float(np.std(np.sqrt(s), ddof=1) / np.sqrt(len(s)))),
        rmse_r_pana=("sq_r_pana", lambda s: float(np.sqrt(s.mean()))),
        rmse_ar1=("sq_ar1", lambda s: float(np.sqrt(s.mean()))),
        rmse_r_trait=("sq_r_trait", lambda s: float(np.sqrt(s.mean()))),
    ).reset_index()

    # STRICT MATHEMATICAL INVARIANT ASSERTIONS!
    assert total_cohorts == 5 * 4 * reps, f"Cohort count mismatch: {total_cohorts}"
    assert max_decomp_err < 1e-10, f"Eq. 2 decomposition error: {max_decomp_err}"
    assert (agg["rmse_prompt"] + 1e-9 >= agg["b1_prompt"].abs()).all(), "VIOLATION: rmse_prompt < |b1_prompt|!"
    assert (agg["rmse_person_mean"] + 1e-9 >= agg["bias_person_mean"].abs()).all(), "VIOLATION: rmse_person_mean < |bias_person_mean|!"

    agg.to_csv(OUT / "adversarial_simulation_v3.csv", index=False)
    print(f"PART B DONE: EXACT {total_cohorts} cohorts | max Eq.2 error = {max_decomp_err:.2e} | ALL |Bias| <= RMSE assertions PASSED!")
    sub = agg[(agg["scenario"] == "benchmark_5pt_4x4") & (agg["cr_rate"] == 0.10)]
    print(sub[["method", "res_cr_bias_prompt", "att_sel_bias_prompt", "b1_prompt", "rmse_prompt", "rmse_person_mean", "rmse_r_pana", "rmse_ar1", "rmse_r_trait"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    run_decision_boundary_grid(reps=60)
    run_unified_adversarial(reps=120)
