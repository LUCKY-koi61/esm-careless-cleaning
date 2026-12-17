#!/usr/bin/env python3
"""
V8.4 Study 2 Parameter Robustness Grid (36 Regimes x 30 Reps = 1,080 Cohorts):
Systematically varies:
  - Mixed-emotion prevalence: p_mix in {0.05, 0.10, 0.20, 0.30}
  - Baseline PA-NA innovation correlation: rho_pn in {-0.20, -0.50, -0.80}
  - Careless-responding composition (at 10% CR):
      * mixed5: 15% mid-straight, 15% end-straight, 20% partial, 20% center-mimic, 30% random
      * straight_dom: 40% mid-straight, 20% end-straight, 25% partial, 0% center-mimic, 15% random
      * random_dom: 15% mid-straight, 0% end-straight, 15% partial, 0% center-mimic, 70% random
Evaluates BOTH All-item IRV <= .10 (1-5 Likert) and All-item SD = 0 (≡ SD <= .05 on 1-5 Likert)
as well as Unipolar NA SD = 0 for opposing-direction estimand dissociation!
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3_simulations import eval_person_estimands
from run_v8_mixed_emotion_sim import eval_mixed_constructs

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def sim_param_cohort(rng, p_mix, rho_pn, cr_profile, cr_rate=0.10, lo=1.0, hi=5.0):
    N, D, B, j_na, j_pa = 200, 10, 5, 4, 4
    rng_s = hi - lo
    trait = rng.standard_normal(N)
    phi = np.clip(0.35 + 0.12 * rng.standard_normal(N), 0.05, 0.75)
    mu_na = -1.35 + 0.85 * trait
    mu_pa = 0.65 - 0.60 * trait

    eta_na = np.zeros((N, D, B))
    eta_pa = np.zeros((N, D, B))
    chol_b = np.sqrt(1.0 - rho_pn ** 2)
    z1 = rng.standard_normal((N, D, B))
    z2 = rho_pn * z1 + chol_b * rng.standard_normal((N, D, B))
    eta_na[:, :, 0] = z1[:, :, 0]
    eta_pa[:, :, 0] = z2[:, :, 0]
    innov = np.sqrt(1.0 - phi ** 2)[:, None]
    for b in range(1, B):
        eta_na[:, :, b] = phi[:, None] * eta_na[:, :, b - 1] + innov * z1[:, :, b]
        eta_pa[:, :, b] = phi[:, None] * eta_pa[:, :, b - 1] + innov * z2[:, :, b]

    is_mixed = rng.random((N, D, B)) < p_mix
    eta_na = np.where(is_mixed, np.abs(eta_na) + 1.4, eta_na)
    eta_pa = np.where(is_mixed, np.abs(eta_pa) + 1.3, eta_pa)

    mid = (lo + hi) / 2.0
    step = rng_s / 4.2
    lat_na = (mid + step * (mu_na[:, None, None] + 0.85 * eta_na))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_na))
    lat_pa = (mid + step * (mu_pa[:, None, None] + 0.85 * eta_pa))[:, :, :, None] + 0.45 * step * rng.standard_normal((N, D, B, j_pa))
    clean_na = np.clip(np.rint(lat_na), lo, hi)
    clean_pa = np.clip(np.rint(lat_pa), lo, hi)
    obs_na, obs_pa = clean_na.copy(), clean_pa.copy()

    prop = np.clip(rng.beta(0.8, 0.8 * (1.0 - cr_rate) / cr_rate, size=N), 0.0, 0.75)
    p_mat = np.clip(prop[:, None, None] * (cr_rate / max(prop.mean(), 1e-6)), 0.0, 0.90)
    is_cr = rng.random((N, D, B)) < p_mat
    u = rng.random((N, D, B))

    # Cumulative cutoffs: (mid_str, end_str, partial_str, center_mimic, uniform_rand)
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

    return clean_na, clean_pa, obs_na, obs_pa, trait


def main():
    t0 = time.time()
    p_mix_grid = [0.05, 0.10, 0.20, 0.30]
    rho_grid = [-0.20, -0.50, -0.80]
    cr_profiles = ["mixed5", "straight_dom", "random_dom"]
    reps = 30
    rows = []

    for c_idx, cr_p in enumerate(cr_profiles):
        for r_idx, rho in enumerate(rho_grid):
            for m_idx, pmx in enumerate(p_mix_grid):
                errs = {k: [] for k in ["none", "irv10", "sd0", "uni_na0"]}
                for rep in range(reps):
                    rng = np.random.default_rng(np.random.SeedSequence([20260804, c_idx, r_idx, m_idx, rep]))
                    c_na, c_pa, o_na, o_pa, trait = sim_param_cohort(rng, pmx, rho, cr_p)
                    fk = np.ones((200, 10, 5), bool)
                    tp = eval_person_estimands(c_na, c_pa, fk, trait, 1.0, 5.0)
                    tm = eval_mixed_constructs(c_na, c_pa, fk, 1.0, 5.0)
                    all01 = np.concatenate([(o_na - 1.0) / 4.0, (o_pa - 1.0) / 4.0], axis=-1)
                    asd = all01.std(axis=-1, ddof=1)
                    nsd = ((o_na - 1.0) / 4.0).std(axis=-1, ddof=1)
                    masks = {"none": fk, "irv10": ~(asd <= 0.10), "sd0": ~(asd <= 1e-9), "uni_na0": ~(nsd <= 1e-9)}
                    for k, mk in masks.items():
                        ep = eval_person_estimands(o_na, o_pa, mk, trait, 1.0, 5.0)
                        em = eval_mixed_constructs(o_na, o_pa, mk, 1.0, 5.0)
                        errs[k].append((ep["mean_na"] - tp["mean_na"], ep["r_pana"] - tp["r_pana"],
                                        em["min_pana"] - tm["min_pana"], em["cooccur_67"] - tm["cooccur_67"]))
                rmses = {k: np.sqrt((np.asarray(v) ** 2).mean(axis=0)) for k, v in errs.items()}
                # Opposing dissociation checks:
                # 1) IRV <= .10: improves Mean NA RMSE AND worsens r_wp RMSE
                irv_mean_rat = float(rmses["irv10"][0] / rmses["none"][0])
                irv_rwp_rat = float(rmses["irv10"][1] / rmses["none"][1])
                irv_c67_rat = float(rmses["irv10"][3] / rmses["none"][3])
                # 2) SD = 0 (= SD <= .05 on 1-5): improves Mean NA RMSE AND worsens r_wp RMSE
                sd0_mean_rat = float(rmses["sd0"][0] / rmses["none"][0])
                sd0_rwp_rat = float(rmses["sd0"][1] / rmses["none"][1])
                # 3) Unipolar NA SD = 0: worsens MIN(PA,NA) RMSE AND improves r_wp RMSE (mirror!)
                uni_min_rat = float(rmses["uni_na0"][2] / rmses["none"][2])
                uni_rwp_rat = float(rmses["uni_na0"][1] / rmses["none"][1])
                rows.append({
                    "cr_profile": cr_p, "rho_pn": rho, "p_mix": pmx,
                    "irv_mean_ratio": round(irv_mean_rat, 3),
                    "irv_rwp_ratio": round(irv_rwp_rat, 3),
                    "irv_c67_ratio": round(irv_c67_rat, 3),
                    "irv_opposing": bool(irv_mean_rat < 1.0 and irv_rwp_rat > 1.0),
                    "sd0_mean_ratio": round(sd0_mean_rat, 3),
                    "sd0_rwp_ratio": round(sd0_rwp_rat, 3),
                    "sd0_opposing": bool(sd0_mean_rat < 1.0 and sd0_rwp_rat > 1.0),
                    "uni_min_ratio": round(uni_min_rat, 3),
                    "uni_rwp_ratio": round(uni_rwp_rat, 3),
                    "uni_mirror_opposing": bool(uni_min_rat > 1.0 and uni_rwp_rat < 1.0),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "v8_4_sim_robustness_36.csv", index=False)

    summary = {
        "n_regimes": int(len(df)),
        "total_cohorts": int(len(df) * reps),
        "irv10_opposing_count": int(df["irv_opposing"].sum()),
        "irv10_opposing_pct": round(100.0 * float(df["irv_opposing"].mean()), 1),
        "irv10_mean_ratio_median": round(float(df["irv_mean_ratio"].median()), 3),
        "irv10_rwp_ratio_median": round(float(df["irv_rwp_ratio"].median()), 3),
        "irv10_rwp_ratio_range": [round(float(df["irv_rwp_ratio"].min()), 3), round(float(df["irv_rwp_ratio"].max()), 3)],
        "sd0_opposing_count": int(df["sd0_opposing"].sum()),
        "sd0_opposing_pct": round(100.0 * float(df["sd0_opposing"].mean()), 1),
        "uni_mirror_opposing_count": int(df["uni_mirror_opposing"].sum()),
        "uni_mirror_opposing_pct": round(100.0 * float(df["uni_mirror_opposing"].mean()), 1),
        "by_cr_profile": df.groupby("cr_profile").agg(
            irv_opp=("irv_opposing", "sum"),
            irv_mean_med=("irv_mean_ratio", "median"),
            irv_rwp_med=("irv_rwp_ratio", "median"),
            sd0_opp=("sd0_opposing", "sum"),
            uni_mir=("uni_mirror_opposing", "sum"),
        ).reset_index().to_dict("records"),
        "non_opposing_irv_regimes": df[~df["irv_opposing"]][["cr_profile", "rho_pn", "p_mix", "irv_mean_ratio", "irv_rwp_ratio"]].to_dict("records"),
    }
    (OUT / "v8_4_sim_robustness_36.json").write_text(json.dumps(summary, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s")
    print(json.dumps(summary, indent=2))
    print("\n=== FULL 36-REGIME TABLE ===")
    print(df[["cr_profile", "rho_pn", "p_mix", "irv_mean_ratio", "irv_rwp_ratio", "irv_opposing", "sd0_opposing", "uni_mirror_opposing"]].to_string(index=False))


if __name__ == "__main__":
    main()
