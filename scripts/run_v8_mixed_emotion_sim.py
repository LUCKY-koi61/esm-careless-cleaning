#!/usr/bin/env python3
"""
V8.0 Direct Mixed-Emotion Construct Validation (Simulation):
Extends Study 2 mixed_emotion cohorts (exact same SeedSequence([20261218, rep]) DGP as V3-V7)
to evaluate direct mixed-emotion co-activation estimands (Larsen et al., 2017, Emotion):
  - MIN(PA, NA) mixed-emotion intensity (0-100 POMP scale)
  - Simultaneous co-occurrence prevalence P(PA >= tau & NA >= tau) at tau in {33.33, 50.0, 66.67}
alongside mean NA, within-person PA-NA correlation, AR(1) inertia, and trait correlation.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3_simulations import simulate_cohort, get_flags, eval_person_estimands

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def eval_mixed_constructs(na, pa, keep, lo, hi):
    N = na.shape[0]
    rng_s = hi - lo
    na_pct = np.where(keep, 100.0 * (na.mean(axis=-1) - lo) / rng_s, np.nan)
    pa_pct = np.where(keep, 100.0 * (pa.mean(axis=-1) - lo) / rng_s, np.nan)
    min_pn = np.fmin(na_pct, pa_pct)
    c33 = np.where(keep, ((na_pct >= 100.0 / 3.0) & (pa_pct >= 100.0 / 3.0)).astype(float) * 100.0, np.nan)
    c50 = np.where(keep, ((na_pct >= 50.0) & (pa_pct >= 50.0)).astype(float) * 100.0, np.nan)
    c67 = np.where(keep, ((na_pct >= 200.0 / 3.0) & (pa_pct >= 200.0 / 3.0)).astype(float) * 100.0, np.nan)

    # Person-weighted means (minimum 4 retained prompts, matching eval_person_estimands)
    cnt = np.isfinite(na_pct).sum(axis=(1, 2))
    ok = cnt >= 4
    def pm(arr):
        vals = np.nanmean(arr[ok], axis=(1, 2))
        return float(np.nanmean(vals)) if len(vals) else np.nan
    return {
        "min_pana": pm(min_pn),
        "cooccur_33": pm(c33),
        "cooccur_50": pm(c50),
        "cooccur_67": pm(c67),
    }


def main():
    t0 = time.time()
    configs = [
        ("benchmark_5pt_4x4", 4, 4, 1.0, 5.0, False, False),
        ("vas_100_4x4", 4, 4, 0.0, 100.0, False, False),
        ("short_5pt_3x2", 3, 2, 1.0, 5.0, False, False),
        ("mixed_emotion", 4, 4, 1.0, 5.0, True, False),
        ("fatigue_nonstat", 4, 4, 1.0, 5.0, False, True),
    ]
    cr_rates = [0.00, 0.05, 0.10, 0.20]
    reps = 120
    rows = []

    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([20261218, rep]))
        for scen, jna, jpa, lo, hi, mix, fat in configs:
            for cr in cr_rates:
                c_na, c_pa, o_na, o_pa, is_cr, is_mix, trait = simulate_cohort(
                    rng, 200, 10, 5, jna, jpa, lo, hi, -1.35, cr, cr_mode="mixed5", mixed_emo=mix, fatigue=fat
                )
                if scen != "mixed_emotion":
                    continue
                full_keep = np.ones(is_cr.shape, dtype=bool)
                truth_p = eval_person_estimands(c_na, c_pa, full_keep, trait, lo, hi)
                truth_m = eval_mixed_constructs(c_na, c_pa, full_keep, lo, hi)
                flags, _ = get_flags(o_na, o_pa, lo, hi)
                att_mx = (~is_cr) & is_mix

                for m_nm, flg in flags.items():
                    keep = ~flg
                    est_p = eval_person_estimands(o_na, o_pa, keep, trait, lo, hi)
                    est_m = eval_mixed_constructs(o_na, o_pa, keep, lo, hi)
                    rows.append({
                        "rep": rep, "cr_rate": cr, "method": m_nm,
                        "fpr_mixed": float(flg[att_mx].mean()) if att_mx.any() else np.nan,
                        "true_min_pana": truth_m["min_pana"],
                        "true_cooccur_50": truth_m["cooccur_50"],
                        "true_cooccur_67": truth_m["cooccur_67"],
                        "b_mean_na": est_p["mean_na"] - truth_p["mean_na"],
                        "sq_mean_na": (est_p["mean_na"] - truth_p["mean_na"]) ** 2,
                        "b_r_pana": est_p["r_pana"] - truth_p["r_pana"],
                        "sq_r_pana": (est_p["r_pana"] - truth_p["r_pana"]) ** 2,
                        "b_min_pana": est_m["min_pana"] - truth_m["min_pana"],
                        "sq_min_pana": (est_m["min_pana"] - truth_m["min_pana"]) ** 2,
                        "b_c33": est_m["cooccur_33"] - truth_m["cooccur_33"],
                        "sq_c33": (est_m["cooccur_33"] - truth_m["cooccur_33"]) ** 2,
                        "b_c50": est_m["cooccur_50"] - truth_m["cooccur_50"],
                        "sq_c50": (est_m["cooccur_50"] - truth_m["cooccur_50"]) ** 2,
                        "b_c67": est_m["cooccur_67"] - truth_m["cooccur_67"],
                        "sq_c67": (est_m["cooccur_67"] - truth_m["cooccur_67"]) ** 2,
                    })

    df = pd.DataFrame(rows)
    agg = df.groupby(["cr_rate", "method"], sort=True).agg(
        fpr_mixed=("fpr_mixed", "mean"),
        true_min_pana=("true_min_pana", "mean"),
        true_c50=("true_cooccur_50", "mean"),
        true_c67=("true_cooccur_67", "mean"),
        rmse_mean_na=("sq_mean_na", lambda s: float(np.sqrt(s.mean()))),
        rmse_r_pana=("sq_r_pana", lambda s: float(np.sqrt(s.mean()))),
        bias_min_pana=("b_min_pana", "mean"),
        rmse_min_pana=("sq_min_pana", lambda s: float(np.sqrt(s.mean()))),
        bias_c33=("b_c33", "mean"),
        rmse_c33=("sq_c33", lambda s: float(np.sqrt(s.mean()))),
        bias_c50=("b_c50", "mean"),
        rmse_c50=("sq_c50", lambda s: float(np.sqrt(s.mean()))),
        bias_c67=("b_c67", "mean"),
        rmse_c67=("sq_c67", lambda s: float(np.sqrt(s.mean()))),
    ).reset_index()
    agg.to_csv(OUT / "v8_mixed_emotion_sim.csv", index=False)
    print(f"DONE in {time.time()-t0:.1f}s")
    sub = agg[agg["cr_rate"] == 0.10][["method", "fpr_mixed", "rmse_mean_na", "rmse_r_pana", "bias_min_pana", "rmse_min_pana", "bias_c50", "rmse_c50", "bias_c67", "rmse_c67"]]
    print("\n=== MIXED EMOTION SCENARIO (10% CR) — DIRECT CONSTRUCT METRICS (Larsen et al., 2017) ===")
    print(sub.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

if __name__ == "__main__":
    main()
