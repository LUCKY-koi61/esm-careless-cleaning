#!/usr/bin/env python3
"""V8.2 0-100 VAS Mixed-Emotion Benchmark: Published EMAeval All-item SD <= .05 vs Extended All-item IRV <= .10."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v3_simulations import simulate_cohort, eval_person_estimands
from run_v8_mixed_emotion_sim import eval_mixed_constructs

OUT = Path(__file__).resolve().parent.parent / "results"
res = {k: [] for k in ["none", "all_sd05", "all_irv10", "uni_na0"]}
for rep in range(120):
    rng = np.random.default_rng(np.random.SeedSequence([20261219, rep]))
    c_na, c_pa, o_na, o_pa, is_cr, is_mix, trait = simulate_cohort(
        rng, 200, 10, 5, 4, 4, 0.0, 100.0, -1.35, 0.10, cr_mode="mixed5", mixed_emo=True, fatigue=False
    )
    fk = np.ones(is_cr.shape, bool)
    tp = eval_person_estimands(c_na, c_pa, fk, trait, 0.0, 100.0)
    tm = eval_mixed_constructs(c_na, c_pa, fk, 0.0, 100.0)
    all01 = np.concatenate([o_na / 100.0, o_pa / 100.0], axis=-1)
    asd = all01.std(axis=-1, ddof=1)
    nsd = (o_na / 100.0).std(axis=-1, ddof=1)
    masks = {"none": fk, "all_sd05": ~(asd <= 0.05), "all_irv10": ~(asd <= 0.10), "uni_na0": ~(nsd <= 1e-9)}
    for k, m in masks.items():
        ep = eval_person_estimands(o_na, o_pa, m, trait, 0.0, 100.0)
        em = eval_mixed_constructs(o_na, o_pa, m, 0.0, 100.0)
        res[k].append((ep["mean_na"] - tp["mean_na"], em["min_pana"] - tm["min_pana"],
                       em["cooccur_67"] - tm["cooccur_67"], ep["r_pana"] - tp["r_pana"], ep["ar1"] - tp["ar1"]))

out = {}
for k, rows in res.items():
    a = np.asarray(rows)
    rmse = np.sqrt((a ** 2).mean(axis=0))
    bias = a.mean(axis=0)
    out[k] = {
        "rmse_mean_na": round(float(rmse[0]), 3), "rmse_min_pana": round(float(rmse[1]), 3),
        "bias_min_pana": round(float(bias[1]), 3), "rmse_c67": round(float(rmse[2]), 3),
        "bias_c67": round(float(bias[2]), 3), "rmse_r_pana": round(float(rmse[3]), 4),
        "rmse_ar1": round(float(rmse[4]), 4),
    }
OUT.write_text(json.dumps(out, indent=2))
print("SAVED v8_2_vas_sd05_sim.json:", json.dumps(out, indent=2))
