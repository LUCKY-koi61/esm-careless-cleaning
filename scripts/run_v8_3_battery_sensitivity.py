import os
#!/usr/bin/env python3
"""
V8.3 Within-Dataset Battery-Composition Sensitivity Experiment:
Holds exact same participants, exact same prompts, and exact same full-battery outcome variables
(mean NA and MIN(PA, NA)) 100% FIXED while systematically varying ONLY the item subset fed into
C/IER screening (33% PA-heavy -> 50% balanced -> 60% NA-heavy -> 67% NA-heavy -> 100% unipolar NA)
across:
  Part A: All 12 real multi-valence openESM cohorts with >=4 NA and >=4 PA items
  Part B: Both randomized trials (Geschwind 0010 & Rowland 0006), directly addressing
          Geschwind's original 7x7 (50% NA, excl. Relaxed) vs openESM 3x2 (60% NA) archive subset!
"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v8_1_unified_audit import load_verified_23_multivalence

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def compute_subset_flags(na01_sub, pa01_sub):
    arr = np.hstack([na01_sub, pa01_sub]) if pa01_sub.shape[1] > 0 else na01_sub
    sd = arr.std(axis=1, ddof=1)
    ar = np.round(arr, 4)
    k = ar.shape[1]
    eq = (ar[:, :, None] == ar[:, None, :]).sum(axis=2).max(axis=1)
    mode_p = eq / float(k)
    return {
        "mode60": mode_p >= 0.60 - 1e-9,
        "sd05": sd <= 0.05,
        "irv10": sd <= 0.10,
        "sd0": sd <= 1e-9,
    }


def sample_combos(n_na, n_pa, k_na, k_pa, max_c=10):
    na_c = list(itertools.combinations(range(n_na), k_na))
    pa_c = list(itertools.combinations(range(n_pa), k_pa)) if k_pa > 0 else [()]
    all_c = list(itertools.product(na_c, pa_c))
    if len(all_c) <= max_c:
        return all_c
    # Deterministic evenly spaced selection
    idx = np.linspace(0, len(all_c) - 1, max_c).round().astype(int)
    return [all_c[i] for i in idx]


def main():
    t0 = time.time()
    sources = load_verified_23_multivalence()
    elig = [s for s in sources if len(s["na_cols"]) >= 4 and len(s["pa_cols"]) >= 4]
    print(f"Eligible cohorts (>=4 NA and >=4 PA): {len(elig)}")

    # Part A: 12 real multi-valence cohorts
    configs = [
        ("33_pa_heavy_2x4", 2, 4, 33.3),
        ("50_balanced_4x4", 4, 4, 50.0),
        ("60_na_heavy_3x2", 3, 2, 60.0),
        ("67_na_heavy_4x2", 4, 2, 66.7),
        ("100_unipolar_4x0", 4, 0, 100.0),
    ]
    rows_a = []
    tot_n, tot_obs = 0, 0
    for s in elig:
        df = s["df"].copy()
        id_c, na_c, pa_c, lo, hi = s["id_col"], s["na_cols"], s["pa_cols"], s["lo"], s["hi"]
        for c in na_c + pa_c:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        sub = df.dropna(subset=na_c + pa_c).copy()
        ok = np.ones(len(sub), bool)
        for c in na_c + pa_c:
            ok &= (sub[c] >= lo - 1e-6) & (sub[c] <= hi + 1e-6)
        sub = sub[ok].copy()
        tot_n += int(sub[id_c].nunique())
        tot_obs += int(len(sub))

        na01 = (sub[na_c].to_numpy(float) - lo) / (hi - lo)
        pa01 = (sub[pa_c].to_numpy(float) - lo) / (hi - lo)
        # FIXED full-battery outcomes!
        y_full = 100.0 * na01.mean(axis=1)
        pa_full = 100.0 * pa01.mean(axis=1)
        min_full = np.fmin(y_full, pa_full)
        ey0 = float(y_full.mean())
        emin0 = float(min_full.mean())

        for cfg_nm, kna, kpa, share in configs:
            combos = sample_combos(na01.shape[1], pa01.shape[1], kna, kpa, max_c=10)
            m60_del, m60_dy, m60_dmin = [], [], []
            sd05_del, sd05_dy = [], []
            irv10_del, irv10_dy = [], []
            sd0_del, sd0_dy = [], []
            for na_ix, pa_ix in combos:
                fl = compute_subset_flags(na01[:, na_ix], pa01[:, pa_ix] if kpa > 0 else np.empty((len(sub), 0)))
                for key, dl, dyl, dml in [
                    ("mode60", m60_del, m60_dy, m60_dmin),
                    ("sd05", sd05_del, sd05_dy, None),
                    ("irv10", irv10_del, irv10_dy, None),
                    ("sd0", sd0_del, sd0_dy, None),
                ]:
                    f = fl[key]
                    dl.append(100.0 * float(f.mean()))
                    if (~f).sum() >= 5:
                        dyl.append(float(y_full[~f].mean() - ey0))
                        if dml is not None:
                            dml.append(float(min_full[~f].mean() - emin0))
            rows_a.append({
                "id": s["id"], "author": s["author"], "scale": s["scale"],
                "n_p": int(sub[id_c].nunique()), "n_obs": int(len(sub)),
                "config": cfg_nm, "na_share": share,
                "mode60_del_pct": round(float(np.mean(m60_del)), 2),
                "mode60_d_na": round(float(np.mean(m60_dy)), 2),
                "mode60_d_min": round(float(np.mean(m60_dmin)), 2),
                "sd05_del_pct": round(float(np.mean(sd05_del)), 2),
                "sd05_d_na": round(float(np.mean(sd05_dy)), 2),
                "irv10_del_pct": round(float(np.mean(irv10_del)), 2),
                "irv10_d_na": round(float(np.mean(irv10_dy)), 2),
                "sd0_del_pct": round(float(np.mean(sd0_del)), 2),
                "sd0_d_na": round(float(np.mean(sd0_dy)), 2),
            })

    dfa = pd.DataFrame(rows_a)
    dfa.to_csv(OUT / "v8_3_battery_sensitivity_12cohorts.csv", index=False)

    # Summary across 12 cohorts by config
    agg_a = dfa.groupby(["na_share", "config"], sort=True).agg(
        med_mode60_del=("mode60_del_pct", "median"),
        med_mode60_d_na=("mode60_d_na", "median"),
        med_mode60_d_min=("mode60_d_min", "median"),
        med_sd05_del=("sd05_del_pct", "median"),
        med_sd05_d_na=("sd05_d_na", "median"),
        med_irv10_del=("irv10_del_pct", "median"),
        med_irv10_d_na=("irv10_d_na", "median"),
        med_sd0_del=("sd0_del_pct", "median"),
        med_sd0_d_na=("sd0_d_na", "median"),
    ).reset_index()

    # Part B: Direct Within-RCT Battery-Composition Sensitivity (Geschwind 0010 & Rowland 0006)
    # B1. Geschwind (0010): post-treatment fixed 3-item NA outcome (worried, fearful, sad)
    g_ts = pd.read_csv(str(Path(os.environ.get("ESM_OPENESM_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "openesm"))) / "0010" / "0010_geschwind_ts.tsv"), sep="\t")
    g_st = pd.read_csv(str(Path(os.environ.get("ESM_OPENESM_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "openesm"))) / "0010" / "0010_geschwind_static.tsv"), sep="\t")
    g = g_ts.merge(g_st, on="id", how="left")
    gp = g[g["study_period"] == 1].dropna(subset=["worried", "fearful", "sad", "cheerful", "relaxed", "therapy"]).copy()
    g_na = (gp[["worried", "fearful", "sad"]].to_numpy(float) - 1.0) / 6.0
    g_pa = (gp[["cheerful", "relaxed"]].to_numpy(float) - 1.0) / 6.0
    g_y = 100.0 * g_na.mean(axis=1)  # FIXED 3-item NA outcome!
    gt_m = (gp["therapy"] == 1).to_numpy()
    gc_m = (gp["therapy"] == 0).to_numpy()
    g_tau0 = float(g_y[gt_m].mean() - g_y[gc_m].mean())

    g_configs = [
        ("50% balanced (2 NA + 2 PA; avg 3 NA pairs)", [(0, 1), (0, 2), (1, 2)], [(0, 1)]),
        ("60% NA-heavy (3 NA + 2 PA; openESM archive)", [(0, 1, 2)], [(0, 1)]),
        ("75% NA-heavy (3 NA + 1 PA; excl. Relaxed)", [(0, 1, 2)], [(0,)]),
        ("100% unipolar (3 NA + 0 PA; NA-only)", [(0, 1, 2)], [()]),
    ]
    g_rows = []
    for lbl, na_cs, pa_cs in g_configs:
        for rule in ("mode60", "sd0", "irv10"):
            dt_l, dc_l, dtau_l, delt_l, delc_l = [], [], [], [], []
            for nix in na_cs:
                for pix in pa_cs:
                    fl = compute_subset_flags(g_na[:, nix], g_pa[:, pix] if len(pix) else np.empty((len(gp), 0)))[rule]
                    ft, fc = fl[gt_m], fl[gc_m]
                    delt_l.append(100.0 * ft.mean())
                    delc_l.append(100.0 * fc.mean())
                    dt = float(g_y[gt_m][~ft].mean() - g_y[gt_m].mean())
                    dc = float(g_y[gc_m][~fc].mean() - g_y[gc_m].mean())
                    dt_l.append(dt); dc_l.append(dc); dtau_l.append(dt - dc)
            g_rows.append({
                "trial": "Geschwind (Post-tx, fixed 3-NA outcome)", "battery": lbl, "rule": rule,
                "del_t_pct": round(float(np.mean(delt_l)), 1), "del_c_pct": round(float(np.mean(delc_l)), 1),
                "delta_t": round(float(np.mean(dt_l)), 2), "delta_c": round(float(np.mean(dc_l)), 2),
                "delta_tau": round(float(np.mean(dtau_l)), 2),
            })

    # B2. Rowland (0006): 40-day fixed 4-item NA outcome
    r_ts = pd.read_csv(str(Path(os.environ.get("ESM_OPENESM_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "openesm"))) / "0006" / "0006_rowland_ts.tsv"), sep="\t")
    r_st = pd.read_csv(str(Path(os.environ.get("ESM_OPENESM_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "openesm"))) / "0006" / "0006_rowland_static.tsv"), sep="\t")
    r = r_ts.merge(r_st, on="id", how="left")
    rp = r.dropna(subset=["angry", "anxious", "depressed", "sad", "excited", "happy", "relaxed", "satisfied", "group"]).copy()
    r_na = rp[["angry", "anxious", "depressed", "sad"]].to_numpy(float) / 100.0
    r_pa = rp[["excited", "happy", "relaxed", "satisfied"]].to_numpy(float) / 100.0
    r_y = 100.0 * r_na.mean(axis=1)  # FIXED 4-item NA outcome!
    rt_m = (rp["group"] == 2).to_numpy()
    rc_m = (rp["group"] == 1).to_numpy()

    r_configs = [
        ("50% balanced (4 NA + 4 PA; full Rowland)", [(0, 1, 2, 3)], [(0, 1, 2, 3)]),
        ("60% NA-heavy (3 NA + 2 PA; avg subsets)", list(itertools.combinations(range(4), 3)), list(itertools.combinations(range(4), 2))[:4]),
        ("100% unipolar (4 NA + 0 PA; NA-only)", [(0, 1, 2, 3)], [()]),
    ]
    r_rows = []
    for lbl, na_cs, pa_cs in r_configs:
        for rule in ("mode60", "sd0", "irv10"):
            dt_l, dc_l, dtau_l, delt_l, delc_l = [], [], [], [], []
            for nix in na_cs:
                for pix in pa_cs:
                    fl = compute_subset_flags(r_na[:, nix], r_pa[:, pix] if len(pix) else np.empty((len(rp), 0)))[rule]
                    ft, fc = fl[rt_m], fl[rc_m]
                    delt_l.append(100.0 * ft.mean())
                    delc_l.append(100.0 * fc.mean())
                    dt = float(r_y[rt_m][~ft].mean() - r_y[rt_m].mean())
                    dc = float(r_y[rc_m][~fc].mean() - r_y[rc_m].mean())
                    dt_l.append(dt); dc_l.append(dc); dtau_l.append(dt - dc)
            r_rows.append({
                "trial": "Rowland (40-day, fixed 4-NA outcome)", "battery": lbl, "rule": rule,
                "del_t_pct": round(float(np.mean(delt_l)), 1), "del_c_pct": round(float(np.mean(delc_l)), 1),
                "delta_t": round(float(np.mean(dt_l)), 2), "delta_c": round(float(np.mean(dc_l)), 2),
                "delta_tau": round(float(np.mean(dtau_l)), 2),
            })

    rct_df = pd.DataFrame(g_rows + r_rows)
    rct_df.to_csv(OUT / "v8_3_rct_battery_sensitivity.csv", index=False)
    out_json = {
        "n_cohorts_part_a": len(elig), "total_n_part_a": tot_n, "total_obs_part_a": tot_obs,
        "part_a_medians": agg_a.to_dict("records"),
        "part_b_rct": rct_df.to_dict("records"),
    }
    (OUT / "v8_3_battery_sensitivity.json").write_text(json.dumps(out_json, indent=2))

    print(f"DONE in {time.time()-t0:.1f}s | Part A: {len(elig)} cohorts, N={tot_n:,}, prompts={tot_obs:,}")
    print("\n=== PART A: MEDIANS ACROSS 12 REAL COHORTS (SAME PARTICIPANTS, SAME PROMPTS, FIXED FULL OUTCOME!) ===")
    print(agg_a.to_string(index=False))
    print("\n=== PART B: WITHIN-RCT BATTERY-COMPOSITION SENSITIVITY (FIXED OUTCOME!) ===")
    print(rct_df[rct_df["rule"].isin(["mode60", "sd0", "irv10"])].to_string(index=False))

if __name__ == "__main__":
    main()
