#!/usr/bin/env python3
"""
V8.4 Fixed-Total-Item (K in {4, 5, 6, 8}) Deconfounded Battery-Composition Experiment:
Holds participants, prompts, full-battery outcomes, TOTAL ITEM COUNT K, and exact integer
Mode >= .60 match threshold ceil(0.60*K) STRICTLY FIXED inside each panel, isolating pure
NA-share effects with up to 100 random draws per cohort (+ 10 vs 100 vs 500 draw stability
audit on Wright's 17x9 = 299,880-combination battery!).
"""
import itertools, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_v8_1_unified_audit import load_verified_23_multivalence

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def draw_combos(rng, n_na, n_pa, k_na, k_pa, n_draws=100):
    tot = math.comb(n_na, k_na) * (math.comb(n_pa, k_pa) if k_pa > 0 else 1)
    if tot <= n_draws:
        na_c = list(itertools.combinations(range(n_na), k_na))
        pa_c = list(itertools.combinations(range(n_pa), k_pa)) if k_pa > 0 else [()]
        return list(itertools.product(na_c, pa_c)), True
    seen = set()
    out = []
    while len(out) < n_draws:
        na_ix = tuple(sorted(rng.choice(n_na, size=k_na, replace=False).tolist()))
        pa_ix = tuple(sorted(rng.choice(n_pa, size=k_pa, replace=False).tolist())) if k_pa > 0 else ()
        if (na_ix, pa_ix) not in seen:
            seen.add((na_ix, pa_ix))
            out.append((na_ix, pa_ix))
    return out, False


def eval_mode60_and_disp(na01_s, pa01_s, y_full, ey0, min_full, emin0):
    arr = np.hstack([na01_s, pa01_s]) if pa01_s.shape[1] > 0 else na01_s
    ar = np.round(arr, 4)
    k = ar.shape[1]
    eq = (ar[:, :, None] == ar[:, None, :]).sum(axis=2).max(axis=1)
    f_m60 = (eq / float(k)) >= 0.60 - 1e-9
    sd = arr.std(axis=1, ddof=1)
    f_sd05 = sd <= 0.05
    f_irv10 = sd <= 0.10
    f_sd0 = sd <= 1e-9

    def st(f):
        d = 100.0 * float(f.mean())
        if (~f).sum() < 5:
            return d, np.nan, np.nan
        return d, float(y_full[~f].mean() - ey0), float(min_full[~f].mean() - emin0)

    return st(f_m60), st(f_sd05), st(f_irv10), st(f_sd0)


def main():
    t0 = time.time()
    sources = load_verified_23_multivalence()
    # Pre-clean all 12 cohorts with >=4 NA and >=4 PA (plus note 7 cohorts have >=5 NA and >=5 PA for K=8!)
    clean = []
    for s in sources:
        if len(s["na_cols"]) < 4 or len(s["pa_cols"]) < 4:
            continue
        df = s["df"].copy()
        id_c, na_c, pa_c, lo, hi = s["id_col"], s["na_cols"], s["pa_cols"], s["lo"], s["hi"]
        for c in na_c + pa_c:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        sub = df.dropna(subset=na_c + pa_c).copy()
        ok = np.ones(len(sub), bool)
        for c in na_c + pa_c:
            ok &= (sub[c] >= lo - 1e-6) & (sub[c] <= hi + 1e-6)
        sub = sub[ok].copy()
        na01 = (sub[na_c].to_numpy(float) - lo) / (hi - lo)
        pa01 = (sub[pa_c].to_numpy(float) - lo) / (hi - lo)
        y_full = 100.0 * na01.mean(axis=1)
        pa_full = 100.0 * pa01.mean(axis=1)
        min_full = np.fmin(y_full, pa_full)
        clean.append({
            "id": s["id"], "author": s["author"], "scale": s["scale"],
            "n_p": int(sub[id_c].nunique()), "n_obs": int(len(sub)),
            "na01": na01, "pa01": pa01, "y_full": y_full, "ey0": float(y_full.mean()),
            "min_full": min_full, "emin0": float(min_full.mean()),
        })

    # Fixed-K panels (every panel holds K AND exact integer match count ceil(0.60*K) CONSTANT!)
    panels = [
        (4, 3, 75.0, [(2, 2, 50.0), (3, 1, 75.0), (4, 0, 100.0)]),
        (5, 3, 60.0, [(2, 3, 40.0), (3, 2, 60.0), (4, 1, 80.0)]),
        (6, 4, 66.7, [(2, 4, 33.3), (3, 3, 50.0), (4, 2, 66.7)]),
        (8, 5, 62.5, [(3, 5, 37.5), (4, 4, 50.0), (5, 3, 62.5)]),
    ]

    rows = []
    rng = np.random.default_rng(20260804)
    for K, req_m, eff_pct, specs in panels:
        for k_na, k_pa, na_sh in specs:
            for c in clean:
                if c["na01"].shape[1] < k_na or c["pa01"].shape[1] < k_pa:
                    continue
                combos, exact = draw_combos(rng, c["na01"].shape[1], c["pa01"].shape[1], k_na, k_pa, n_draws=100)
                m60_d, m60_dy, m60_dm = [], [], []
                sd05_d, sd05_dy, irv_d, irv_dy, sd0_d, sd0_dy = [], [], [], [], [], []
                for nix, pix in combos:
                    na_s = c["na01"][:, nix]
                    pa_s = c["pa01"][:, pix] if k_pa > 0 else np.empty((len(c["y_full"]), 0))
                    r_m, r_05, r_10, r_0 = eval_mode60_and_disp(na_s, pa_s, c["y_full"], c["ey0"], c["min_full"], c["emin0"])
                    m60_d.append(r_m[0]); m60_dy.append(r_m[1]); m60_dm.append(r_m[2])
                    sd05_d.append(r_05[0]); sd05_dy.append(r_05[1])
                    irv_d.append(r_10[0]); irv_dy.append(r_10[1])
                    sd0_d.append(r_0[0]); sd0_dy.append(r_0[1])
                rows.append({
                    "K": K, "req_matches": req_m, "eff_thresh_pct": eff_pct,
                    "k_na": k_na, "k_pa": k_pa, "na_share": na_sh,
                    "id": c["id"], "author": c["author"], "n_p": c["n_p"], "n_obs": c["n_obs"],
                    "n_combos": len(combos), "exact_enum": exact,
                    "m60_del": round(float(np.mean(m60_d)), 2),
                    "m60_del_sd": round(float(np.std(m60_d, ddof=1)) if len(m60_d) > 1 else 0.0, 2),
                    "m60_d_na": round(float(np.mean(m60_dy)), 2),
                    "m60_d_min": round(float(np.mean(m60_dm)), 2),
                    "sd05_del": round(float(np.mean(sd05_d)), 2),
                    "sd05_d_na": round(float(np.mean(sd05_dy)), 2),
                    "irv10_del": round(float(np.mean(irv_d)), 2),
                    "irv10_d_na": round(float(np.mean(irv_dy)), 2),
                    "sd0_del": round(float(np.mean(sd0_d)), 2),
                    "sd0_d_na": round(float(np.mean(sd0_dy)), 2),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "v8_4_fixed_k_battery_by_cohort.csv", index=False)

    agg = df.groupby(["K", "req_matches", "eff_thresh_pct", "k_na", "k_pa", "na_share"], sort=True).agg(
        n_cohorts=("id", "nunique"),
        tot_n=("n_p", "sum"),
        tot_obs=("n_obs", "sum"),
        med_m60_del=("m60_del", "median"),
        med_m60_d_na=("m60_d_na", "median"),
        med_m60_d_min=("m60_d_min", "median"),
        med_sd05_del=("sd05_del", "median"),
        med_sd05_d_na=("sd05_d_na", "median"),
        med_irv10_del=("irv10_del", "median"),
        med_irv10_d_na=("irv10_d_na", "median"),
        med_sd0_del=("sd0_del", "median"),
        med_sd0_d_na=("sd0_d_na", "median"),
    ).reset_index()
    agg.to_csv(OUT / "v8_4_fixed_k_battery_summary.csv", index=False)

    # Stability audit on Wright (0064: 17 NA x 9 PA = 299,880 4x4 combinations!) across 10, 100, and 500 draws!
    w = [c for c in clean if c["id"] == "0064"][0]
    wright_stab = []
    for k_na, k_pa in [(4, 4), (5, 3)]:
        for n_d in (10, 100, 500):
            rng_w = np.random.default_rng(20260804 + n_d)
            combos, _ = draw_combos(rng_w, w["na01"].shape[1], w["pa01"].shape[1], k_na, k_pa, n_draws=n_d)
            ds, dys = [], []
            for nix, pix in combos:
                rm, _, _, _ = eval_mode60_and_disp(w["na01"][:, nix], w["pa01"][:, pix], w["y_full"], w["ey0"], w["min_full"], w["emin0"])
                ds.append(rm[0]); dys.append(rm[1])
            wright_stab.append({
                "subset": f"{k_na}x{k_pa}", "n_draws": n_d,
                "mean_del": round(float(np.mean(ds)), 2), "se_del": round(float(np.std(ds, ddof=1) / np.sqrt(n_d)), 2),
                "mean_d_na": round(float(np.mean(dys)), 3), "se_d_na": round(float(np.std(dys, ddof=1) / np.sqrt(n_d)), 3),
            })

    summary = {"fixed_k_summary": agg.to_dict("records"), "wright_stability": wright_stab}
    (OUT / "v8_4_fixed_k_battery.json").write_text(json.dumps(summary, indent=2))

    print(f"DONE in {time.time()-t0:.1f}s")
    print("\n=== FIXED-TOTAL-ITEM K DECONFOUNDED SUMMARY (IDENTICAL K & IDENTICAL INTEGER THRESHOLD WITHIN EACH PANEL!) ===")
    print(agg[["K", "req_matches", "k_na", "k_pa", "na_share", "n_cohorts", "med_m60_del", "med_m60_d_na", "med_m60_d_min", "med_irv10_d_na", "med_sd0_d_na"]].to_string(index=False))
    print("\n=== WRIGHT (17x9 = 299,880 COMBOS) MONTE CARLO DRAW STABILITY (10 vs 100 vs 500 DRAWS) ===")
    print(pd.DataFrame(wright_stab).to_string(index=False))


if __name__ == "__main__":
    main()
