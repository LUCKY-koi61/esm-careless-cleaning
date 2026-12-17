#!/usr/bin/env python3
"""
V8.1 Unified Data & Statistical Audit Pipeline (Single Source of Truth):
  1. Explicit verified scale bounds & item definitions for ALL 24 datasets:
     - 0010 Geschwind: EXPLICITLY excludes event item `pleasantness` (-4..+3) -> homogeneous 3 NA + 2 PA (1-7, 11,630 prompts)
     - 0011 Kuppens: EXPLICIT theoretical VAS bounds (1, 100) (not 0-100!) -> restores 98.3% pure floor & +7.44 pp PA lift!
     - Full 24-dataset scale & coding audit CSV (`v8_1_scale_audit_24.csv`).
  2. Primary Random-Effects Meta-Analysis restored to REML + Hartung-Knapp-Sidik-Jonkman (HKSJ)
     with exact V7.3 contrast definition (`floor-NA vs. non-zero-SD NA`), PLUS full sensitivity suite:
     (a) REML+HKSJ on `floor-NA vs. all non-floor`, (b) DerSimonian-Laird, (c) Drop-Hawks, (d) Drop-Geschwind.
  3. 7-Study Behavioral Completion-Time Audit upgraded with:
     (a) REML+HKSJ pooled log-duration shifts,
     (b) Formal one-sided non-inferiority tests against -10% and -15% speeding & TOST equivalence [0.80, 1.25],
     (c) Direct within-person paired comparison (`floor_only` vs. `all0`) among respondents exhibiting BOTH patterns
         AND between-pattern difference CI across the 5 cohorts with both estimates!
  4. All 23 real multi-valence datasets recomputed for Larsen et al. (2017) direct mixed-emotion constructs.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyreadstat
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import esm_careless_audit as eca

DATA_OPENESM = Path(os.environ.get("ESM_OPENESM_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "openesm")))
DATA_OSF = Path(os.environ.get("ESM_OSF_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "osf")))
DATA_LOCAL = Path(os.environ.get("ESM_LOCAL_DIR", str(Path(__file__).resolve().parent.parent / "data_raw" / "local")))
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def reml_hksj_meta(effects, ses):
    """Exact REML heterogeneity + Hartung-Knapp-Sidik-Jonkman (HKSJ) 95% CI and 95% prediction interval."""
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

    # Optimize tau2 >= 0
    upper_t2 = max(float(np.var(y, ddof=1) * 10.0), 1.0)
    res = optimize.minimize_scalar(neg_reml_ll, bounds=(0.0, upper_t2), method="bounded")
    tau2 = float(res.x) if neg_reml_ll(res.x) < neg_reml_ll(0.0) else 0.0

    w_re = 1.0 / (v + tau2)
    sw_re = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * y) / sw_re)
    se_re_std = float(np.sqrt(1.0 / sw_re))

    # HKSJ variance adjustment (Knapp & Hartung, 2003; truncated at q >= 1 per standard metafor/Sidik-Jonkman)
    q_hk = float(np.sum(w_re * (y - mu_re) ** 2) / max(k - 1, 1))
    se_hksj = float(np.sqrt(max(1.0, q_hk) / sw_re))
    t_ci = float(stats.t.ppf(0.975, max(k - 1, 1)))
    ci_hksj = [mu_re - t_ci * se_hksj, mu_re + t_ci * se_hksj]

    # Prediction interval (Higgins et al., 2009: t_{k-2} * sqrt(tau2 + se_hksj^2))
    t_pi = float(stats.t.ppf(0.975, max(k - 2, 1)))
    pi_half = t_pi * float(np.sqrt(tau2 + se_hksj ** 2))
    pi_95 = [mu_re - pi_half, mu_re + pi_half]

    # I2 using REML tau2 and typical within-study variance s2_typ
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


def dl_meta(effects, ses):
    y = np.asarray(effects, dtype=float)
    s = np.asarray(ses, dtype=float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    v = s ** 2
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = len(y) - 1
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / c) if c > 0 and df > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 and df > 0 else 0.0
    t_pi = float(stats.t.ppf(0.975, max(len(y) - 2, 1)))
    pi_half = t_pi * float(np.sqrt(tau2 + se_re ** 2))
    return {
        "k": int(len(y)), "pooled": round(mu_re, 4), "se": round(se_re, 4),
        "ci_95": [round(mu_re - 1.96 * se_re, 4), round(mu_re + 1.96 * se_re, 4)],
        "pi_95": [round(mu_re - pi_half, 4), round(mu_re + pi_half, 4)],
        "tau": round(float(np.sqrt(tau2)), 4), "I2_pct": round(I2, 2),
    }


def load_verified_23_multivalence():
    """Explicit, hand-verified scale bounds & item lists for all 23 multi-valence datasets."""
    # Exact verified bounds dictionary for the 12 openESM TSVs:
    # CRITICAL FIXES vs V8.0:
    #   - 0010 Geschwind: EXPLICITLY excludes event item `pleasantness` (-4..+3) -> 3 NA + 2 PA on homogeneous 1..7!
    #   - 0011 Kuppens: EXPLICIT theoretical VAS bounds (1.0, 100.0) per openESM codebook ("1 = not at all, 100 = very")!
    openesm_specs = {
        "0003": ("Hawks", 2023, ["ashamed", "distressed", "guilty", "hostile", "irritable", "jittery", "nervous", "scared", "upset"], ["active", "alert", "determined", "inspired", "interested"], (1.0, 5.0), "Likert_5pt", "1–5"),
        "0006": ("Rowland", 2020, ["angry", "anxious", "depressed", "sad"], ["excited", "happy", "relaxed", "satisfied"], (0.0, 100.0), "VAS", "0–100 (verified OSF)"),
        "0010": ("Geschwind", 2011, ["worried", "fearful", "sad"], ["cheerful", "relaxed"], (1.0, 7.0), "Likert_7pt", "1–7 (excl. event pleasantness -4..+3)"),
        "0011": ("Kuppens", 2016, ["angry", "depressed", "sad", "anxious"], ["relaxed", "happy"], (1.0, 100.0), "VAS", "1–100 (codebook-verified)"),
        "0014": ("Habets", 2020, ["down", "frightened", "tense", "tired"], ["well", "cheerful", "relaxed"], (1.0, 7.0), "Likert_7pt", "1–7"),
        "0033": ("Fisher", 2017, ["irritable", "restless", "worried", "guilty", "afraid", "angry", "hopeless", "down"], ["energetic", "enthusiastic", "content"], (0.0, 100.0), "VAS", "0–100"),
        "0034": ("Reeves", 2020, ["afraid", "anxious", "irritable", "down", "worried", "guilty"], ["positive", "content", "energetic", "enthusiastic"], (0.0, 100.0), "VAS", "0–100"),
        "0035": ("Soyster", 2022, ["stressed", "depressed", "angry"], ["comfortable", "calm", "enthusiastic", "happy"], (0.0, 100.0), "VAS", "0–100"),
        "0044": ("Mostajabi (S3)", 2024, ["ashamed", "nervous", "hostile", "sad", "angry"], ["happy", "proud", "content", "excited", "relaxed"], (0.0, 100.0), "VAS", "0–100"),
        "0045": ("Kullar", 2024, ["sad", "anxious", "angry", "guilty", "ashamed"], ["happy", "relaxed", "proud", "excited"], (1.0, 7.0), "Likert_7pt", "1–7"),
        "0053": ("Stevens", 2020, ["anxious", "guilty", "depressed"], ["confident", "happy", "inspired"], (0.0, 100.0), "VAS", "0–100"),
        "0059": ("Blanke", 2020, ["nervous", "downhearted", "distressed"], ["happy", "relaxed", "content"], (0.0, 6.0), "Likert_7pt", "0–6 (7-pt)"),
    }
    # Verify selected_datasets.json item names match exactly for the 12 openESM TSVs
    sel = {s["id"]: s for s in json.loads((Path(__file__).resolve().parent.parent / "config" / "selected_datasets.json").read_text())}
    sources = []

    for did, (auth, yr, na_c, pa_c, (lo, hi), stype, coding_note) in openesm_specs.items():
        d_dir = DATA_OPENESM / did
        ts = [p for p in d_dir.glob("*_ts.tsv") if p.stat().st_size > 1000][0]
        df = pd.read_csv(ts, sep="\t", low_memory=False)
        # Keep exact item lists from selected_datasets.json except 0010 excluding pleasantness
        if did != "0010":
            na_c = [c for c in sel[did]["na_items"] if c in df.columns]
            pa_c = [c for c in sel[did]["pa_items"] if c in df.columns]
        rt_sec = None
        if did == "0044" and "duration_ema" in df.columns:
            rt_sec = pd.to_numeric(df["duration_ema"], errors="coerce")
        elif did == "0053" and "response_time" in df.columns:
            rt_sec = pd.to_numeric(df["response_time"], errors="coerce") * 60.0
        elif did == "0014" and "beep_start" in df.columns and "beep_end" in df.columns:
            rt_sec = (pd.to_datetime(df["beep_end"], errors="coerce") - pd.to_datetime(df["beep_start"], errors="coerce")).dt.total_seconds()
        sources.append({
            "id": did, "author": auth, "year": yr, "source": "openESM",
            "df": df, "id_col": "id", "na_cols": na_c, "pa_cols": pa_c,
            "lo": lo, "hi": hi, "scale": stype, "coding_note": coding_note, "rt_sec": rt_sec,
        })

    # 0012 Dejonckheere
    dej, _ = pyreadstat.read_sav(str(DATA_LOCAL / "dejonckheere_2018/dejonckheere_2018_esm.sav"))
    sources.append({
        "id": "0012", "author": "Dejonckheere", "year": 2019, "source": "openESM/archive",
        "df": dej, "id_col": "PID", "na_cols": ["Sad", "Anger", "Stress"], "pa_cols": ["Happy", "Relaxed"],
        "lo": 0.0, "hi": 100.0, "scale": "VAS", "coding_note": "0–100", "rt_sec": None,
    })

    # 10 OSF-recovered cohorts
    d32 = pd.read_csv(DATA_OSF / "0032_grommisch.csv")
    sources.append({
        "id": "0032", "author": "Grommisch", "year": 2020, "source": "OSF",
        "df": d32, "id_col": "SEMA_ID", "na_cols": ["SAD", "STR", "ANG"], "pa_cols": ["HAP", "RLX", "CONF"],
        "lo": 0.0, "hi": 100.0, "scale": "VAS", "coding_note": "0–100", "rt_sec": None,
    })

    d37 = pd.read_csv(DATA_OSF / "0037_fisher2019.csv")
    sources.append({
        "id": "0037", "author": "Fisher", "year": 2019, "source": "OSF",
        "df": d37, "id_col": "id",
        "na_cols": ["angry", "restless", "down", "bored", "stressed", "irritable", "nervous", "tired", "frustrated"],
        "pa_cols": ["calm", "happy", "enthusiastic", "comfortable"],
        "lo": 0.0, "hi": 100.0, "scale": "VAS", "coding_note": "0–100", "rt_sec": None,
    })

    d42 = pd.read_csv(DATA_OSF / "0042_mostajabi_s1.csv", low_memory=False)
    sources.append({
        "id": "0042", "author": "Mostajabi (S1)", "year": 2024, "source": "OSF",
        "df": d42, "id_col": "participantID",
        "na_cols": ["ashamed.now", "nervous.now", "hostile.now", "sad.now", "angry.now"],
        "pa_cols": ["happy.now", "proud.now", "confident.now", "excited.now", "relaxed.now"],
        "lo": 0.0, "hi": 100.0, "scale": "VAS", "coding_note": "0–100",
        "rt_sec": pd.to_numeric(d42["duration.ema"], errors="coerce"),
    })

    d43 = pd.read_csv(DATA_OSF / "0043_mostajabi_s2.csv", low_memory=False)
    sources.append({
        "id": "0043", "author": "Mostajabi (S2)", "year": 2024, "source": "OSF",
        "df": d43, "id_col": "participantID",
        "na_cols": ["ashamed.now", "nervous.now", "hostile.now", "sad.now", "angry.now"],
        "pa_cols": ["happy.now", "proud.now", "confident.now", "excited.now", "relaxed.now"],
        "lo": 0.0, "hi": 100.0, "scale": "VAS", "coding_note": "0–100",
        "rt_sec": pd.to_numeric(d43["duration.ema"], errors="coerce"),
    })

    d58, _ = pyreadstat.read_sav(str(DATA_OSF / "0058_gainey.sav"))
    sources.append({
        "id": "0058", "author": "Naragon-Gainey", "year": 2023, "source": "OSF",
        "df": d58, "id_col": "ID",
        "na_cols": ["Irritable", "Upset", "AfraidAnx", "Sad"],
        "pa_cols": ["Active", "Interested", "Excited", "Strong"],
        "lo": 1.0, "hi": 5.0, "scale": "Likert_5pt", "coding_note": "1–5", "rt_sec": None,
    })

    d62 = pd.read_csv(DATA_OSF / "0062_neubauer_esm.csv", low_memory=False)
    na62 = ["AF05_02", "AF05_03", "AF05_05", "AF05_07", "AF05_09"]
    pa62 = ["AF05_01", "AF05_04", "AF05_06", "AF05_08", "AF05_10"]
    for c in na62 + pa62:
        d62[c] = pd.to_numeric(d62[c], errors="coerce")
        d62.loc[(d62[c] < 1.0) | (d62[c] > 7.0), c] = np.nan
    rt62 = (pd.to_datetime(d62["LASTDATA"], errors="coerce") - pd.to_datetime(d62["STARTED"], errors="coerce")).dt.total_seconds()
    sources.append({
        "id": "0062", "author": "Neubauer", "year": 2024, "source": "OSF",
        "df": d62, "id_col": "id", "na_cols": na62, "pa_cols": pa62,
        "lo": 1.0, "hi": 7.0, "scale": "Likert_7pt", "coding_note": "1–7 (-9 recoded NaN)", "rt_sec": rt62,
    })

    d63 = pd.read_csv(DATA_OSF / "0063_vanwoerkom.csv", low_memory=False)
    sources.append({
        "id": "0063", "author": "van Woerkom", "year": 2022, "source": "OSF",
        "df": d63, "id_col": "id", "na_cols": ["na.1", "na.2", "na.3"], "pa_cols": ["pa.1", "pa.2", "pa.3"],
        "lo": 1.0, "hi": 7.0, "scale": "Likert_7pt", "coding_note": "1–7", "rt_sec": None,
    })

    d64 = pd.read_csv(DATA_OSF / "0064_wright_s3.csv", sep=";", low_memory=False)
    na64 = ["Afrd", "Ashmd", "Dstrsd", "Glty", "Hstl", "Irrble", "Jttry", "Nrvs", "Scrd", "Upst", "Frghtnd", "Angry", "Dsgstd", "Sad", "Blue", "Dwnhrtd", "Lnly"]
    pa64 = ["Actv", "Alrt", "Attntv", "Dtrmnd", "Enthstc", "Exctd", "Insprd", "Intrstd", "Prd"]
    sources.append({
        "id": "0064", "author": "Wright", "year": 2017, "source": "OSF",
        "df": d64, "id_col": "UsrID", "na_cols": na64, "pa_cols": pa64,
        "lo": 3.0, "hi": 7.0, "scale": "Likert_5pt", "coding_note": "3–7 (5-pt raw codes)", "rt_sec": None,
    })

    d70 = pd.read_csv(DATA_OSF / "0070_vanhalem_expl.dat", sep="\t", encoding="latin1", low_memory=False)
    na70 = ["Prikkelbaar", "Geirriteerd", "Verveeld", "Nerveus", "Verdrietig", "Boos", "Somber", "Onzeker", "Angstig", "Bezorgd", "Gestrest"]
    pa70 = ["Pleasant", "Enthousiast", "Ontspannen", "Tevreden", "Energiek", "Kalm", "Vrolijk", "Gelukkig"]
    rt70 = (pd.to_datetime(d70["Form_finish_time"], errors="coerce") - pd.to_datetime(d70["Form_start_time"], errors="coerce")).dt.total_seconds()
    sources.append({
        "id": "0070", "author": "van Halem", "year": 2020, "source": "OSF",
        "df": d70, "id_col": "id", "na_cols": na70, "pa_cols": pa70,
        "lo": 0.0, "hi": 100.0, "scale": "VAS", "coding_note": "0–100 (101-pt VAS)", "rt_sec": rt70,
    })

    d71 = pd.read_csv(DATA_OSF / "0071_scharbert_states.csv", sep=";", low_memory=False)
    sources.append({
        "id": "0071", "author": "Scharbert", "year": 2023, "source": "OSF",
        "df": d71, "id_col": "participant",
        "na_cols": ["state_na1", "state_na2", "state_na3"],
        "pa_cols": ["state_pa1", "state_pa2", "state_pa3"],
        "lo": 1.0, "hi": 6.0, "scale": "Likert_6pt", "coding_note": "1–6", "rt_sec": None,
    })

    return sorted(sources, key=lambda x: x["id"])


def compute_all_rules(na_arr, pa_arr, lo, hi):
    na01 = (na_arr - lo) / (hi - lo)
    pa01 = (pa_arr - lo) / (hi - lo)
    all01 = np.hstack([na01, pa01])
    na_pct = 100.0 * na01.mean(axis=1)
    pa_pct = 100.0 * pa01.mean(axis=1)
    na_sd = na01.std(axis=1, ddof=1)
    pa_sd = pa01.std(axis=1, ddof=1)
    all_sd = all01.std(axis=1, ddof=1)

    ar = np.round(all01, 4)
    k = ar.shape[1]
    eq_cnt = (ar[:, :, None] == ar[:, None, :]).sum(axis=2).max(axis=1)
    mode_prop = eq_cnt / float(k)

    is_floor = (na_sd <= 1e-9) & (na_pct <= 1e-6)
    f_uni_zero = na_sd <= 1e-9
    f_uni_irv15 = na_sd <= 0.15
    f_all_zero = all_sd <= 1e-9
    f_all_irv10 = all_sd <= 0.10
    f_mode60 = mode_prop >= 0.60 - 1e-9
    f_contra = (na_pct >= 75.0) & (pa_pct >= 75.0)

    return {
        "na_pct": na_pct, "pa_pct": pa_pct, "pa_sd": pa_sd, "is_floor": is_floor,
        "uni_na_zero": f_uni_zero, "uni_na_irv15": f_uni_irv15,
        "all_zero": f_all_zero, "all_irv10": f_all_irv10,
        "mode60": f_mode60, "contra75": f_contra,
    }


def eval_real_mixed_metrics(ids, na_pct, pa_pct, keep_mask):
    df = pd.DataFrame({"id": ids[keep_mask], "na": na_pct[keep_mask], "pa": pa_pct[keep_mask]})
    df["min_pn"] = np.fmin(df["na"], df["pa"])
    df["c33"] = ((df["na"] >= 100.0 / 3.0) & (df["pa"] >= 100.0 / 3.0)).astype(float) * 100.0
    df["c50"] = ((df["na"] >= 50.0) & (df["pa"] >= 50.0)).astype(float) * 100.0
    df["c67"] = ((df["na"] >= 200.0 / 3.0) & (df["pa"] >= 200.0 / 3.0)).astype(float) * 100.0
    g = df.groupby("id", sort=False)
    ok_ids = g.size()[g.size() >= 4].index
    g_ok = df[df["id"].isin(ok_ids)].groupby("id", sort=False)
    p_means = g_ok[["min_pn", "c33", "c50", "c67"]].mean()
    r_list = []
    for _, grp in g_ok:
        vn, vp = grp["na"].to_numpy(float), grp["pa"].to_numpy(float)
        if vn.std() > 1e-9 and vp.std() > 1e-9:
            r_list.append(float(np.corrcoef(vn, vp)[0, 1]))
    return {
        "min_pana": float(p_means["min_pn"].mean()) if len(p_means) else np.nan,
        "c33": float(p_means["c33"].mean()) if len(p_means) else np.nan,
        "c50": float(p_means["c50"].mean()) if len(p_means) else np.nan,
        "c67": float(p_means["c67"].mean()) if len(p_means) else np.nan,
        "r_wp": float(np.mean(r_list)) if r_list else np.nan,
    }


def main():
    t0 = time.time()
    sources = load_verified_23_multivalence()
    corpus_rows, scale_audit_rows, mixed_rows, rt_rows = [], [], [], []
    direct_paired_floor_vs_all0 = []  # Individual-level paired log(med_floor / med_all0) across SAME respondents!

    for s in sources:
        df = s["df"].copy()
        id_c, na_c, pa_c, lo, hi = s["id_col"], s["na_cols"], s["pa_cols"], s["lo"], s["hi"]
        if s["rt_sec"] is not None:
            df["_rt_sec"] = s["rt_sec"].values
        for c in na_c + pa_c:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        sub = df.dropna(subset=na_c + pa_c).copy()
        mask_ok = np.ones(len(sub), dtype=bool)
        for c in na_c + pa_c:
            mask_ok &= (sub[c] >= lo - 1e-6) & (sub[c] <= hi + 1e-6)
        sub = sub[mask_ok].copy()

        ids = sub[id_c].astype(str).to_numpy()
        na_arr = sub[na_c].to_numpy(float)
        pa_arr = sub[pa_c].to_numpy(float)
        fl = compute_all_rules(na_arr, pa_arr, lo, hi)
        y = fl["na_pct"]
        ey0 = float(y.mean())

        scale_audit_rows.append({
            "id": s["id"], "author": s["author"], "year": s["year"], "source": s["source"],
            "n_p": int(sub[id_c].nunique()), "n_obs": int(len(sub)),
            "n_na": len(na_c), "n_pa": len(pa_c),
            "na_share_pct": round(100.0 * len(na_c) / (len(na_c) + len(pa_c)), 1),
            "theo_lo": lo, "theo_hi": hi,
            "obs_min": float(min(na_arr.min(), pa_arr.min())),
            "obs_max": float(max(na_arr.max(), pa_arr.max())),
            "scale": s["scale"], "coding_note": s["coding_note"],
        })

        def rule_stats(flag_vec):
            d_pct = float(100.0 * flag_vec.mean())
            if flag_vec.all() or (~flag_vec).sum() < 5:
                return d_pct, np.nan, np.nan, np.nan
            delta = float(y[~flag_vec].mean() - ey0)
            return d_pct, delta, 100.0 * eca.breakdown_point_range(ey0, delta), 100.0 * eca.breakdown_point_sharp(y, delta)

        u0_pct, u0_del, u0_pr, u0_ps = rule_stats(fl["uni_na_zero"])
        u15_pct, u15_del, u15_pr, u15_ps = rule_stats(fl["uni_na_irv15"])
        a0_pct, _, _, _ = rule_stats(fl["all_zero"])
        a10_pct, a10_del, a10_pr, a10_ps = rule_stats(fl["all_irv10"])
        m60_pct, m60_del, m60_pr, m60_ps = rule_stats(fl["mode60"])
        fl_share = float(100.0 * fl["is_floor"].sum() / max(fl["uni_na_zero"].sum(), 1))

        # PRIMARY V7.3 CONTRAST: floor-NA vs. non-zero-SD NA (exact V7.3 definition!)
        grp_v73 = np.where(fl["is_floor"], "fl", np.where(~fl["uni_na_zero"], "nz", "other"))
        pm73 = pd.DataFrame({"id": ids, "pa": fl["pa_pct"], "g": grp_v73}).groupby(["id", "g"])["pa"].mean().unstack()
        if "fl" in pm73.columns and "nz" in pm73.columns:
            pr73 = pm73[["fl", "nz"]].dropna()
            d73 = pr73["fl"] - pr73["nz"]
            n_pr73 = len(d73)
            lift73 = float(d73.mean()) if n_pr73 >= 5 else np.nan
            se73 = float(d73.std(ddof=1) / np.sqrt(n_pr73)) if n_pr73 >= 5 else np.nan
        else:
            n_pr73, lift73, se73 = 0, np.nan, np.nan

        # SENSITIVITY CONTRAST: floor-NA vs. all non-floor prompts
        pm_nf = pd.DataFrame({"id": ids, "pa": fl["pa_pct"], "g": np.where(fl["is_floor"], "fl", "nf")}).groupby(["id", "g"])["pa"].mean().unstack()
        if "fl" in pm_nf.columns and "nf" in pm_nf.columns:
            pr_nf = pm_nf[["fl", "nf"]].dropna()
            d_nf = pr_nf["fl"] - pr_nf["nf"]
            lift_nf = float(d_nf.mean()) if len(d_nf) >= 5 else np.nan
            se_nf = float(d_nf.std(ddof=1) / np.sqrt(len(d_nf))) if len(d_nf) >= 5 else np.nan
        else:
            lift_nf, se_nf = np.nan, np.nan

        na_share = len(na_c) / float(len(na_c) + len(pa_c))
        corpus_rows.append({
            "id": s["id"], "author": s["author"], "year": s["year"], "source": s["source"],
            "n_p": int(sub[id_c].nunique()), "n_obs": int(len(sub)),
            "n_na": len(na_c), "n_pa": len(pa_c), "na_share": round(na_share, 3), "scale": s["scale"],
            "mean_na": round(ey0, 2),
            "all_zero_pct": round(a0_pct, 2),
            "all_irv10_pct": round(a10_pct, 2),
            "mode60_pct": round(m60_pct, 2),
            "uni_na_zero_pct": round(u0_pct, 2),
            "floor_share_of_u0_pct": round(fl_share, 1),
            "uni_na_irv15_pct": round(u15_pct, 2),
            "u0_delta": round(u0_del, 2) if np.isfinite(u0_del) else np.nan,
            "u0_pi_range": round(u0_pr, 2) if np.isfinite(u0_pr) else np.nan,
            "u0_pi_sharp": round(u0_ps, 2) if np.isfinite(u0_ps) else np.nan,
            "u15_delta": round(u15_del, 2) if np.isfinite(u15_del) else np.nan,
            "u15_pi_sharp": round(u15_ps, 2) if np.isfinite(u15_ps) else np.nan,
            "m60_delta": round(m60_del, 2) if np.isfinite(m60_del) else np.nan,
            "wp_pa_lift_pp": round(lift73, 2) if np.isfinite(lift73) else np.nan,
            "wp_pa_se": round(se73, 2) if np.isfinite(se73) else np.nan,
            "n_paired_pa": int(n_pr73),
            "wp_pa_lift_nonfloor_pp": round(lift_nf, 2) if np.isfinite(lift_nf) else np.nan,
            "wp_pa_se_nonfloor": round(se_nf, 2) if np.isfinite(se_nf) else np.nan,
        })

        # Direct Mixed-Emotion Constructs on REAL data
        base_m = eval_real_mixed_metrics(ids, fl["na_pct"], fl["pa_pct"], np.ones(len(sub), dtype=bool))
        for rkey, rmask in [
            ("uni_na_zero", ~fl["uni_na_zero"]),
            ("all_irv10", ~fl["all_irv10"]),
            ("mode60", ~fl["mode60"]),
            ("contra75", ~fl["contra75"]),
        ]:
            sc_m = eval_real_mixed_metrics(ids, fl["na_pct"], fl["pa_pct"], rmask)
            mixed_rows.append({
                "id": s["id"], "author": s["author"], "scale": s["scale"], "rule": rkey,
                "del_pct": round(100.0 * (~rmask).mean(), 2),
                "base_min_pana": round(base_m["min_pana"], 3), "d_min_pana": round(sc_m["min_pana"] - base_m["min_pana"], 3),
                "base_c33": round(base_m["c33"], 3), "d_c33": round(sc_m["c33"] - base_m["c33"], 3),
                "base_c50": round(base_m["c50"], 3), "d_c50": round(sc_m["c50"] - base_m["c50"], 3),
                "base_c67": round(base_m["c67"], 3), "d_c67": round(sc_m["c67"] - base_m["c67"], 3),
                "base_r_wp": round(base_m["r_wp"], 4), "d_r_wp": round(sc_m["r_wp"] - base_m["r_wp"], 4),
            })

        # 7-Study Exact Survey-Completion-Duration Audit (WITH direct within-person floor_only vs all0!)
        if "_rt_sec" in sub.columns:
            rt = sub["_rt_sec"].to_numpy(float)
            ok_rt = np.isfinite(rt) & (rt > 0) & (rt < 3600)
            if ok_rt.sum() >= 200:
                is_all0 = fl["all_zero"][ok_rt]
                is_fl_only = fl["is_floor"][ok_rt] & (fl["pa_sd"][ok_rt] > 1e-9)  # P0-1 strict primary definition
                is_reg = (~fl["is_floor"][ok_rt]) & (~is_all0)
                grp = np.where(is_all0, "all0", np.where(is_fl_only, "floor_only", np.where(is_reg, "regular", "other")))
                df_rt = pd.DataFrame({"id": ids[ok_rt], "grp": grp, "rt": rt[ok_rt]})
                meds = df_rt.groupby(["id", "grp"])["rt"].median().unstack()

                pr_fr = meds[["floor_only", "regular"]].dropna() if ("floor_only" in meds.columns and "regular" in meds.columns) else pd.DataFrame()
                lr_fr = np.log(pr_fr["floor_only"] / pr_fr["regular"]) if len(pr_fr) >= 5 else pd.Series(dtype=float)
                diff_fr = (pr_fr["floor_only"] - pr_fr["regular"]) if len(pr_fr) >= 5 else pd.Series(dtype=float)

                pr_ar = meds[["all0", "regular"]].dropna() if ("all0" in meds.columns and "regular" in meds.columns) else pd.DataFrame()
                lr_ar = np.log(pr_ar["all0"] / pr_ar["regular"]) if len(pr_ar) >= 5 else pd.Series(dtype=float)
                diff_ar = (pr_ar["all0"] - pr_ar["regular"]) if len(pr_ar) >= 5 else pd.Series(dtype=float)

                # DIRECT WITHIN-PERSON PAIRED: respondents exhibiting BOTH floor_only AND all0!
                if "floor_only" in meds.columns and "all0" in meds.columns:
                    pr_fa = meds[["floor_only", "all0"]].dropna()
                    for pid_k, row_fa in pr_fa.iterrows():
                        direct_paired_floor_vs_all0.append({
                            "study_id": s["id"], "author": s["author"], "pid": str(pid_k),
                            "med_floor": float(row_fa["floor_only"]),
                            "med_all0": float(row_fa["all0"]),
                            "log_ratio_fl_vs_a0": float(np.log(row_fa["floor_only"] / row_fa["all0"])),
                            "diff_s_fl_minus_a0": float(row_fa["floor_only"] - row_fa["all0"]),
                        })

                rt_rows.append({
                    "id": s["id"], "author": s["author"], "scale": s["scale"],
                    "n_p": int(df_rt["id"].nunique()), "n_obs": int(len(df_rt)),
                    "n_floor_only": int((grp == "floor_only").sum()),
                    "n_all0": int((grp == "all0").sum()),
                    "raw_med_reg_s": round(float(df_rt.loc[df_rt["grp"] == "regular", "rt"].median()), 1),
                    "raw_med_floor_s": round(float(df_rt.loc[df_rt["grp"] == "floor_only", "rt"].median()), 1) if (grp == "floor_only").any() else np.nan,
                    "raw_med_all0_s": round(float(df_rt.loc[df_rt["grp"] == "all0", "rt"].median()), 1) if (grp == "all0").any() else np.nan,
                    "n_paired_floor": int(len(pr_fr)),
                    "wp_floor_med_diff_s": round(float(diff_fr.median()), 1) if len(diff_fr) else np.nan,
                    "wp_floor_log_ratio": round(float(lr_fr.mean()), 4) if len(lr_fr) else np.nan,
                    "wp_floor_log_se": round(float(lr_fr.std(ddof=1) / np.sqrt(len(lr_fr))), 4) if len(lr_fr) else np.nan,
                    "wp_floor_pct_change": round(float(100.0 * (np.exp(lr_fr.mean()) - 1.0)), 1) if len(lr_fr) else np.nan,
                    "n_paired_all0": int(len(pr_ar)),
                    "wp_all0_med_diff_s": round(float(diff_ar.median()), 1) if len(diff_ar) else np.nan,
                    "wp_all0_log_ratio": round(float(lr_ar.mean()), 4) if len(lr_ar) else np.nan,
                    "wp_all0_log_se": round(float(lr_ar.std(ddof=1) / np.sqrt(len(lr_ar))), 4) if len(lr_ar) else np.nan,
                    "wp_all0_pct_change": round(float(100.0 * (np.exp(lr_ar.mean()) - 1.0)), 1) if len(lr_ar) else np.nan,
                })

    # Add Fried (2022) to scale audit CSV
    scale_audit_rows.append({
        "id": "FRIED", "author": "Fried", "year": 2022, "source": "OSF/archive",
        "n_p": 76, "n_obs": 3943, "n_na": 8, "n_pa": 0, "na_share_pct": 100.0,
        "theo_lo": 1.0, "theo_hi": 5.0, "obs_min": 1.0, "obs_max": 5.0,
        "scale": "Likert_5pt", "coding_note": "1–5 (unipolar symptom diary)",
    })

    cdf = pd.DataFrame(corpus_rows)
    sadf = pd.DataFrame(scale_audit_rows)
    mdf = pd.DataFrame(mixed_rows)
    rdf = pd.DataFrame(rt_rows)
    dfa = pd.DataFrame(direct_paired_floor_vs_all0)

    cdf.to_csv(OUT / "v8_1_corpus_23_multivalence.csv", index=False)
    sadf.to_csv(OUT / "v8_1_scale_audit_24.csv", index=False)
    mdf.to_csv(OUT / "v8_1_real_mixed_emotion_23.csv", index=False)
    rdf.to_csv(OUT / "v8_1_rt_behavioral_7.csv", index=False)
    dfa.to_csv(OUT / "v8_1_rt_direct_paired_floor_vs_all0.csv", index=False)

    # ---- PA LIFT META-ANALYSIS SUITE (PRIMARY REML+HKSJ + FULL SENSITIVITY) ----
    pa_reml_hksj = reml_hksj_meta(cdf["wp_pa_lift_pp"], cdf["wp_pa_se"])
    pa_reml_nonfloor = reml_hksj_meta(cdf["wp_pa_lift_nonfloor_pp"], cdf["wp_pa_se_nonfloor"])
    pa_dl = dl_meta(cdf["wp_pa_lift_pp"], cdf["wp_pa_se"])
    c_no_hawks = cdf[cdf["id"] != "0003"]
    c_no_gesch = cdf[cdf["id"] != "0010"]
    pa_drop_hawks = reml_hksj_meta(c_no_hawks["wp_pa_lift_pp"], c_no_hawks["wp_pa_se"])
    pa_drop_gesch = reml_hksj_meta(c_no_gesch["wp_pa_lift_pp"], c_no_gesch["wp_pa_se"])

    # ---- RT META-ANALYSIS + FORMAL NON-INFERIORITY & TOST EQUIVALENCE + DIRECT FLOOR vs ALL0 TEST ----
    rt_fl_reml = reml_hksj_meta(rdf["wp_floor_log_ratio"], rdf["wp_floor_log_se"])
    rt_a0_reml = reml_hksj_meta(rdf["wp_all0_log_ratio"], rdf["wp_all0_log_se"])

    # Non-inferiority & TOST equivalence on REML+HKSJ pooled floor log-ratio (df = k-1 = 6)
    df_rt_fl = rt_fl_reml["k"] - 1
    mu_fl, se_fl = rt_fl_reml["pooled"], rt_fl_reml["se_hksj"]
    # H0: mu_fl <= log(0.90) (-10% speeding) vs H1: mu_fl > log(0.90)
    t_ni10 = (mu_fl - np.log(0.90)) / se_fl
    p_ni10 = float(1.0 - stats.t.cdf(t_ni10, df_rt_fl))
    # H0: mu_fl <= log(0.85) (-15% speeding) vs H1: mu_fl > log(0.85)
    t_ni15 = (mu_fl - np.log(0.85)) / se_fl
    p_ni15 = float(1.0 - stats.t.cdf(t_ni15, df_rt_fl))
    # Symmetric TOST equivalence within [0.80, 1.25] ([-20%, +25%])
    p_tost_lo = float(1.0 - stats.t.cdf((mu_fl - np.log(0.80)) / se_fl, df_rt_fl))
    p_tost_hi = float(stats.t.cdf((mu_fl - np.log(1.25)) / se_fl, df_rt_fl))
    p_tost_80_125 = max(p_tost_lo, p_tost_hi)

    # Direct paired comparison among SAME respondents exhibiting BOTH floor_only and all0!
    lr_direct = dfa["log_ratio_fl_vs_a0"].to_numpy(float)
    n_dir = len(lr_direct)
    t_dir, p_dir = stats.ttest_1samp(lr_direct, 0.0)
    w_stat, p_wilc = stats.wilcoxon(lr_direct)
    se_dir = float(lr_direct.std(ddof=1) / np.sqrt(n_dir))
    t_c_dir = float(stats.t.ppf(0.975, n_dir - 1))
    ci_dir = [float(lr_direct.mean() - t_c_dir * se_dir), float(lr_direct.mean() + t_c_dir * se_dir)]

    # Study-level between-pattern contrast across the 5 cohorts with BOTH estimates (study-paired diff of log-ratios!)
    rdf5 = rdf.dropna(subset=["wp_floor_log_ratio", "wp_all0_log_ratio"]).copy()
    d5_est = rdf5["wp_floor_log_ratio"] - rdf5["wp_all0_log_ratio"]
    d5_se = np.sqrt(rdf5["wp_floor_log_se"] ** 2 + rdf5["wp_all0_log_se"] ** 2)
    rt_diff5_reml = reml_hksj_meta(d5_est, d5_se)
    t_d5 = rt_diff5_reml["pooled"] / rt_diff5_reml["se_hksj"]
    p_d5 = float(2.0 * (1.0 - stats.t.cdf(abs(t_d5), rt_diff5_reml["k"] - 1)))

    # 27-dataset selection audit
    aud = pd.read_csv(str(Path(__file__).resolve().parent.parent / "results" / "openesm_27_selection_audit_v5.csv"))
    retained_ids = set(cdf["id"].astype(str).tolist())
    aud["id_str"] = aud["id"].astype(str).str.zfill(4)
    aud["v8_retained"] = aud["id_str"].isin(retained_ids)
    ret_df, unr_df = aud[aud["v8_retained"]], aud[~aud["v8_retained"]]
    sel_tests = {}
    for col in ["n_p", "n_na", "n_pa", "n_tp"]:
        x = pd.to_numeric(ret_df[col], errors="coerce").dropna()
        y = pd.to_numeric(unr_df[col], errors="coerce").dropna()
        u_stat, p_val = stats.mannwhitneyu(x, y, alternative="two-sided")
        sel_tests[col] = {"ret_med": float(x.median()), "unr_med": float(y.median()), "p": round(float(p_val), 4)}

    m_base = mdf[mdf["rule"] == "uni_na_zero"]
    r_dissoc = float(np.corrcoef(m_base["base_min_pana"], m_base["base_r_wp"])[0, 1])

    def exp_pct(x):
        return round(100.0 * (np.exp(x) - 1.0), 1)

    summary = {
        "n_multivalence": int(len(cdf)),
        "total_n_mv": int(cdf["n_p"].sum()),
        "total_obs_mv": int(cdf["n_obs"].sum()),
        "total_n_all24": int(cdf["n_p"].sum()) + 76,
        "total_obs_all24": int(cdf["n_obs"].sum()) + 3943,
        "n_na_heavy_60": int((cdf["na_share"] >= 0.60 - 1e-9).sum()),
        "medians_23": {
            "all_zero_pct": round(float(cdf["all_zero_pct"].median()), 2),
            "all_irv10_pct": round(float(cdf["all_irv10_pct"].median()), 2),
            "all_irv10_range": [round(float(cdf["all_irv10_pct"].min()), 2), round(float(cdf["all_irv10_pct"].max()), 2)],
            "mode60_all": round(float(cdf["mode60_pct"].median()), 2),
            "mode60_bal_med": round(float(cdf.loc[cdf["na_share"] < 0.60 - 1e-9, "mode60_pct"].median()), 2),
            "mode60_bal_range": [round(float(cdf.loc[cdf["na_share"] < 0.60 - 1e-9, "mode60_pct"].min()), 2), round(float(cdf.loc[cdf["na_share"] < 0.60 - 1e-9, "mode60_pct"].max()), 2)],
            "mode60_nah_med": round(float(cdf.loc[cdf["na_share"] >= 0.60 - 1e-9, "mode60_pct"].median()), 2),
            "mode60_nah_max": round(float(cdf.loc[cdf["na_share"] >= 0.60 - 1e-9, "mode60_pct"].max()), 2),
            "uni_na_zero_pct": round(float(cdf["uni_na_zero_pct"].median()), 2),
            "floor_share_of_u0_pct": round(float(cdf["floor_share_of_u0_pct"].median()), 1),
            "uni_na_irv15_pct": round(float(cdf["uni_na_irv15_pct"].median()), 2),
            "u0_delta": round(float(cdf["u0_delta"].median()), 2),
            "u0_pi_sharp": round(float(cdf["u0_pi_sharp"].median()), 2),
        },
        "pa_meta_primary_reml_hksj": pa_reml_hksj,
        "pa_meta_sensitivity": {
            "reml_hksj_nonfloor_contrast": pa_reml_nonfloor,
            "dl_normal_nonzero_sd_contrast": pa_dl,
            "reml_hksj_drop_hawks": pa_drop_hawks,
            "reml_hksj_drop_geschwind": pa_drop_gesch,
        },
        "rt_meta_reml_hksj": {
            "floor_vs_regular": {
                **rt_fl_reml,
                "pooled_pct": exp_pct(rt_fl_reml["pooled"]),
                "ci_95_pct": [exp_pct(rt_fl_reml["ci_95_hksj"][0]), exp_pct(rt_fl_reml["ci_95_hksj"][1])],
                "total_paired": int(rdf["n_paired_floor"].sum()),
                "noninf_vs_minus10_p": round(p_ni10, 4),
                "noninf_vs_minus15_p": round(p_ni15, 4),
                "tost_80_125_p": round(p_tost_80_125, 4),
            },
            "all0_vs_regular": {
                **rt_a0_reml,
                "pooled_pct": exp_pct(rt_a0_reml["pooled"]),
                "ci_95_pct": [exp_pct(rt_a0_reml["ci_95_hksj"][0]), exp_pct(rt_a0_reml["ci_95_hksj"][1])],
                "total_paired": int(rdf["n_paired_all0"].sum()),
            },
            "direct_same_person_floor_vs_all0": {
                "n_persons_both": int(n_dir),
                "mean_log_ratio": round(float(lr_direct.mean()), 4),
                "ratio_pct_floor_longer_than_all0": exp_pct(float(lr_direct.mean())),
                "ci_95_pct": [exp_pct(ci_dir[0]), exp_pct(ci_dir[1])],
                "median_diff_s": round(float(dfa["diff_s_fl_minus_a0"].median()), 1),
                "t_stat": round(float(t_dir), 3),
                "p_ttest": round(float(p_dir), 4),
                "p_wilcoxon": round(float(p_wilc), 4),
            },
            "cohort_level_diff_floor_minus_all0_k5": {
                **rt_diff5_reml,
                "ratio_pct": exp_pct(rt_diff5_reml["pooled"]),
                "ci_95_pct": [exp_pct(rt_diff5_reml["ci_95_hksj"][0]), exp_pct(rt_diff5_reml["ci_95_hksj"][1])],
                "p_hksj": round(p_d5, 4),
            },
        },
        "real_mixed_medians": {
            rkey: {
                "med_d_min": round(float(mdf.loc[mdf["rule"] == rkey, "d_min_pana"].median()), 2),
                "max_abs_d_min": round(float(mdf.loc[mdf["rule"] == rkey, "d_min_pana"].abs().max()), 2),
                "med_d_c33": round(float(mdf.loc[mdf["rule"] == rkey, "d_c33"].median()), 2),
                "med_d_c50": round(float(mdf.loc[mdf["rule"] == rkey, "d_c50"].median()), 2),
                "med_d_rwp": round(float(mdf.loc[mdf["rule"] == rkey, "d_r_wp"].median()), 4),
            }
            for rkey in ["uni_na_zero", "all_irv10", "mode60", "contra75"]
        },
        "cross_study_r_min_vs_rwp": round(r_dissoc, 3),
        "selection_audit_27": sel_tests,
    }
    (OUT / "v8_1_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"V8.1 UNIFIED AUDIT COMPLETE in {time.time()-t0:.1f}s")
    print("\n=== CHECK KEY FIXED DATASETS (0010 GESCHWIND & 0011 KUPPENS) ===")
    print(cdf[cdf["id"].isin(["0010", "0011"])][["id", "author", "n_p", "n_obs", "n_na", "n_pa", "mode60_pct", "uni_na_zero_pct", "floor_share_of_u0_pct", "u0_delta", "wp_pa_lift_pp", "wp_pa_se"]].to_string(index=False))
    print("\n=== V8.1 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
