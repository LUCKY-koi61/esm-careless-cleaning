"""Reproduce the locked V7 additions from public-source TSVs and V6.3 outputs."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.formula.api import mixedlm

from esm_careless_audit import _mode_prop, breakdown_point_range, breakdown_point_sharp

CEILINGS = (5, 10, 15, 20, 25)
POLICIES = ("No screening", "Cond-Battery", "Adaptive-Audit", "Range-BP", "Sharp-BP")
ROW_NA = ["angry", "anxious", "depressed", "sad"]
ROW_PA = ["happy", "excited", "relaxed", "satisfied"]


def masks(df, na, pa, low, high):
    scale = high - low
    raw = [df[cols].to_numpy(float) for cols in (na, pa)]
    n, p = [(x - low) / scale for x in raw]
    assert all(np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all() for x in (n, p))
    # Match the standalone tool's operation order at exact thresholds.
    ns, ps = (x.std(axis=1, ddof=1) / scale for x in raw)
    y, a = (100 * (x.mean(axis=1) - low) / scale for x in raw)
    floor = (ns == 0) & (y <= 1e-6)
    both = np.column_stack((n, p))
    sd = both.std(axis=1, ddof=1)
    flags = {"NA SD = 0": ns == 0}
    flags.update({f"NA IRV <= {t:.2f}": ns <= t for t in (.05, .10, .15)})
    flags.update({"All-item mode >= 0.60": _mode_prop(both) >= .60,
                  "All-item SD <= 0.05": sd <= .05,
                  "All-item IRV <= 0.10": sd <= .10,
                  "VA-CR-Hybrid": (sd <= .10) | (~floor & (np.sqrt(.5 * (ns**2 + ps**2)) > .285))})
    return y, a, floor, flags


def interval(x):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise ValueError("Undefined bootstrap draw; report before interpreting the interval.")
    return np.percentile(x, [2.5, 97.5], axis=0).tolist()


def stats(y, flag):
    if flag.all():
        return [np.nan] * 3
    mu = y.mean()
    d = y[~flag].mean() - mu
    return [d, 100 * breakdown_point_range(mu, d), 100 * breakdown_point_sharp(y, d)]


def tier(point, lower, ceiling):
    return 1 if lower > ceiling else 2 if point > ceiling else 3


def audit(df, y, pa, floor, flags, idx, draws, na_heavy):
    lift = pd.DataFrame({"floor": pd.Series(pa[floor], index=df.id[floor]).groupby(level=0).mean(),
                         "nonflat": pd.Series(pa[~flags["NA SD = 0"]],
                                              index=df.id[~flags["NA SD = 0"]]).groupby(level=0).mean()}).dropna()
    lift = lift.floor - lift.nonflat
    lift_lo = float(lift.mean() - 1.96 * lift.sem()) if len(lift) >= 3 else None
    result = {}
    for name, flag in flags.items():
        d, r, s = stats(y, flag)
        if not np.isfinite(d):
            result[name] = {"status": "undefined: all prompts deleted"}
            continue
        ys, fs = [(v[np.concatenate(idx)]) for v in (y, flag)]
        ends = np.r_[0, np.cumsum([len(x) for x in idx])]
        boot = []
        for draw in draws:
            ii = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in draw])
            boot.append(stats(ys[ii], fs[ii]))
        lo, hi = interval(boot)
        overlap = float(flag[floor].mean()) if floor.any() else 0
        cond = name.startswith("NA ") or (name.startswith("All-item mode") and na_heavy)
        decisions = {c: [True, cond,
                         bool(s > c or (lo[0] > 0 and lift_lo is not None and lift_lo > 0 and overlap > .50)),
                         tier(r, lo[1], c), tier(s, lo[2], c)] for c in CEILINGS}
        result[name] = {"delta": d, "range": r, "sharp": s, "lower": lo, "upper": hi,
                        "floor_overlap": overlap, "decisions": decisions}
    return {"floor": float(floor.mean()), "pa_lift_lower": lift_lo, "rules": result}


def inputs(path, prefix, cols, arm):
    ts = pd.read_csv(path / f"{prefix}_ts.tsv", sep="\t")
    st = pd.read_csv(path / f"{prefix}_static.tsv", sep="\t").dropna(subset=[arm])
    df = ts.dropna(subset=cols).merge(st[["id", arm]], on="id", validate="many_to_one")
    return df.sort_values("id", kind="stable").reset_index(drop=True), st, len(ts)


def clusters(df, arm, seed, b):
    idx = list(df.groupby("id", sort=True).indices.values())
    groups = [np.flatnonzero(np.array([df[arm].iat[i[0]] for i in idx]) == a)
              for a in sorted(df[arm].unique())]
    rng = np.random.default_rng(seed)
    samples = [rng.choice(g, size=(b, len(g)), replace=True) for g in groups]
    return idx, groups, samples


def fit(df, re_formula):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model = mixedlm("na ~ treat * time", df, groups=df.id, re_formula=re_formula)
        try:
            f = model.fit(reml=False, method=["lbfgs", "powell"], maxiter=300)
            estimate = float(f.params["treat:time"])
            return {"interaction": estimate if np.isfinite(estimate) and f.converged else None,
                    "converged": bool(f.converged), "warnings": sorted({str(w.message) for w in seen})}
        except (ValueError, np.linalg.LinAlgError) as err:
            return {"interaction": None, "converged": False, "warnings": [str(err)]}


def group_contrasts(df, y, flags, idx, groups, samples):
    early, late = df.day.between(1, 14).to_numpy(), df.day.between(29, 40).to_numpy()

    def summaries(keep):
        def avg(x):
            return float(x.mean()) if len(x) else np.nan
        rows = []
        for i in idx:
            j = i[keep[i]]
            vals = y[j]
            rows.append([len(i), len(j), avg(vals), float(vals.sum()),
                         avg(vals[late[j]]) - avg(vals[early[j]])])
        return np.array(rows)

    def contrasts(arr, sel):
        a, b = (arr[s] for s in sel)
        return np.stack([np.nanmean(b[..., 2], axis=-1) - np.nanmean(a[..., 2], axis=-1),
                         b[..., 3].sum(axis=-1) / b[..., 1].sum(axis=-1)
                         - a[..., 3].sum(axis=-1) / a[..., 1].sum(axis=-1),
                         np.nanmean(b[..., 4], axis=-1) - np.nanmean(a[..., 4], axis=-1)], axis=-1)

    raw = summaries(np.ones(len(df), dtype=bool))
    baseline = contrasts(raw, groups)
    base_boot = contrasts(raw, samples)
    out = {}
    for name, flag in {"No screening": np.zeros(len(df), dtype=bool), **flags}.items():
        z = summaries(~flag)
        point = contrasts(z, groups)
        boots = contrasts(z, samples)
        lmm = None
        if name in ("No screening", "NA IRV <= 0.10"):
            kept = df.loc[~flag].assign(na=y[~flag], treat=lambda d: d.group - 1,
                                        time=lambda d: (d.day - 1) / 39)
            lmm = {"RI": fit(kept, "1"), "RS": fit(kept, "1 + time")}
        out[name] = {"contrast": point.tolist(), "shift": (point - baseline).tolist(),
                     "contrast_ci": interval(boots), "shift_ci": interval(boots - base_boot),
                     "lmm": lmm, "arm": [
                         {"deleted_pct": float(100 * (1 - z[g, 1].sum() / z[g, 0].sum())),
                          "n_kept": int((z[g, 1] > 0).sum()),
                          "n_both": int(np.isfinite(z[g, 4]).sum())} for g in groups]}
    return out


def benchmark(path):
    df = pd.read_csv(path)
    assert len(df) == 4200 and df.cohort.nunique() == 840 and not df.duplicated(["cohort", "method"]).any()
    truth = df.true_harm.to_numpy(bool)
    cond = (df.method == "unipolar_na_zero") | ((df.method == "all_item_mode60") & df.na_heavy)
    all_ = np.ones(len(df), bool)
    out = {}
    for c in CEILINGS:
        p = c / 100
        inside = df.pi_true <= p
        adapt = (df.pi_sharp > p) | ((df.delta_ci_lo > 0) & (df.pa_lift_ci_lo > 0) & (df.fl_overlap > .5))
        assert np.array_equal(adapt, df[f"veto_adapt_{c}"])
        vr, vs = df.pi_range_lo95 > p, df.pi_sharp_lo95 > p
        rows = []
        strata = {"all": all_, "within": inside, "violated": ~inside}
        strata.update({f"rule:{r}": df.method == r for r in df.method.unique()})
        strata.update({f"battery:{r}": df.battery == r for r in df.battery.unique()})
        for name, veto in zip(POLICIES, (all_, cond, adapt, vr, vs)):
            for stratum, m in strata.items():
                v, h = np.asarray(veto)[m], truth[m]
                rows.append({"policy": name, "stratum": stratum, "n": int(m.sum()),
                             "tp": int((v & h).sum()), "fp": int((v & ~h).sum()),
                             "fn": int((~v & h).sum()), "tn": int((~v & ~h).sum()),
                             "mae": float(np.where(v, df.err_never[m], df.err_always[m]).mean())})
        point_extra = df[f"veto_sharp_{c}"] & ~df[f"veto_range_{c}"]
        tier_extra = vs & ~vr
        out[c] = {"rows": rows, "cond_missed_tier1_harm": int((~cond & vs & truth).sum()),
                  "tier1_extra": int(tier_extra.sum()), "tier1_extra_fp_violated": int((tier_extra & ~truth & ~inside).sum()),
                  "tier1_disagreement": int((vs != vr).sum()),
                  "point_extra": int(point_extra.sum()), "point_extra_fp_violated": int((point_extra & ~truth & ~inside).sum())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("rowland", "original-group", "geschwind", "blind", "out"):
        ap.add_argument(f"--{key}", type=Path, required=True)
    args = ap.parse_args()
    df, st, planned = inputs(args.rowland, "0006_rowland", ROW_NA + ROW_PA, "group")
    source = pd.read_csv(args.original_group, usecols=["id", "group"])
    matched = st.merge(source, on="id", suffixes=("_harmonized", "_original"), validate="one_to_one")
    assert len(matched) == len(st) == len(source) == 125
    assert (matched.group_harmonized == matched.group_original + 1).all()
    assert df.day.min() == 1 and df.day.max() == 40 and len(df) == 21570 and planned == 30000
    assert not df.duplicated(["id", "day", "beep"]).any()
    ratings = df[ROW_NA + ROW_PA]
    assert ratings.min().min() == 0 and ratings.max().max() == 100
    assert not np.allclose(df.groupby("id")[ROW_NA + ROW_PA].mean(), 0)
    y, a, fl, flags = masks(df, ROW_NA, ROW_PA, 0, 100)
    idx, groups, samples = clusters(df, "group", 20260701, 2000)
    assert [len(g) for g in groups] == [64, 61]
    rowland = group_contrasts(df, y, flags, idx, groups, samples)
    rowland_audit = audit(df, y, a, fl, flags, idx, np.column_stack(samples), False)

    gna, gpa = ["worried", "fearful", "sad"], ["cheerful", "relaxed"]
    gd, _, _ = inputs(args.geschwind, "0010_geschwind", gna + gpa, "therapy")
    gd = gd.loc[(gd.therapy == 1) & (gd.study_period == 1)].reset_index(drop=True)
    gy, ga, gf, gflags = masks(gd, gna, gpa, 1, 7)
    gflags = {k: v for k, v in gflags.items() if k not in ("NA IRV <= 0.05", "NA IRV <= 0.10")}
    gi, _, gs = clusters(gd, "therapy", 500, 2000)
    geschwind = audit(gd, gy, ga, gf, gflags, gi, gs[0], True)
    data = {"rowland": rowland, "rowland_audit": rowland_audit,
            "geschwind_audit": geschwind, "benchmark": benchmark(args.blind)}
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
