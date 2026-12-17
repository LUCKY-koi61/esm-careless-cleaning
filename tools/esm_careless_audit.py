#!/usr/bin/env python3
"""
esm_careless_audit (v7.1): Selection-Bias & Horowitz-Manski Partial-Identification
Sensitivity Audit Toolkit for Multi-Valence Experience-Sampling Data and Two-Arm Trials.

Computes from unlabeled ESM data:
  1. Exact prompt-weighted selection shift Delta (Eq. 1) with participant-cluster
     bootstrap 95% CI.
  2. Conservative closed-form range breakdown point pi*_range (Eq. 4a) and sharp
     Horowitz-Manski (1995) quantile-integral empirical-distribution breakdown point
     pi*_sharp (Eq. 4b; Acerbi & Tasche, 2002 fractional tie-splitting), with
     participant-cluster bootstrap two-sided 95% CIs and one-sided 95% LCBs.
  3. Three-tier finite-sample inference classification (Masten & Poirier, 2020):
       - Tier 1 (Statistically supported veto): 95% CI lower bound > pi_max
       - Tier 2 (Risk indicated, CI spans ceiling): point estimate > pi_max >= CI lower bound
       - Tier 3 (Indeterminate; harm not established): point estimate <= pi_max
         (Note: Tier 3 does NOT establish that screening is unbiased or safe.)
  4. Within-person paired positive-affect lift on floor-NA vs. non-zero-SD prompts
     (cluster-adjusted construct diagnostic) and heuristic Adaptive-Audit flags.
  5. Two-arm between-group contrast breakdown frontier (Eqs. 5a-5d):
       - Non-differential carelessness benchmark (Eq. 5b)
       - Unrestricted two-arm range and sharp quantile-integral bounds (Eq. 5c)
       - Bounded cross-arm asymmetry frontier pi*_tau(delta_pi, delta_mu) and
         minimum differential contamination rate delta_pi* (Eq. 5d), with
         arm-stratified participant-cluster bootstrap inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd


def _mode_prop(mat: np.ndarray) -> np.ndarray:
    r = np.round(mat, 4)
    return (r[:, :, None] == r[:, None, :]).sum(axis=-1).max(axis=-1) / mat.shape[1]


def breakdown_point_range(ey: float, delta: float, upper: float = 100.0) -> float:
    """Eq. (4a): Conservative range-only breakdown point pi*_range in [0, 1]."""
    if abs(delta) <= 1e-12:
        return 0.0
    if delta > 0.0:
        denom = delta + 2.0 * max(ey, 0.0)
        return float(delta / denom) if denom > 0 else 1.0
    ad = abs(delta)
    denom = ad + 2.0 * max(upper - ey, 0.0)
    return float(ad / denom) if denom > 0 else 1.0


def _trimmed_tail_mean(y_sorted: np.ndarray, prefix: np.ndarray, pi: float, tail: str) -> float:
    """
    Exact quantile-integral tail expectation for general distributions with point masses
    (Acerbi & Tasche, 2002; Eq. 4b):
      tail='lower': (1/pi) * integral_0^pi Q_Y(u) du
      tail='upper': (1/pi) * integral_{1-pi}^1 Q_Y(u) du
    Implemented via exact fractional tie-splitting at the boundary quantile.
    """
    n = len(y_sorted)
    m = pi * n
    if m <= 1e-12:
        return float(y_sorted[0] if tail == "lower" else y_sorted[-1])
    k = int(np.floor(m))
    frac = m - k
    if tail == "lower":
        s = prefix[k] + (frac * y_sorted[k] if k < n else 0.0)
        return float(s / m)
    s = (prefix[n] - prefix[n - k]) + (frac * y_sorted[n - 1 - k] if k < n else 0.0)
    return float(s / m)


def classify_risk_tier(pi_sharp_pct: float, lcb_pct: float, pi_ceiling_pct: float) -> str:
    """
    Three-tier finite-sample inference classification separating population partial-identification
    guarantees from sample-level evidence (Masten & Poirier, 2020):
      - Tier 1: Statistically supported veto (CI lower bound > pi_max)
      - Tier 2: Risk indicated, insufficient statistical evidence (point estimate > pi_max >= LCB)
      - Tier 3: Indeterminate (point estimate <= pi_max; does NOT confirm screening is safe)
    """
    if not np.isfinite(pi_sharp_pct) or not np.isfinite(lcb_pct):
        return "TIER_NA_UNDEFINED"
    if lcb_pct > pi_ceiling_pct:
        return "TIER_1_STATISTICALLY_SUPPORTED_VETO"
    if pi_sharp_pct > pi_ceiling_pct:
        return "TIER_2_RISK_INDICATED_CI_SPANS_CEILING"
    return "TIER_3_INDETERMINATE_HARM_NOT_ESTABLISHED"


def breakdown_point_sharp(y: np.ndarray, delta: float, tol: float = 1e-8) -> float:
    """Eq. (4b): Sharp Horowitz-Manski (1995) trimmed empirical-distribution breakdown point."""
    y_sorted = np.sort(np.asarray(y, dtype=float))
    if abs(delta) <= 1e-12 or len(y_sorted) == 0:
        return 0.0
    n = len(y_sorted)
    prefix = np.empty(n + 1, dtype=float)
    prefix[0] = 0.0
    np.cumsum(y_sorted, out=prefix[1:])
    ey = float(prefix[n] / n)
    target = -delta / 2.0

    if delta > 0.0:
        if ey - float(y_sorted[-1]) > target:
            return 1.0
        lo, hi = 0.0, 1.0 - 1e-9
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            b0_lo = (mid / (1.0 - mid)) * (_trimmed_tail_mean(y_sorted, prefix, mid, "lower") - ey)
            if b0_lo > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return float(0.5 * (lo + hi))
    if ey - float(y_sorted[0]) < target:
        return 1.0
    lo, hi = 0.0, 1.0 - 1e-9
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        b0_hi = (mid / (1.0 - mid)) * (_trimmed_tail_mean(y_sorted, prefix, mid, "upper") - ey)
        if b0_hi < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def _prep_arm(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    y_sorted = np.sort(np.asarray(y, dtype=float))
    prefix = np.empty(len(y_sorted) + 1, dtype=float)
    prefix[0] = 0.0
    np.cumsum(y_sorted, out=prefix[1:])
    ey = float(prefix[-1] / len(y_sorted))
    return y_sorted, prefix, ey


def _tail_interval(
    y_sorted: np.ndarray,
    prefix: np.ndarray,
    pi: float,
    sharp: bool = True,
    upper: float = 100.0,
) -> Tuple[float, float]:
    if not sharp:
        return 0.0, upper
    if pi <= 1e-12:
        return float(y_sorted[0]), float(y_sorted[-1])
    return (
        _trimmed_tail_mean(y_sorted, prefix, pi, "lower"),
        _trimmed_tail_mean(y_sorted, prefix, pi, "upper"),
    )


def contrast_breakdown_nondiff(tau0: float, delta_tau: float) -> float:
    """
    Eq. (5b): Between-group contrast breakdown point under non-differential carelessness
    (pi_T = pi_C = pi, mu_{C,T} = mu_{C,C}), where baseline bias is B_{tau,0} = -[pi/(1-pi)] * tau0.
    If screening attenuates a nonzero observed contrast (tau0 * delta_tau <= 0), harm holds
    for every pi in [0, 1) (returns 1.0).
    """
    if abs(delta_tau) <= 1e-12:
        return 0.0
    if tau0 * delta_tau <= 0.0:
        return 1.0
    ad = abs(delta_tau)
    return float(ad / (ad + 2.0 * abs(tau0)))


def contrast_breakdown_range(tau0: float, delta_tau: float, upper: float = 100.0) -> float:
    """Eq. (5c, range): Unrestricted two-arm conservative range-only contrast breakdown point."""
    if abs(delta_tau) <= 1e-12:
        return 0.0
    if delta_tau > 0.0:
        denom = delta_tau + 2.0 * max(upper + tau0, 0.0)
        return float(delta_tau / denom) if denom > 0 else 1.0
    ad = abs(delta_tau)
    denom = ad + 2.0 * max(upper - tau0, 0.0)
    return float(ad / denom) if denom > 0 else 1.0


def _min_btau_fixed_pi(
    arm_t: Tuple[np.ndarray, np.ndarray, float],
    arm_c: Tuple[np.ndarray, np.ndarray, float],
    pi_t: float,
    pi_c: float,
    delta_mu: float,
    sharp: bool = True,
    upper: float = 100.0,
) -> float:
    """
    Exact minimum of B_{tau,0} = a_T*(mu_{C,T} - ey_T) - a_C*(mu_{C,C} - ey_C)
    subject to mu_{C,g} in [l_g, u_g] and |mu_{C,T} - mu_{C,C}| <= delta_mu (when both pi_g > 0).
    """
    yt, pt, eyt = arm_t
    yc, pc, eyc = arm_c
    if pi_t <= 1e-12 and pi_c <= 1e-12:
        return 0.0
    if pi_t <= 1e-12:
        _, uC = _tail_interval(yc, pc, pi_c, sharp, upper)
        return -(pi_c / (1.0 - pi_c)) * (uC - eyc)
    if pi_c <= 1e-12:
        lT, _ = _tail_interval(yt, pt, pi_t, sharp, upper)
        return (pi_t / (1.0 - pi_t)) * (lT - eyt)

    lT, uT = _tail_interval(yt, pt, pi_t, sharp, upper)
    lC, uC = _tail_interval(yc, pc, pi_c, sharp, upper)
    aT = pi_t / (1.0 - pi_t)
    aC = pi_c / (1.0 - pi_c)
    z_lo = max(lC, lT - delta_mu)
    z_hi = min(uC, uT + delta_mu)
    if z_lo > z_hi + 1e-12:
        return float("nan")
    cands = [z_lo, z_hi]
    bp = lT + delta_mu
    if z_lo <= bp <= z_hi:
        cands.append(bp)
    best = float("inf")
    for z in cands:
        x = max(lT, z - delta_mu)
        val = aT * (x - eyt) - aC * (z - eyc)
        if val < best:
            best = val
    return float(best)


def _worst_btau_over_strip(
    arm_t: Tuple[np.ndarray, np.ndarray, float],
    arm_c: Tuple[np.ndarray, np.ndarray, float],
    pi_cap: float,
    delta_pi: float,
    delta_mu: float,
    delta_tau: float,
    sharp: bool = True,
    upper: float = 100.0,
    n_grid: int = 41,
) -> float:
    """
    Worst-case B_{tau,0} over 0 <= pi_T, pi_C <= pi_cap with |pi_T - pi_C| <= delta_pi.
    Inner optimization over (mu_{C,T}, mu_{C,C}) at each fixed (pi_T, pi_C) is exact via
    closed-form breakpoint evaluation (Eq. S3); outer optimization over the bounded strip
    (when 0 < delta_pi < pi_cap or delta_mu < upper) uses a finite deterministic grid (n_grid).
    """
    if delta_tau > 0.0:
        eval_fn = lambda pt, pc: _min_btau_fixed_pi(arm_t, arm_c, pt, pc, delta_mu, sharp, upper)
    else:
        eval_fn = lambda pt, pc: -_min_btau_fixed_pi(arm_c, arm_t, pc, pt, delta_mu, sharp, upper)

    if delta_pi >= pi_cap - 1e-12 and delta_mu >= upper - 1e-12:
        # Unrestricted regime: exact worst case is attained at the corner (pi_cap, pi_cap).
        return eval_fn(pi_cap, pi_cap)

    if delta_pi <= 1e-12:
        pts = [(p, p) for p in np.linspace(0.0, pi_cap, n_grid)]
    else:
        g = np.linspace(0.0, pi_cap, n_grid)
        pts_set = {(pi_cap, pi_cap), (pi_cap, max(0.0, pi_cap - delta_pi)), (max(0.0, pi_cap - delta_pi), pi_cap)}
        for p in g:
            lo = max(0.0, p - delta_pi)
            hi = min(pi_cap, p + delta_pi)
            pts_set.update(((p, lo), (p, hi), (p, p), (lo, p), (hi, p)))
        pts = list(pts_set)
    vals = [eval_fn(pt, pc) for pt, pc in pts]
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return float("nan")
    return float(min(vals) if delta_tau > 0.0 else max(vals))


def max_feasible_nondiff_pi(
    y_t: np.ndarray,
    y_c: np.ndarray,
    delta_mu: float = 0.0,
    tol: float = 1e-6,
) -> float:
    """
    Maximum equal-rate contamination proportion pi_feas in [0, 1] at which the sharp empirical
    tail intervals [l_T(pi), u_T(pi)] and [l_C(pi), u_C(pi)] can satisfy |mu_{C,T} - mu_{C,C}| <= delta_mu.
    Because [l_g(pi), u_g(pi)] shrinks monotonically with pi, feasibility is monotone in pi:
      - Returns 0.0 if the empirical supports themselves cannot satisfy |mu_{C,T} - mu_{C,C}| <= delta_mu
        (e.g., disjoint supports Y_T in [60, 80], Y_C in [20, 40] with delta_mu = 0).
      - Returns 1.0 if |E[Y_T] - E[Y_C]| <= delta_mu.
    """
    if len(y_t) == 0 or len(y_c) == 0:
        return 0.0
    arm_t, arm_c = _prep_arm(y_t), _prep_arm(y_c)

    def feasible(pi: float) -> bool:
        lT, uT = _tail_interval(arm_t[0], arm_t[1], pi, sharp=True)
        lC, uC = _tail_interval(arm_c[0], arm_c[1], pi, sharp=True)
        return max(lC, lT - delta_mu) <= min(uC, uT + delta_mu) + 1e-12

    if not feasible(1e-9):
        return 0.0
    if feasible(1.0 - 1e-9):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def contrast_breakdown_frontier(
    y_t: np.ndarray,
    y_c: np.ndarray,
    delta_tau: float,
    delta_pi: float = 1.0,
    delta_mu: float = 100.0,
    sharp: bool = True,
    upper: float = 100.0,
    tol: float = 1e-5,
    n_grid: int = 41,
) -> float:
    """
    Eqs. (5b)-(5d) / Main Eqs. (5)-(6): Unified two-arm contrast breakdown frontier pi*_tau(delta_pi, delta_mu).
      - Case 0 (delta_tau = 0): screening leaves contrast unchanged (harm condition 0 <= 0 holds at pi = 0);
        both Eq. (5) and Eq. (6) (range & sharp) return 0.0.
      - (delta_pi=0, delta_mu=0, sharp=False, delta_tau != 0): unconditionally recovers Eq. (5) non-differential benchmark.
      - (delta_pi=0, delta_mu=0, sharp=True, delta_tau != 0): equals Eq. (5) iff EITHER (i) tau0 * delta_tau <= 0
        (Case 1, attenuating shift: both return empty-refutation boundary 1.0 regardless of pi_feas(0,0)) OR
        (ii) tau0 * delta_tau > 0 and pi*_{tau,nd} <= pi_feas(0,0) (Case 2, finite interior equivalence);
        otherwise (amplifying shift with pi*_{tau,nd} > pi_feas(0,0)) sharp Eq. (6) returns boundary 1.0.
      - (delta_pi=1, delta_mu=upper, sharp=False): recovers unrestricted range-only bound.
      - (delta_pi=1, delta_mu=upper, sharp=True): recovers unrestricted sharp quantile-integral bound.
      - Intermediate (delta_pi, delta_mu): bounded cross-arm asymmetry frontier.
    """
    if abs(delta_tau) <= 1e-12 or len(y_t) == 0 or len(y_c) == 0:
        return 0.0
    arm_t, arm_c = _prep_arm(y_t), _prep_arm(y_c)
    if delta_pi <= 1e-12 and delta_mu <= 1e-12:
        pi_nd = contrast_breakdown_nondiff(arm_t[2] - arm_c[2], delta_tau)
        if not sharp or pi_nd >= 1.0 - 1e-12:
            return pi_nd
        # Exact sharp empirical-distribution overlap check at pi = pi_nd:
        lT, uT = _tail_interval(arm_t[0], arm_t[1], pi_nd, sharp=True, upper=upper)
        lC, uC = _tail_interval(arm_c[0], arm_c[1], pi_nd, sharp=True, upper=upper)
        if max(lT, lC) <= min(uT, uC) + 1e-12:
            return pi_nd
        return 1.0
    if not sharp and delta_pi >= 1.0 - 1e-12 and delta_mu >= upper - 1e-12:
        return contrast_breakdown_range(arm_t[2] - arm_c[2], delta_tau, upper)

    target = -delta_tau / 2.0

    def harm_holds(cap: float) -> bool:
        w = _worst_btau_over_strip(arm_t, arm_c, cap, delta_pi, delta_mu, delta_tau, sharp=sharp, upper=upper, n_grid=n_grid)
        if not np.isfinite(w):
            return True
        return (w > target) if delta_tau > 0.0 else (w < target)

    if harm_holds(1.0 - 1e-6):
        return 1.0
    lo, hi = 0.0, 1.0 - 1e-6
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if harm_holds(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def contrast_breakdown_sharp(y_t: np.ndarray, y_c: np.ndarray, delta_tau: float, tol: float = 1e-6) -> float:
    """Eq. (5c, sharp): Unrestricted two-arm sharp empirical-distribution contrast breakdown point."""
    return contrast_breakdown_frontier(y_t, y_c, delta_tau, delta_pi=1.0, delta_mu=100.0, sharp=True, tol=tol)


def did_breakdown_range(did0: float, delta_did: float, upper: float = 100.0) -> float:
    """
    Eq. (5e, range): Unrestricted four-cell Difference-in-Differences conservative range-only
    breakdown point under max_{g,t} pi_{g,t} <= pi.
    Because worst-case baseline bias accumulates across four cells (B_T1 - B_T0 - B_C1 + B_C0),
    the denominator uses 4*upper (= 400) rather than 2*upper (= 200) for two-arm contrasts.
    """
    if abs(delta_did) <= 1e-12:
        return 0.0
    if delta_did > 0.0:
        denom = delta_did + 2.0 * max(2.0 * upper + did0, 0.0)
        return float(delta_did / denom) if denom > 0 else 1.0
    ad = abs(delta_did)
    denom = ad + 2.0 * max(2.0 * upper - did0, 0.0)
    return float(ad / denom) if denom > 0 else 1.0


def did_breakdown_sharp(
    y_t1: np.ndarray,
    y_t0: np.ndarray,
    y_c1: np.ndarray,
    y_c0: np.ndarray,
    delta_did: float,
    tol: float = 1e-6,
) -> float:
    """
    Eq. (5e, sharp): Unrestricted four-cell DiD sharp empirical-distribution breakdown point
    via the four-cell Minkowski sum/difference of arm-by-period quantile-integral intervals:
      B_{DiD,0,lo}(pi) = B_{T1,lo}(pi) + B_{C0,lo}(pi) - B_{T0,hi}(pi) - B_{C1,hi}(pi)
      B_{DiD,0,hi}(pi) = B_{T1,hi}(pi) + B_{C0,hi}(pi) - B_{T0,lo}(pi) - B_{C1,lo}(pi).
    """
    if abs(delta_did) <= 1e-12 or any(len(a) == 0 for a in (y_t1, y_t0, y_c1, y_c0)):
        return 0.0
    t1, t0, c1, c0 = (_prep_arm(a) for a in (y_t1, y_t0, y_c1, y_c0))
    target = -delta_did / 2.0

    def b_cell_lo(arm, pi):
        return (pi / (1.0 - pi)) * (_trimmed_tail_mean(arm[0], arm[1], pi, "lower") - arm[2])

    def b_cell_hi(arm, pi):
        return (pi / (1.0 - pi)) * (_trimmed_tail_mean(arm[0], arm[1], pi, "upper") - arm[2])

    def bdid_lo(pi):
        if pi <= 1e-12:
            return 0.0
        return b_cell_lo(t1, pi) + b_cell_lo(c0, pi) - b_cell_hi(t0, pi) - b_cell_hi(c1, pi)

    def bdid_hi(pi):
        if pi <= 1e-12:
            return 0.0
        return b_cell_hi(t1, pi) + b_cell_hi(c0, pi) - b_cell_lo(t0, pi) - b_cell_lo(c1, pi)

    if delta_did > 0.0:
        if bdid_lo(1.0 - 1e-6) > target:
            return 1.0
        lo, hi = 0.0, 1.0 - 1e-6
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if bdid_lo(mid) > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return float(0.5 * (lo + hi))

    if bdid_hi(1.0 - 1e-6) < target:
        return 1.0
    lo, hi = 0.0, 1.0 - 1e-6
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if bdid_hi(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def min_differential_pi_at_ceiling(
    y_t: np.ndarray,
    y_c: np.ndarray,
    delta_tau: float,
    pi_max: float = 0.15,
    delta_mu: float = 0.0,
    sharp: bool = True,
    upper: float = 100.0,
    tol: float = 1e-5,
    n_grid: int = 41,
) -> float:
    """
    Minimum cross-arm contamination asymmetry delta_pi* = |pi_T - pi_C| required to overturn
    guaranteed contrast-bias harm at an assumed arm contamination ceiling pi_max.
    """
    if abs(delta_tau) <= 1e-12 or len(y_t) == 0 or len(y_c) == 0:
        return 0.0
    arm_t, arm_c = _prep_arm(y_t), _prep_arm(y_c)
    target = -delta_tau / 2.0

    def harm_holds(dpi: float) -> bool:
        w = _worst_btau_over_strip(arm_t, arm_c, pi_max, dpi, delta_mu, delta_tau, sharp=sharp, upper=upper, n_grid=n_grid)
        if not np.isfinite(w):
            return True
        return (w > target) if delta_tau > 0.0 else (w < target)

    if not harm_holds(0.0):
        return 0.0
    if harm_holds(pi_max):
        return float(pi_max)
    lo, hi = 0.0, pi_max
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if harm_holds(mid):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(0.5 * (lo + hi))


def audit_two_arm_contrast(
    y_t: np.ndarray,
    y_c: np.ndarray,
    flag_t: np.ndarray,
    flag_c: np.ndarray,
    ids_t: np.ndarray,
    ids_c: np.ndarray,
    pi_ceiling_pct: float = 15.0,
    frontier_specs: Sequence[Tuple[str, float, float]] = (
        ("nondiff", 0.0, 0.0),
        ("eq_rate_dmu10", 0.0, 10.0),
        ("dpi02_dmu10", 0.02, 10.0),
        ("unrestricted", 1.0, 100.0),
    ),
    n_boot: int = 1000,
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Arm-stratified participant-cluster bootstrap audit of prompt-weighted between-group contrast
    shifts Delta_tau = Delta_T - Delta_C and breakdown frontiers Eqs. (5b)-(5d).
    """
    yt = np.asarray(y_t, dtype=float)
    yc = np.asarray(y_c, dtype=float)
    ft = np.asarray(flag_t, dtype=bool)
    fc = np.asarray(flag_c, dtype=bool)
    if ft.all() or fc.all():
        return {"status": "undefined: all prompts deleted in at least one arm"}

    tau0 = float(yt.mean() - yc.mean())
    dt = float(yt[~ft].mean() - yt.mean())
    dc = float(yc[~fc].mean() - yc.mean())
    dtau = dt - dc

    pt_vals = {}
    for label, dpi, dmu in frontier_specs:
        pt_vals[label + "_sharp"] = 100.0 * contrast_breakdown_frontier(yt, yc, dtau, dpi, dmu, sharp=True)
        pt_vals[label + "_range"] = 100.0 * contrast_breakdown_frontier(yt, yc, dtau, dpi, dmu, sharp=False)

    dpi_star_dmu0 = 100.0 * min_differential_pi_at_ceiling(yt, yc, dtau, pi_ceiling_pct / 100.0, 0.0, sharp=True)
    dpi_star_dmu10 = 100.0 * min_differential_pi_at_ceiling(yt, yc, dtau, pi_ceiling_pct / 100.0, 10.0, sharp=True)

    gt = [(g["y"].to_numpy(float), g["k"].to_numpy(bool)) for _, g in pd.DataFrame({"id": ids_t, "y": yt, "k": ~ft}).groupby("id", sort=True)]
    gc = [(g["y"].to_numpy(float), g["k"].to_numpy(bool)) for _, g in pd.DataFrame({"id": ids_c, "y": yc, "k": ~fc}).groupby("id", sort=True)]
    mt, mc = len(gt), len(gc)
    rng = np.random.default_rng(seed)

    dtau_b = np.full(n_boot, np.nan)
    boot_map = {k: np.full(n_boot, np.nan) for k in pt_vals}
    for b in range(n_boot):
        it = rng.integers(0, mt, size=mt)
        ic = rng.integers(0, mc, size=mc)
        ytb = np.concatenate([gt[i][0] for i in it])
        ktb = np.concatenate([gt[i][1] for i in it])
        ycb = np.concatenate([gc[i][0] for i in ic])
        kcb = np.concatenate([gc[i][1] for i in ic])
        if not ktb.any() or not kcb.any():
            continue
        dt_b = float(ytb[ktb].mean() - ytb.mean())
        dc_b = float(ycb[kcb].mean() - ycb.mean())
        dtau_val = dt_b - dc_b
        dtau_b[b] = dtau_val
        for label, dpi, dmu in frontier_specs:
            boot_map[label + "_sharp"][b] = 100.0 * contrast_breakdown_frontier(ytb, ycb, dtau_val, dpi, dmu, sharp=True)
            boot_map[label + "_range"][b] = 100.0 * contrast_breakdown_frontier(ytb, ycb, dtau_val, dpi, dmu, sharp=False)

    frontiers = {}
    for k, val in pt_vals.items():
        lo = float(np.nanquantile(boot_map[k], 0.025))
        hi = float(np.nanquantile(boot_map[k], 0.975))
        frontiers[k] = {
            "point_pct": round(val, 2),
            "ci_95_pct": [round(lo, 2), round(hi, 2)],
            "risk_tier": classify_risk_tier(val, lo, pi_ceiling_pct),
        }

    return {
        "tau0_prompt": round(tau0, 3),
        "delta_t": round(dt, 3),
        "delta_c": round(dc, 3),
        "delta_tau": round(dtau, 3),
        "delta_tau_ci_95": [round(float(np.nanquantile(dtau_b, 0.025)), 3), round(float(np.nanquantile(dtau_b, 0.975)), 3)],
        "cancellation_ratio_pct": round(100.0 * (1.0 - abs(dtau) / max(abs(dt), abs(dc), 1e-12)), 1),
        "nondiff_max_feasible_pi_pct": round(100.0 * max_feasible_nondiff_pi(yt, yc, delta_mu=0.0), 2),
        "min_dpi_star_dmu0_pct": round(dpi_star_dmu0, 2),
        "min_dpi_star_dmu10_pct": round(dpi_star_dmu10, 2),
        "frontiers": frontiers,
    }


def _cluster_boot_bounds(ids: np.ndarray, y: np.ndarray, flg: np.ndarray, B: int = 1000, seed: int = 2026) -> Dict[str, object]:
    ey_pt = float(y.mean())
    if not (~flg).any():
        return {
            "ey_prompt": ey_pt, "delta_prompt": np.nan, "delta_ci_95": [np.nan, np.nan],
            "pi_range_pct": np.nan, "pi_range_ci_95_pct": [np.nan, np.nan],
            "pi_sharp_pct": np.nan, "pi_sharp_ci_95_pct": [np.nan, np.nan],
            "pi_sharp_lcb_95_pct": np.nan,
        }
    delta_pt = float(y[~flg].mean() - ey_pt)
    rng_pt = breakdown_point_range(ey_pt, delta_pt)
    shp_pt = breakdown_point_sharp(y, delta_pt)

    tmp = pd.DataFrame({"id": ids, "y": y, "k": ~flg})
    groups = [(g["y"].to_numpy(float), g["k"].to_numpy(bool)) for _, g in tmp.groupby("id", sort=False)]
    m = len(groups)
    rng = np.random.default_rng(seed)
    delta_b = np.full(B, np.nan)
    rng_b = np.full(B, np.nan)
    shp_b = np.full(B, np.nan)
    for b in range(B):
        idx = rng.integers(0, m, size=m)
        yb = np.concatenate([groups[i][0] for i in idx])
        kb = np.concatenate([groups[i][1] for i in idx])
        if not kb.any():
            continue
        eyb = float(yb.mean())
        db = float(yb[kb].mean() - eyb)
        delta_b[b] = db
        rng_b[b] = breakdown_point_range(eyb, db)
        shp_b[b] = breakdown_point_sharp(yb, db)

    return {
        "ey_prompt": ey_pt,
        "delta_prompt": delta_pt,
        "delta_ci_95": [round(float(np.nanquantile(delta_b, 0.025)), 3), round(float(np.nanquantile(delta_b, 0.975)), 3)],
        "pi_range_pct": round(100.0 * rng_pt, 2),
        "pi_range_ci_95_pct": [round(100.0 * float(np.nanquantile(rng_b, 0.025)), 2), round(100.0 * float(np.nanquantile(rng_b, 0.975)), 2)],
        "pi_sharp_pct": round(100.0 * shp_pt, 2),
        "pi_sharp_ci_95_pct": [round(100.0 * float(np.nanquantile(shp_b, 0.025)), 2), round(100.0 * float(np.nanquantile(shp_b, 0.975)), 2)],
        "pi_sharp_lcb_95_pct": round(100.0 * float(np.nanquantile(shp_b, 0.05)), 2),
    }


def audit_esm_screening(
    df: pd.DataFrame,
    id_col: str,
    na_cols: Sequence[str],
    pa_cols: Sequence[str],
    na_bounds: Tuple[float, float] | None = None,
    pa_bounds: Tuple[float, float] | None = None,
    all_irv_cutoff: float = 0.10,
    incoh_cutoff: float = 0.285,
    pi_ceiling_pct: float = 15.0,
    n_boot: int = 1000,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if len(na_cols) < 2 or len(pa_cols) < 2:
        raise ValueError("audit_esm_screening requires at least 2 NA columns and 2 PA columns.")
    work = df.copy()
    for c in list(na_cols) + list(pa_cols):
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=[id_col] + list(na_cols) + list(pa_cols)).copy()
    if len(work) == 0:
        raise ValueError("No complete prompts remain after removing missing values.")
    work[id_col] = work[id_col].astype(str)
    na_mat = work[list(na_cols)].to_numpy(dtype=float)
    pa_mat = work[list(pa_cols)].to_numpy(dtype=float)

    na_min, na_max = na_bounds if na_bounds else (float(na_mat.min()), float(na_mat.max()))
    pa_min, pa_max = pa_bounds if pa_bounds else (float(pa_mat.min()), float(pa_mat.max()))
    na_rng = max(na_max - na_min, 1e-9)
    pa_rng = max(pa_max - pa_min, 1e-9)

    na_sd = na_mat.std(axis=1, ddof=1)
    pa_sd = pa_mat.std(axis=1, ddof=1)
    na_pct = np.clip(100.0 * (na_mat.mean(axis=1) - na_min) / na_rng, 0.0, 100.0)
    pa_pct = np.clip(100.0 * (pa_mat.mean(axis=1) - pa_min) / pa_rng, 0.0, 100.0)

    all_01 = np.column_stack([(na_mat - na_min) / na_rng, (pa_mat - pa_min) / pa_rng])
    all_sd_01 = all_01.std(axis=1, ddof=1)

    is_na_zero = na_sd == 0.0
    is_floor = is_na_zero & (na_pct <= 1e-6)
    is_na_irv10 = (na_sd / na_rng) <= 0.10
    is_all_zero = all_sd_01 <= 1e-9
    is_all_sd05 = all_sd_01 <= 0.05
    is_all_irv10 = all_sd_01 <= all_irv_cutoff
    is_all_mode60 = _mode_prop(all_01) >= 0.60
    incoh = np.sqrt(0.5 * ((na_sd / na_rng) ** 2 + (pa_sd / pa_rng) ** 2)) > incoh_cutoff
    is_vacr_nc = is_all_zero | ((~is_floor) & incoh)
    is_vacr_hyb = is_all_irv10 | ((~is_floor) & incoh)

    work["na_pct"] = na_pct
    work["pa_pct"] = pa_pct
    work["is_floor_na"] = is_floor
    work["flag_unipolar_na_zero"] = is_na_zero
    work["flag_unipolar_na_irv10"] = is_na_irv10
    work["flag_all_item_zero"] = is_all_zero
    work["flag_all_item_sd05"] = is_all_sd05
    work["flag_all_item_irv10"] = is_all_irv10
    work["flag_all_item_mode60"] = is_all_mode60
    work["flag_va_cr_no_contra"] = is_vacr_nc
    work["flag_va_cr_hybrid"] = is_vacr_hyb

    p_fl = work[is_floor].groupby(id_col)["pa_pct"].mean()
    p_nm = work[~is_na_zero].groupby(id_col)["pa_pct"].mean()
    pr = pd.DataFrame({"fl": p_fl, "nm": p_nm}).dropna()
    wp_lift = float((pr["fl"] - pr["nm"]).mean()) if len(pr) >= 3 else np.nan
    wp_se = float((pr["fl"] - pr["nm"]).std(ddof=1) / np.sqrt(len(pr))) if len(pr) >= 3 else np.nan
    pa_lift_ci_lo = wp_lift - 1.96 * wp_se if np.isfinite(wp_lift) and np.isfinite(wp_se) else np.nan

    ids_arr = work[id_col].to_numpy()
    full_pm = float(work.groupby(id_col)["na_pct"].mean().mean())
    rule_summary = {}
    for idx_r, (nm, flg) in enumerate([
        ("unipolar_na_zero", is_na_zero),
        ("unipolar_na_irv10", is_na_irv10),
        ("all_item_mode60", is_all_mode60),
        ("all_item_zero", is_all_zero),
        ("all_item_sd05", is_all_sd05),
        ("all_item_irv10", is_all_irv10),
        ("va_cr_no_contra", is_vacr_nc),
        ("va_cr_hybrid", is_vacr_hyb),
    ]):
        p_del = float(flg.mean())
        bp = _cluster_boot_bounds(ids_arr, na_pct, flg, B=n_boot, seed=2026 + idx_r * 31)
        shift = bp["delta_prompt"]
        pm = float(work[~flg].groupby(id_col)["na_pct"].mean().mean()) if (~flg).any() else np.nan
        fl_overlap = float(flg[is_floor].mean()) if is_floor.any() else 0.0
        # Three-tier finite-sample inference using two-sided 95% CI lower bound (= one-sided 97.5% LCB)
        ci_lo_sharp = bp["pi_sharp_ci_95_pct"][0]
        risk_tier = classify_risk_tier(bp["pi_sharp_pct"], ci_lo_sharp, pi_ceiling_pct)
        risk_tier_lcb95 = classify_risk_tier(bp["pi_sharp_pct"], bp["pi_sharp_lcb_95_pct"], pi_ceiling_pct)

        # Heuristic Adaptive-Audit rule (point-estimate breakdown + construct-lift check):
        delta_ci_lo = bp["delta_ci_95"][0]
        veto_bp = np.isfinite(bp["pi_sharp_pct"]) and (bp["pi_sharp_pct"] > pi_ceiling_pct)
        veto_comb = veto_bp or (
            np.isfinite(delta_ci_lo) and delta_ci_lo > 0.0
            and np.isfinite(pa_lift_ci_lo) and pa_lift_ci_lo > 0.0
            and fl_overlap > 0.50
        )
        rule_summary[nm] = {
            "deleted_pct": round(100.0 * p_del, 2),
            "floor_overlap_pct": round(100.0 * fl_overlap, 2),
            "prompt_mean_shift_delta": round(shift, 3) if np.isfinite(shift) else None,
            "delta_ci_95": bp["delta_ci_95"],
            "eq4a_pi_range_pct": bp["pi_range_pct"],
            "pi_range_ci_95_pct": bp["pi_range_ci_95_pct"],
            "eq4b_pi_sharp_pct": bp["pi_sharp_pct"],
            "pi_sharp_ci_95_pct": bp["pi_sharp_ci_95_pct"],
            "pi_sharp_lcb_95_pct": bp["pi_sharp_lcb_95_pct"],
            "risk_tier_ci95_lo": risk_tier,
            "risk_tier_lcb95": risk_tier_lcb95,
            "heuristic_adaptive_flag": "VETO (Heuristic floor-confounding risk)" if veto_comb else "INDETERMINATE (Proceed with sensitivity check)",
            "person_mean_na_shift": round(pm - full_pm, 3) if np.isfinite(pm) else None,
        }

    summary = {
        "n_participants": int(work[id_col].nunique()),
        "n_complete_prompts": int(len(work)),
        "na_item_share_pct": round(100.0 * len(na_cols) / (len(na_cols) + len(pa_cols)), 1),
        "pct_floor_na": round(float(100.0 * is_floor.mean()), 2),
        "pct_ceiling_na": round(float(100.0 * (na_pct >= 100.0 - 1e-6).mean()), 4),
        "floor_share_of_na_zero_pct": round(float(100.0 * is_floor.sum() / max(is_na_zero.sum(), 1)), 2),
        "within_person_pa_lift_pp": round(wp_lift, 2) if np.isfinite(wp_lift) else None,
        "within_person_pa_lift_se": round(wp_se, 2) if np.isfinite(wp_se) else None,
        "n_paired_for_pa_lift": int(len(pr)),
        "unscreened_prompt_mean_na_pct": round(float(na_pct.mean()), 2),
        "unscreened_person_mean_na_pct": round(full_pm, 2),
        "assumed_pi_ceiling_pct": pi_ceiling_pct,
        "rules": rule_summary,
    }
    return work, summary


def run_self_test() -> None:
    # 1. Core functional test + three-tier verification
    rng = np.random.default_rng(2026)
    n_fl, n_nm, n_st, n_rn = 400, 500, 50, 50
    na = np.vstack([np.ones((n_fl, 4)), rng.integers(1, 5, (n_nm, 4)), np.full((n_st, 4), 3.0), rng.integers(1, 6, (n_rn, 4))])
    pa = np.vstack([rng.integers(4, 6, (n_fl, 4)), rng.integers(2, 5, (n_nm, 4)), np.full((n_st, 4), 3.0), rng.integers(1, 6, (n_rn, 4))])
    df = pd.DataFrame(np.hstack([na, pa]), columns=["na1", "na2", "na3", "na4", "pa1", "pa2", "pa3", "pa4"])
    df["id"] = [f"P{i % 25:02d}" for i in range(len(df))]
    out, summ = audit_esm_screening(df, "id", ["na1", "na2", "na3", "na4"], ["pa1", "pa2", "pa3", "pa4"], (1, 5), (1, 5), n_boot=200)
    assert out["flag_all_item_irv10"].iloc[:n_fl].mean() == 0.0
    assert summ["rules"]["unipolar_na_zero"]["heuristic_adaptive_flag"].startswith("VETO")
    assert summ["rules"]["unipolar_na_zero"]["risk_tier_ci95_lo"] == "TIER_1_STATISTICALLY_SUPPORTED_VETO"
    assert summ["rules"]["all_item_irv10"]["risk_tier_ci95_lo"] == "TIER_3_INDETERMINATE_HARM_NOT_ESTABLISHED"
    assert summ["rules"]["unipolar_na_zero"]["eq4b_pi_sharp_pct"] >= summ["rules"]["unipolar_na_zero"]["eq4a_pi_range_pct"] - 1e-6

    # Explicit unit test of all three risk tiers (Cases A, B, C at pi_max=15%)
    assert classify_risk_tier(18.0, 16.0, 15.0) == "TIER_1_STATISTICALLY_SUPPORTED_VETO"
    assert classify_risk_tier(18.0, 8.0, 15.0) == "TIER_2_RISK_INDICATED_CI_SPANS_CEILING"
    assert classify_risk_tier(12.0, 9.0, 15.0) == "TIER_3_INDETERMINATE_HARM_NOT_ESTABLISHED"

    # 2. Edge-case stress tests: NaNs, single-prompt participant, constant floor dataset
    df_edge = df.iloc[:120].copy()
    df_edge.loc[0, "na1"] = np.nan
    df_edge.loc[1, "pa2"] = np.nan
    df_edge.loc[2, "id"] = "SINGLETON_P"
    _, summ_edge = audit_esm_screening(df_edge, "id", ["na1", "na2", "na3", "na4"], ["pa1", "pa2", "pa3", "pa4"], (1, 5), (1, 5), n_boot=100)
    assert summ_edge["n_complete_prompts"] == 118

    df_const = pd.DataFrame({
        "id": [f"P{i%5}" for i in range(20)],
        "na1": 1.0, "na2": 1.0, "na3": 1.0, "pa1": 5.0, "pa2": 4.0,
    })
    _, summ_const = audit_esm_screening(df_const, "id", ["na1", "na2", "na3"], ["pa1", "pa2"], (1, 5), (1, 5), n_boot=50)
    assert summ_const["rules"]["unipolar_na_zero"]["deleted_pct"] == 100.0
    assert summ_const["rules"]["unipolar_na_zero"]["prompt_mean_shift_delta"] is None
    assert summ_const["rules"]["unipolar_na_zero"]["risk_tier_ci95_lo"] == "TIER_NA_UNDEFINED"

    # 3. Exact discrete tie-splitting quantile-integral test (positive AND symmetric negative shift)
    # Positive: 20x0, 40x10, 40x50 (ey=24, lower 30% = 100/30 = 3.3333, Delta=+18 => pi*_sharp = 7/23 = 30.4348%)
    y_disc = np.array([0.0] * 20 + [10.0] * 40 + [50.0] * 40)
    y_ds = np.sort(y_disc)
    pref_d = np.concatenate([[0.0], np.cumsum(y_ds)])
    mu_30 = _trimmed_tail_mean(y_ds, pref_d, 0.30, "lower")
    assert abs(mu_30 - (100.0 / 30.0)) < 1e-9, f"Tie-splitting error: {mu_30}"
    r_rng = breakdown_point_range(float(y_disc.mean()), 18.0)
    r_shp = breakdown_point_sharp(y_disc, 18.0)
    assert abs(r_shp - (7.0 / 23.0)) < 1e-6, f"Expected 30.4348% (7/23), got {100*r_shp:.6f}%"
    assert r_shp > r_rng + 0.02

    # Symmetric negative-shift mirror: 100 - y_disc (40x50, 40x90, 20x100, Delta=-18 => pi*_sharp = 7/23 = 30.4348%)
    y_neg = 100.0 - y_disc
    r_shp_neg = breakdown_point_sharp(y_neg, -18.0)
    assert abs(r_shp_neg - (7.0 / 23.0)) < 1e-6, f"Negative-shift mirror error: {100*r_shp_neg:.6f}%"

    # 4. Two-arm between-group contrast frontier checks (Eqs. 5b-5d)
    yt_test = np.array([0.0] * 40 + [15.0] * 40 + [40.0] * 20)  # mean = 14
    yc_test = np.array([0.0] * 20 + [25.0] * 60 + [50.0] * 20)  # mean = 25, tau0 = -11
    tau0_t = float(yt_test.mean() - yc_test.mean())
    assert abs(tau0_t - (-11.0)) < 1e-9
    # Attenuating shift (+6): non-differential breakdown must be 1.0 (100%)
    assert contrast_breakdown_nondiff(tau0_t, +6.0) == 1.0
    # Amplifying shift (-6): non-differential breakdown = 6 / (6 + 22) = 3/14
    assert abs(contrast_breakdown_nondiff(tau0_t, -6.0) - (6.0 / 28.0)) < 1e-9
    # Sharp unrestricted strictly tightens range unrestricted when P(Y=100|C) = 0
    c_rng = contrast_breakdown_range(tau0_t, +6.0)
    c_shp = contrast_breakdown_sharp(yt_test, yc_test, +6.0)
    assert c_shp > c_rng + 0.01, f"Expected sharp > range, got {c_shp} vs {c_rng}"
    # Monotonicity along asymmetry frontier: nondiff >= (dpi=0, dmu=10) >= unrestricted_sharp >= unrestricted_range
    c_f10 = contrast_breakdown_frontier(yt_test, yc_test, +6.0, delta_pi=0.0, delta_mu=10.0, sharp=True)
    assert 1.0 >= c_f10 >= c_shp >= c_rng
    # Symmetry under arm swap (T <-> C flips signs of tau0 and delta_tau)
    c_shp_swap = contrast_breakdown_sharp(yc_test, yt_test, -6.0)
    assert abs(c_shp - c_shp_swap) < 1e-5

    # 5. Four-cell DiD unrestricted bounds (Eq. 5e): exact 2-arm vs 4-cell denominator check
    assert abs(contrast_breakdown_range(0.0, 4.0) - (4.0 / 204.0)) < 1e-12
    assert abs(did_breakdown_range(0.0, 4.0) - (4.0 / 404.0)) < 1e-12
    d_rng = did_breakdown_range(0.0, 4.0)
    d_shp = did_breakdown_sharp(yt_test, yt_test, yc_test, yc_test, 4.0)
    assert d_shp > d_rng + 1e-3, f"Expected 4-cell sharp > range, got {d_shp} vs {d_rng}"
    d_shp_neg = did_breakdown_sharp(yc_test, yc_test, yt_test, yt_test, -4.0)
    assert abs(d_shp - d_shp_neg) < 1e-5

    # 6. Eq. (5) vs Sharp Eq. (6) empirical-feasibility equivalence condition (V8.0 fix)
    # Case 6a: Disjoint supports Y_T in [60, 80] (mean 70) vs Y_C in [20, 40] (mean 30); tau0 = +40, Delta_tau = +10.
    # Range Eq. (5) gives 10 / (10 + 80) = 1/9 = 11.11%, whereas sharp Eq. (6) at (0,0) has pi_feas = 0
    # (no common mu_C exists in [60, 80] intersect [20, 40] = empty), so sharp Eq. (6) must return 1.0!
    yt_disj = np.linspace(60.0, 80.0, 101)
    yc_disj = np.linspace(20.0, 40.0, 101)
    assert max_feasible_nondiff_pi(yt_disj, yc_disj, delta_mu=0.0) == 0.0
    assert abs(contrast_breakdown_frontier(yt_disj, yc_disj, +10.0, 0.0, 0.0, sharp=False) - (10.0 / 90.0)) < 1e-9
    assert contrast_breakdown_frontier(yt_disj, yc_disj, +10.0, 0.0, 0.0, sharp=True) == 1.0

    # Case 6b: Overlapping supports where pi_nd <= pi_feas(0,0) => exact equivalence with Eq. (5)
    # yt_test (mean 14, range [0, 40]) vs yc_test (mean 25, range [0, 50]); tau0 = -11, Delta_tau = -6 => pi_nd = 6/28 = 21.43%
    pi_feas_ov = max_feasible_nondiff_pi(yt_test, yc_test, delta_mu=0.0)
    assert pi_feas_ov > 6.0 / 28.0
    assert abs(contrast_breakdown_frontier(yt_test, yc_test, -6.0, 0.0, 0.0, sharp=True) - (6.0 / 28.0)) < 1e-9

    # Case 6c: Partially overlapping supports where 0 < pi_feas(0,0) < pi_nd => sharp Eq. (6) returns 1.0
    # Y_T = [45]*5 + [70]*95 (mean 68.75), Y_C = [20]*95 + [50]*5 (mean 21.50), tau0 = +47.25, Delta_tau = +50
    # pi_nd = 50 / (50 + 94.5) = 34.60%, while tail intervals separate well below 34.60% (pi_feas ~ 10%)
    yt_part = np.array([45.0] * 5 + [70.0] * 95)
    yc_part = np.array([20.0] * 95 + [50.0] * 5)
    pi_feas_pt = max_feasible_nondiff_pi(yt_part, yc_part, delta_mu=0.0)
    pi_nd_pt = contrast_breakdown_nondiff(float(yt_part.mean() - yc_part.mean()), +50.0)
    assert 0.0 < pi_feas_pt < pi_nd_pt < 1.0
    assert contrast_breakdown_frontier(yt_part, yc_part, +50.0, 0.0, 0.0, sharp=True) == 1.0
    assert abs(contrast_breakdown_frontier(yt_part, yc_part, +50.0, 0.0, 0.0, sharp=False) - pi_nd_pt) < 1e-9

    # Case 6d: Attenuating shift (tau0 * Delta_tau <= 0) with pi_feas(0,0) < 1.0 (e.g., Geschwind-like):
    # Both Eq. (5) and Sharp Eq. (6) at (0,0) return boundary 1.0 even though 1.0 > pi_feas(0,0),
    # while max_feasible_nondiff_pi separately reports the upper empirical-compatibility limit pi_feas(0,0) < 1.0.
    assert 0.0 < pi_feas_ov < 1.0
    assert contrast_breakdown_nondiff(tau0_t, +6.0) == 1.0
    assert contrast_breakdown_frontier(yt_test, yc_test, +6.0, 0.0, 0.0, sharp=True) == 1.0
    assert contrast_breakdown_frontier(yt_test, yc_test, +6.0, 0.0, 0.0, sharp=False) == 1.0

    # Case 6e: Zero-shift boundary (Delta_tau = 0): screening leaves contrast unchanged, so harm condition
    # Delta_tau * (2*B_{tau,0} + Delta_tau) = 0 <= 0 holds already at pi = 0; Eq. (5) and Eq. (6) all return 0.0!
    assert contrast_breakdown_nondiff(tau0_t, 0.0) == 0.0
    assert contrast_breakdown_frontier(yt_test, yc_test, 0.0, 0.0, 0.0, sharp=True) == 0.0
    assert contrast_breakdown_frontier(yt_test, yc_test, 0.0, 0.0, 0.0, sharp=False) == 0.0
    assert contrast_breakdown_frontier(yt_disj, yc_disj, 0.0, 0.0, 0.0, sharp=True) == 0.0

    print("ALL V8.2 FUNCTIONAL, THREE-TIER, TWO-ARM FRONTIER, EQ5-6 FIVE-REGIME FEASIBILITY (INCL. ZERO-SHIFT), FOUR-CELL DiD & TIE-SPLITTING SELF-TESTS PASSED!")
    print(json.dumps({
        "unipolar_na_zero": summ["rules"]["unipolar_na_zero"],
        "all_item_irv10": summ["rules"]["all_item_irv10"],
        "discrete_tie_splitting_check": {
            "mu_lo_30": round(mu_30, 4), "pi_range": round(100 * r_rng, 2),
            "pi_sharp_pos": round(100 * r_shp, 4), "pi_sharp_neg_mirror": round(100 * r_shp_neg, 4),
        },
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="ESM Careless-Responding Selection-Bias & Horowitz-Manski Partial-Identification Audit Toolkit (v6.1).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--sep", default="\t")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--na-cols", help="Comma-separated NA item columns")
    ap.add_argument("--pa-cols", help="Comma-separated PA item columns")
    ap.add_argument("--pi-ceiling", type=float, default=15.0, help="Plausible contamination ceiling (%) for Eq. 4b audit flag")
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.input or not args.na_cols or not args.pa_cols:
        ap.print_help()
        return
    df = pd.read_csv(args.input, sep=args.sep)
    _, summ = audit_esm_screening(
        df, args.id_col,
        [c.strip() for c in args.na_cols.split(",")],
        [c.strip() for c in args.pa_cols.split(",")],
        pi_ceiling_pct=args.pi_ceiling,
    )
    txt = json.dumps(summ, indent=2)
    if args.output_json:
        args.output_json.write_text(txt, encoding="utf-8")
    else:
        print(txt)


if __name__ == "__main__":
    main()
