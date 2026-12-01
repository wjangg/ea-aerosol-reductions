"""Shared helpers for compound/ (Fast-track Diagnosis).

Keep this module thin — only logic that is genuinely reused across
analysis scripts. Heavy algorithmic code (e.g. grid-wise τ detection)
lives in aerosol/transition/lib_transition.py and is imported from
there when needed.
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np
from scipy import stats

# Expose aerosol/transition library for reuse (AR(1)-corrected trend etc.)
_AEROSOL_TRANS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'aerosol', 'transition',
)
if _AEROSOL_TRANS not in sys.path:
    sys.path.insert(0, _AEROSOL_TRANS)


# ---------------------------------------------------------------------------
# Area mean with cos-lat weighting
# ---------------------------------------------------------------------------
def area_mean(
    arr: np.ndarray, lat: np.ndarray, lat_axis: int = -2
) -> np.ndarray:
    """Cosine-latitude weighted area mean over (lat, lon) trailing dims.

    arr: (..., nlat, nlon)
    lat: (nlat,)
    Returns: (...) — lat and lon dimensions averaged out.
    """
    w = np.cos(np.deg2rad(lat))
    w = w / w.sum()
    # Broadcast weights along lat axis; mean over lon first, then weighted lat.
    lon_mean = np.nanmean(arr, axis=-1)  # (..., nlat)
    return np.nansum(lon_mean * w, axis=-1)


# ---------------------------------------------------------------------------
# JJA annual mean from a monthly time axis
# ---------------------------------------------------------------------------
def jja_annual_mean(
    arr: np.ndarray, months: np.ndarray, years: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate monthly array to JJA (Jun/Jul/Aug) annual mean.

    arr:    (nmonth, ...) leading-time array
    months: (nmonth,) 1-12 integer
    years:  (nmonth,) integer calendar year
    Returns: (arr_jja, years_jja) with nyear = unique(years[jja_mask]).
    """
    mask = np.isin(months, [6, 7, 8])
    arr_m = arr[mask]
    yr_m = years[mask]
    years_out = np.unique(yr_m)
    out = np.full((len(years_out),) + arr.shape[1:], np.nan, dtype=np.float64)
    for iy, yr in enumerate(years_out):
        sel = yr_m == yr
        if sel.sum() == 3:  # require all 3 months present
            out[iy] = np.nanmean(arr_m[sel], axis=0)
    return out, years_out


# ---------------------------------------------------------------------------
# 1-break piecewise linear regression
# ---------------------------------------------------------------------------
def piecewise_linear_fit(
    years: np.ndarray,
    y: np.ndarray,
    t_min: int | None = None,
    t_max: int | None = None,
) -> dict:
    """Exhaustive-search 1-breakpoint piecewise linear fit.

    Model: y(t) = a1 + b1*(t - T) for t <= T, a2 + b2*(t - T) for t > T,
    with continuity a1 = a2 at t = T.

    Returns dict with:
      T        : break year (int)
      b1, b2   : slopes (per year) before / after T
      se_b1, se_b2, p_b1, p_b2 : OLS SE + p-values per segment
      ssr_min  : minimum SSR at T*
      ssr_profile : dict {candidate_year -> SSR}
      T_ci95   : (T_lo, T_hi) from ΔSSR <= chi2(df=1, 0.95) approximation
    """
    years = np.asarray(years, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    assert years.shape == y.shape

    lo = int(years.min() + 3) if t_min is None else int(t_min)
    hi = int(years.max() - 3) if t_max is None else int(t_max)
    candidates = np.arange(lo, hi + 1)

    best = None
    ssr_profile = {}
    for T in candidates:
        mask1 = years <= T
        mask2 = years > T
        if mask1.sum() < 3 or mask2.sum() < 3:
            continue
        x1 = years[mask1].astype(np.float64) - T
        x2 = years[mask2].astype(np.float64) - T
        y1 = y[mask1]
        y2 = y[mask2]
        # Continuity at t = T via shared intercept a.
        # Model matrix: [1, x1 (for seg1); 1, x2*0 + 0?] — simplest:
        # independent segments, then enforce continuity by joint fit.
        # Build design: columns = [a, b1, b2]; x1 rows: [1, x1, 0];
        # x2 rows: [1, 0, x2].
        n1, n2 = len(x1), len(x2)
        X = np.zeros((n1 + n2, 3), dtype=np.float64)
        X[:n1, 0] = 1.0
        X[:n1, 1] = x1
        X[n1:, 0] = 1.0
        X[n1:, 2] = x2
        Y = np.concatenate([y1, y2])
        coef, resid, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
        a, b1, b2 = coef
        yhat = X @ coef
        ssr = float(np.sum((Y - yhat) ** 2))
        ssr_profile[int(T)] = ssr
        if best is None or ssr < best['ssr']:
            # Per-segment OLS stats for reporting
            s1, _, _, p1, se1 = stats.linregress(x1, y1)
            s2, _, _, p2, se2 = stats.linregress(x2, y2)
            best = dict(
                T=int(T), a=float(a), b1=float(b1), b2=float(b2),
                se_b1=float(se1), se_b2=float(se2),
                p_b1=float(p1), p_b2=float(p2),
                ssr=ssr,
            )

    if best is None:
        raise RuntimeError('piecewise fit failed — no valid break year')

    # 95% CI via ΔSSR <= chi2(1, 0.95) = 3.841 on profile likelihood
    # assuming sigma^2 ≈ ssr_min / n ⇒ threshold in SSR units.
    n = len(y)
    sigma2 = best['ssr'] / max(n - 3, 1)
    ssr_thresh = best['ssr'] + 3.841 * sigma2
    T_in_ci = [T for T, s in ssr_profile.items() if s <= ssr_thresh]
    if T_in_ci:
        T_lo, T_hi = min(T_in_ci), max(T_in_ci)
    else:
        T_lo, T_hi = best['T'], best['T']

    return dict(
        **best,
        ssr_profile=ssr_profile,
        T_ci95=(int(T_lo), int(T_hi)),
    )


# ---------------------------------------------------------------------------
# Δβ test (Welch's t-test on slopes)
# ---------------------------------------------------------------------------
def dbeta_test(
    years: np.ndarray,
    y: np.ndarray,
    T_star: int,
) -> dict:
    """Split at T_star; OLS slopes on each side; Welch t-test on Δβ = β2 − β1.

    Returns: b1, b2, se_b1, se_b2, dbeta, t_stat, p_two_sided, df_welch.
    """
    years = np.asarray(years, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m1 = years <= T_star
    m2 = years > T_star
    s1 = stats.linregress(years[m1], y[m1])
    s2 = stats.linregress(years[m2], y[m2])
    se1, se2 = s1.stderr, s2.stderr
    dbeta = s2.slope - s1.slope
    t_stat = dbeta / np.sqrt(se1 ** 2 + se2 ** 2)
    # Welch-Satterthwaite df
    num = (se1 ** 2 + se2 ** 2) ** 2
    den = (se1 ** 4) / max(m1.sum() - 2, 1) + (se2 ** 4) / max(m2.sum() - 2, 1)
    df = num / den if den > 0 else np.nan
    p = 2 * stats.t.sf(np.abs(t_stat), df=df) if np.isfinite(df) else np.nan
    return dict(
        b1=float(s1.slope), b2=float(s2.slope),
        se_b1=float(se1), se_b2=float(se2),
        dbeta=float(dbeta),
        t_stat=float(t_stat), p_two_sided=float(p), df_welch=float(df),
    )
