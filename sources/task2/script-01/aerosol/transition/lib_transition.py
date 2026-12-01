"""Grid-wise transition year (τ) detection.

Algorithm (plan_transition_detection.md §1-§4):
  1. Compute running linear trend β(t) in a window of length W centered at t.
  2. Find year τ where β crosses +→−.
  3. 3-stage filter:
     (a) significance: β around τ is significant (p < p_thresh) on both sides.
     (b) durability: β stays negative for ≥ min_persist years after τ.
     (c) amplitude: |β_before − β_after| > amp_thresh (default: global median).

Ensemble: per-member τ map → median, IQR, valid fraction.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from typing import Dict, Optional

import numpy as np
from scipy import stats


DEFAULT_N_WORKERS = min(16, os.cpu_count() or 1)


# ---------------------------------------------------------------------------
# Running trend with AR(1)-corrected p-value
# ---------------------------------------------------------------------------
def _lag1_corr(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 4:
        return 0.0
    r = np.corrcoef(x[:-1], x[1:])[0, 1]
    return float(np.clip(r, -0.999, 0.999))


def _trend_pval(years: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """OLS slope + AR(1)-corrected two-sided p-value."""
    n = len(y)
    if n < 4 or np.any(np.isnan(y)):
        return np.nan, np.nan
    x = years.astype(np.float64)
    slope, intercept, r, _, _ = stats.linregress(x, y)
    resid = y - (slope * x + intercept)
    r1 = _lag1_corr(resid)
    n_eff = max(n * (1 - r1) / (1 + r1), 3.0)
    r_c = np.clip(r, -0.999, 0.999)
    t_eff = r_c * np.sqrt(n_eff - 2) / np.sqrt(max(1 - r_c ** 2, 1e-10))
    p = 2 * stats.t.sf(np.abs(t_eff), df=n_eff - 2)
    return float(slope), float(p)


def running_trend(
    ts: np.ndarray, years: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """β(t) centered running trend + p-value. Window edges → NaN.

    ts: shape (N,). Returns (beta, p) each shape (N,).
    """
    n = len(ts)
    beta = np.full(n, np.nan)
    pval = np.full(n, np.nan)
    half = window // 2
    for i in range(half, n - half + (1 if window % 2 else 0)):
        lo = i - half
        hi = lo + window
        if hi > n:
            break
        y = ts[lo:hi]
        yr = years[lo:hi]
        if np.any(np.isnan(y)):
            continue
        b, p = _trend_pval(yr, y)
        beta[i] = b
        pval[i] = p
    return beta, pval


# ---------------------------------------------------------------------------
# τ detection for a single β(t)
# ---------------------------------------------------------------------------
def detect_tau(
    beta: np.ndarray,
    pval: np.ndarray,
    years: np.ndarray,
    min_persist: int = 5,
    p_thresh: float = 0.1,
    amp_thresh: Optional[float] = None,
    rule: str = 'first',
) -> Dict[str, float]:
    """Find first (or largest) + → − transition passing 3-stage filter.

    Returns dict with keys: tau, beta_before, beta_after, amplitude, valid.
    valid=False when no transition passes; tau=NaN in that case.
    """
    res = dict(tau=np.nan, beta_before=np.nan, beta_after=np.nan,
               amplitude=np.nan, valid=False)

    n = len(beta)
    scored = []
    for i in range(1, n):
        if np.isnan(beta[i]) or np.isnan(beta[i - 1]):
            continue
        # Sign-flip candidate: + → −
        if not (beta[i - 1] > 0 and beta[i] < 0):
            continue

        # (b) durability: next min_persist β values all negative
        end = min(n, i + min_persist)
        seg = beta[i:end]
        if len(seg) < min_persist or np.any(np.isnan(seg)) or np.any(seg >= 0):
            continue

        # Reference points offset by min_persist (away from flip where β→0)
        i_ref_pre = max(0, i - min_persist)
        i_ref_post = min(n - 1, i + min_persist - 1)
        b_pre, b_post = beta[i_ref_pre], beta[i_ref_post]
        p_pre, p_post = pval[i_ref_pre], pval[i_ref_post]
        if any(np.isnan(v) for v in (b_pre, b_post, p_pre, p_post)):
            continue

        # (a) significance at the reference points
        if not (b_pre > 0 and p_pre < p_thresh):
            continue
        if not (b_post < 0 and p_post < p_thresh):
            continue

        # (c) amplitude (use reference β, not the near-zero flip β)
        amp = abs(b_pre - b_post)
        if amp_thresh is not None and amp < amp_thresh:
            continue

        scored.append((i, amp, b_pre, b_post))

    if not scored:
        return res

    if rule == 'max_amp':
        i_sel, amp_sel, b_pre_sel, b_post_sel = max(scored, key=lambda t: t[1])
    else:  # 'first'
        i_sel, amp_sel, b_pre_sel, b_post_sel = scored[0]

    res.update(
        tau=float(years[i_sel]),
        beta_before=float(b_pre_sel),
        beta_after=float(b_post_sel),
        amplitude=float(amp_sel),
        valid=True,
    )
    return res


# ---------------------------------------------------------------------------
# Gridwise τ field
# ---------------------------------------------------------------------------
def _row_running_trend(args):
    """Worker: compute running β, p for one latitude row."""
    j, data_row, years, window = args
    nyear, nlon = data_row.shape
    betas = np.full((nyear, nlon), np.nan)
    pvals = np.full((nyear, nlon), np.nan)
    for k in range(nlon):
        ts = data_row[:, k]
        if np.all(np.isnan(ts)):
            continue
        b, p = running_trend(ts, years, window)
        betas[:, k] = b
        pvals[:, k] = p
    return j, betas, pvals


def compute_tau_field(
    data: np.ndarray,
    years: np.ndarray,
    window: int,
    min_persist: int = 5,
    p_thresh: float = 0.1,
    amp_thresh: Optional[float] = None,
    rule: str = 'first',
    n_workers: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Compute τ map from (nyear, nlat, nlon) data.

    Two-pass: 1) collect all candidate amplitudes → median → amp_thresh,
              2) apply filter. If amp_thresh provided, skip pass 1.

    Parallelism: the running-trend phase (heaviest) is split over latitude
    rows via multiprocessing. Set n_workers=1 to disable.
    """
    ny, nlat, nlon = data.shape
    tau = np.full((nlat, nlon), np.nan)
    bb = np.full((nlat, nlon), np.nan)
    ba = np.full((nlat, nlon), np.nan)
    amp = np.full((nlat, nlon), np.nan)

    if n_workers is None:
        n_workers = DEFAULT_N_WORKERS

    beta_all = np.full(data.shape, np.nan)
    pval_all = np.full(data.shape, np.nan)
    tasks = [(j, data[:, j, :], years, window) for j in range(nlat)]

    if n_workers > 1 and nlat > 1:
        with mp.Pool(n_workers) as pool:
            for j, b, p in pool.imap_unordered(
                _row_running_trend, tasks, chunksize=max(1, nlat // (n_workers * 4))
            ):
                beta_all[:, j, :] = b
                pval_all[:, j, :] = p
    else:
        for t in tasks:
            j, b, p = _row_running_trend(t)
            beta_all[:, j, :] = b
            pval_all[:, j, :] = p

    # Pass 1: candidate amplitude distribution for auto threshold
    # Uses the same offset-based reference points as detect_tau to keep the
    # threshold on the same scale as the values being compared.
    if amp_thresh is None:
        amps = []
        for j in range(nlat):
            for k in range(nlon):
                b = beta_all[:, j, k]
                for i in range(1, ny):
                    if np.isnan(b[i]) or np.isnan(b[i - 1]):
                        continue
                    if not (b[i - 1] > 0 and b[i] < 0):
                        continue
                    i_pre = max(0, i - min_persist)
                    i_post = min(ny - 1, i + min_persist - 1)
                    b_pre, b_post = b[i_pre], b[i_post]
                    if np.isnan(b_pre) or np.isnan(b_post):
                        continue
                    amps.append(abs(b_pre - b_post))
        amp_thresh_used = float(np.median(amps)) if amps else 0.0
    else:
        amp_thresh_used = float(amp_thresh)

    for j in range(nlat):
        for k in range(nlon):
            r = detect_tau(
                beta_all[:, j, k], pval_all[:, j, k], years,
                min_persist=min_persist, p_thresh=p_thresh,
                amp_thresh=amp_thresh_used, rule=rule,
            )
            if r['valid']:
                tau[j, k] = r['tau']
                bb[j, k] = r['beta_before']
                ba[j, k] = r['beta_after']
                amp[j, k] = r['amplitude']

    return dict(
        tau=tau, beta_before=bb, beta_after=ba, amplitude=amp,
        amp_thresh=amp_thresh_used,
    )


def compute_tau_ensemble(
    data: np.ndarray,
    years: np.ndarray,
    window: int,
    min_persist: int = 5,
    p_thresh: float = 0.1,
    amp_thresh: Optional[float] = None,
    rule: str = 'first',
    n_workers: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Per-member τ → median, IQR, valid fraction.

    data: (nmem, nyear, nlat, nlon)
    """
    nmem = data.shape[0]
    tau_mem = []
    bb_mem = []
    ba_mem = []
    amp_mem = []
    amp_thresh_used = None
    for m in range(nmem):
        print(f'    member {m + 1}/{nmem}', flush=True)
        r = compute_tau_field(
            data[m], years, window,
            min_persist=min_persist, p_thresh=p_thresh,
            amp_thresh=amp_thresh, rule=rule, n_workers=n_workers,
        )
        tau_mem.append(r['tau'])
        bb_mem.append(r['beta_before'])
        ba_mem.append(r['beta_after'])
        amp_mem.append(r['amplitude'])
        if amp_thresh_used is None:
            amp_thresh_used = r['amp_thresh']

    tau_arr = np.stack(tau_mem, axis=0)       # (nmem, lat, lon)
    bb_arr = np.stack(bb_mem, axis=0)
    ba_arr = np.stack(ba_mem, axis=0)
    amp_arr = np.stack(amp_mem, axis=0)

    with np.errstate(all='ignore'):
        tau_med = np.nanmedian(tau_arr, axis=0)
        q75 = np.nanpercentile(tau_arr, 75, axis=0)
        q25 = np.nanpercentile(tau_arr, 25, axis=0)
        tau_iqr = q75 - q25
        valid_frac = np.mean(~np.isnan(tau_arr), axis=0)
        bb_med = np.nanmedian(bb_arr, axis=0)
        ba_med = np.nanmedian(ba_arr, axis=0)
        amp_med = np.nanmedian(amp_arr, axis=0)

    return dict(
        tau_member=tau_arr,
        tau_median=tau_med,
        tau_iqr=tau_iqr,
        valid_frac=valid_frac,
        beta_before_median=bb_med,
        beta_after_median=ba_med,
        amplitude_median=amp_med,
        amp_thresh=amp_thresh_used,
    )
