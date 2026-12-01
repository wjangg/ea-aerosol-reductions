"""
step_A5_modis_obs_vs_ramip.py
=============================
step_A5 의 MODIS 버전 — Samset 2025 Fig 1d 양식 EA box AOD change (관측 vs RAMIP
forced) 시계열, obs source 만 MERRA-2 → MODIS Combined Terra+Aqua 로 교체.

설계 결정 (2026-05-05 plan-modis 세션):
  - obs = MODIS, EA ours box JJA, OBS_RANGE = (2010, 2023), anchor 2010
  - obs scalar (csv) = mean(2014-2023) − mean(2005-2014)  (Samset Fig 1a 방식)
  - RAMIP = step_A5 와 동일 (cache_jja od550aer, ours box JJA, MMM forced
    2015-2049, ±1σ inter-model)
  - RAMIP scalar (csv) = mean(2035-2049) of forced
  - figure layout = step_A5 와 동일 (이중 x축, top=obs, bottom=RAMIP)

출력:
  figure/step_A5_modis_obs_vs_ramip.png
  analysis/cache/step_A5_modis_obs_vs_ramip.csv
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)


# ============================================================================
# CONFIG
# ============================================================================
# 관측 — MODIS Combined
MODIS_DIR  = '/geodata1/MODIS/monthly_aod550_combined'
MODIS_TMPL = 'modis_aod550_{yr}.nc'
OBS_VAR    = 'aod550'
OBS_RANGE  = (2010, 2023)
ANCHOR_OBS = 2010
# Samset Fig 1a 방식 두 기간 평균 차이 (사용자 지정 2014-23 vs 2005-14)
OBS_PERIOD_LATE  = (2014, 2023)
OBS_PERIOD_EARLY = (2005, 2014)

# RAMIP (step_A5 와 동일)
CACHE_JJA_ROOT = '/geodata3/ginseng15/compound/ramip/cache_jja'
RAMIP_VAR      = 'od550aer'
RAMIP_RANGE    = (2015, 2049)
RAMIP_PERIOD_LATE = (2035, 2049)
MODELS = (
    'UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
    'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
    'MIROC6', 'EC-Earth3-AerChem',
)
EXP_SSP = 'ssp370'
EXP_EAS = 'ssp370-eas126aer'

# EA box (cos-lat weighted, ours canonical)
EA_BOX_LAT = (20.0, 53.0)
EA_BOX_LON = ( 95.0, 133.0)

# Style
COLOR_OBS    = 'k'
COLOR_RAMIP  = 'crimson'
LINE_LW      = 2
DASHED_LW    = 1.0
DASHED_STYLE = (0, (4, 3))

FIG_SIZE = (8, 4.5)
DPI      = 300
YLIM     = None

# Output
FIG_PATH = os.path.join(_COMPOUND, 'figure',
                        'step_A5_modis_obs_vs_ramip.png')
CSV_PATH = os.path.join(_COMPOUND, 'analysis', 'cache',
                        'step_A5_modis_obs_vs_ramip.csv')

# ============================================================================


# ---------------------------------------------------------------------------
# NaN-safe cos-lat box mean (MODIS cloud mask 결측 대응)
# ---------------------------------------------------------------------------
def cos_lat_box_mean_nansafe(arr, lat, lon):
    lat_m = (lat >= EA_BOX_LAT[0]) & (lat <= EA_BOX_LAT[1])
    lon_m = (lon >= EA_BOX_LON[0]) & (lon <= EA_BOX_LON[1])
    sub = arr[..., lat_m, :][..., lon_m]
    w = np.cos(np.deg2rad(lat[lat_m]))
    w_full = np.broadcast_to(w[:, None], sub.shape[-2:]).astype(np.float64)
    finite = np.isfinite(sub)
    sub_clean = np.where(finite, sub, 0.0).astype(np.float64)
    weights = w_full * finite
    num = (sub_clean * weights).sum(axis=(-2, -1))
    den = weights.sum(axis=(-2, -1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def cos_lat_box_mean(arr, lat, lon):
    """non-NaN-safe cos-lat box mean (RAMIP 용 — finite assumed)."""
    lat_m = (lat >= EA_BOX_LAT[0]) & (lat <= EA_BOX_LAT[1])
    lon_m = (lon >= EA_BOX_LON[0]) & (lon <= EA_BOX_LON[1])
    sub = arr[..., lat_m, :][..., lon_m]
    w = np.cos(np.deg2rad(lat[lat_m]))
    w_full = np.broadcast_to(w[:, None], sub.shape[-2:])
    return (sub * w_full).sum(axis=(-2, -1)) / w_full.sum()


# ---------------------------------------------------------------------------
# MODIS 관측
# ---------------------------------------------------------------------------
def load_modis_jja_eamean(year_start: int, year_end: int):
    """JJA EA box mean per year, MODIS Combined."""
    years, vals = [], []
    for yr in range(year_start, year_end + 1):
        fp = os.path.join(MODIS_DIR, MODIS_TMPL.format(yr=yr))
        if not os.path.exists(fp):
            print(f'  [WARN] missing: {fp}', file=sys.stderr)
            continue
        ds = xr.open_dataset(fp)
        da = ds[OBS_VAR]
        lat = da['lat'].values; lon = da['lon'].values
        jja = da.isel(time=[5, 6, 7]).mean('time', skipna=True).values
        ea = cos_lat_box_mean_nansafe(jja, lat, lon)
        years.append(yr); vals.append(float(ea))
        ds.close()
    return np.array(years, dtype=int), np.array(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# RAMIP per-model forced (step_A5 와 동일)
# ---------------------------------------------------------------------------
def load_per_model_eamean(model: str, exp: str):
    p = os.path.join(CACHE_JJA_ROOT, model,
                     f'{exp}_ensmean_{RAMIP_VAR}_jja.nc')
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    ds = xr.open_dataset(p)
    arr = ds[RAMIP_VAR].values                              # (yr, mo, lat, lon)
    years = ds['year'].values.astype(int)
    lat = ds['lat'].values; lon = ds['lon'].values
    ds.close()
    arr_jja = arr.mean(axis=1)                              # (yr, lat, lon)
    ts = cos_lat_box_mean(arr_jja, lat, lon)
    return years, ts


def build_ramip_forced():
    forced_per_model = []
    yrs_ref = None
    for m in MODELS:
        yrs_s, ts_s = load_per_model_eamean(m, EXP_SSP)
        yrs_e, ts_e = load_per_model_eamean(m, EXP_EAS)
        if not np.array_equal(yrs_s, yrs_e):
            raise ValueError(f'{m}: year mismatch ssp vs eas')
        if yrs_ref is None:
            yrs_ref = yrs_s
        elif not np.array_equal(yrs_s, yrs_ref):
            raise ValueError(f'{m}: year axis differs from reference')
        forced_per_model.append(ts_e - ts_s)
    forced = np.stack(forced_per_model, axis=0)             # (n_model, n_year)
    mmm = forced.mean(axis=0)
    std = forced.std(axis=0, ddof=1)
    return yrs_ref, mmm, std, forced


def period_mean(years, vals, period):
    sel = (years >= period[0]) & (years <= period[1])
    return float(np.nanmean(vals[sel]))


# ---------------------------------------------------------------------------
def plot_fig(yrs_obs, val_obs_anom,
             yrs_ramip, mmm_forced, std_forced):
    fig, ax_b = plt.subplots(figsize=FIG_SIZE)
    ax_t = ax_b.twiny()

    # RAMIP MMM forced (bottom axis, crimson)
    sel_r = (yrs_ramip >= RAMIP_RANGE[0]) & (yrs_ramip <= RAMIP_RANGE[1])
    yr_r = yrs_ramip[sel_r]
    mmm_r = mmm_forced[sel_r]
    std_r = std_forced[sel_r]
    line_r, = ax_b.plot(yr_r, mmm_r, color=COLOR_RAMIP, lw=LINE_LW, label='RAMIP')
    ax_b.plot(yr_r, mmm_r + std_r, color=COLOR_RAMIP, lw=DASHED_LW, ls=DASHED_STYLE)
    ax_b.plot(yr_r, mmm_r - std_r, color=COLOR_RAMIP, lw=DASHED_LW, ls=DASHED_STYLE)

    ax_b.axhline(0, color='k', lw=1, ls='-', zorder=-1)

    # MODIS (top axis, black)
    sel_o = (yrs_obs >= OBS_RANGE[0]) & (yrs_obs <= OBS_RANGE[1])
    yr_o = yrs_obs[sel_o]
    val_o = val_obs_anom[sel_o]
    line_o, = ax_t.plot(yr_o, val_o, color=COLOR_OBS, lw=LINE_LW, label='MODIS')

    ax_b.set_xlim(RAMIP_RANGE[0], RAMIP_RANGE[1])
    ax_b.tick_params(axis='x', colors=COLOR_RAMIP, labelsize=10)
    ax_b.spines['bottom'].set_color(COLOR_RAMIP)
    ax_b.spines['top'].set_visible(False)

    ax_t.set_xlim(OBS_RANGE[0], OBS_RANGE[1])
    ax_t.tick_params(axis='x', colors=COLOR_OBS, labelsize=10)
    ax_t.spines['top'].set_color(COLOR_OBS)
    ax_t.spines['bottom'].set_visible(False)

    ax_b.set_ylabel('AOD', fontsize=12)
    if YLIM is not None:
        ax_b.set_ylim(YLIM)

    handles = [line_o, line_r]
    labels  = [h.get_label() for h in handles]
    ax_b.legend(handles, labels, loc='lower left', fontsize=12,
                frameon=False, prop={'style': 'italic', 'size': 12})

    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'figure saved: {FIG_PATH}')


def save_csv(yrs_obs, vals_obs_raw, val_obs_anom,
             yrs_ramip, mmm_forced, std_forced, forced_per_model,
             obs_late, obs_early, obs_diff,
             ramip_late_mmm, ramip_late_std):
    # 시계열 (observation anchor anomaly + ramip MMM forced)
    obs_df = pd.DataFrame({
        'year_obs': pd.Series(yrs_obs),
        'modis_aod_raw': pd.Series(vals_obs_raw),
        'modis_aod_anom_vs_2010': pd.Series(val_obs_anom),
    })
    ramip_df = pd.DataFrame({
        'year_ramip': pd.Series(yrs_ramip),
        'ramip_mmm_forced': pd.Series(mmm_forced),
        'ramip_inter_model_std_yearly': pd.Series(std_forced),
    })
    ts_df = pd.concat([obs_df, ramip_df], axis=1)

    # Summary scalar (Samset 정합)
    summary_df = pd.DataFrame([dict(
        obs_period_early=f'{OBS_PERIOD_EARLY[0]}-{OBS_PERIOD_EARLY[1]}',
        obs_period_late=f'{OBS_PERIOD_LATE[0]}-{OBS_PERIOD_LATE[1]}',
        obs_early_mean=obs_early,
        obs_late_mean=obs_late,
        obs_diff_late_minus_early=obs_diff,
        ramip_period_late=f'{RAMIP_PERIOD_LATE[0]}-{RAMIP_PERIOD_LATE[1]}',
        ramip_late_mmm_forced=ramip_late_mmm,
        ramip_late_inter_model_std=ramip_late_std,
        n_models=int(len(MODELS)),
    )])

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    # 두 dataframe 합치기 — wide format (timeseries 위, summary 아래에 별도 row)
    with open(CSV_PATH, 'w') as f:
        f.write('# === SUMMARY (Samset 정합 두 기간 평균 차이 + RAMIP 2035-49) ===\n')
        summary_df.to_csv(f, index=False)
        f.write('\n# === TIMESERIES (obs anchor 2010 anomaly + RAMIP MMM forced yearly) ===\n')
        ts_df.to_csv(f, index=False)
    print(f'csv saved   : {CSV_PATH}')


def main():
    print(f'load MODIS EA AOD JJA ({OBS_RANGE[0]}-{OBS_RANGE[1]}, anchor {ANCHOR_OBS}) ...')
    # 두 기간 평균 차이 계산은 OBS_PERIOD_EARLY/LATE 모두 cover 필요
    yr_lo = min(OBS_RANGE[0], OBS_PERIOD_EARLY[0], ANCHOR_OBS)
    yr_hi = max(OBS_RANGE[1], OBS_PERIOD_LATE[1], ANCHOR_OBS)
    yrs_o, vals_o = load_modis_jja_eamean(yr_lo, yr_hi)
    print(f'  loaded {len(yrs_o)} years: {yrs_o[0]}-{yrs_o[-1]}')

    if ANCHOR_OBS not in yrs_o:
        raise ValueError(f'anchor year {ANCHOR_OBS} not found in MODIS')
    anchor_val = float(vals_o[yrs_o == ANCHOR_OBS][0])
    val_anom = vals_o - anchor_val
    print(f'  anchor MODIS AOD ({ANCHOR_OBS}) = {anchor_val:.4f}')

    obs_late  = period_mean(yrs_o, vals_o, OBS_PERIOD_LATE)
    obs_early = period_mean(yrs_o, vals_o, OBS_PERIOD_EARLY)
    obs_diff  = obs_late - obs_early
    print(f'  obs late  ⟨{OBS_PERIOD_LATE[0]}-{OBS_PERIOD_LATE[1]}⟩  '
          f'= {obs_late:+.4f}')
    print(f'  obs early ⟨{OBS_PERIOD_EARLY[0]}-{OBS_PERIOD_EARLY[1]}⟩  '
          f'= {obs_early:+.4f}')
    print(f'  obs diff (late − early)                 '
          f'= {obs_diff:+.4f}  ← Samset Fig 1a 방식')

    sel_o = (yrs_o >= OBS_RANGE[0]) & (yrs_o <= OBS_RANGE[1])
    print(f'  range mean anom ({OBS_RANGE[0]}-{OBS_RANGE[1]}) = '
          f'{np.nanmean(val_anom[sel_o]):+.4f}, '
          f'min {np.nanmin(val_anom[sel_o]):+.4f}, '
          f'max {np.nanmax(val_anom[sel_o]):+.4f}')

    print(f'\nload RAMIP forced (eas − ssp) MMM, {len(MODELS)} models ...')
    yrs_r, mmm_r, std_r, forced_per = build_ramip_forced()
    sel_r = (yrs_r >= RAMIP_RANGE[0]) & (yrs_r <= RAMIP_RANGE[1])
    print(f'  range mean forced = {np.nanmean(mmm_r[sel_r]):+.4f}, '
          f'mean ±1σ = ±{np.nanmean(std_r[sel_r]):.4f}, '
          f'end value (year {yrs_r[sel_r][-1]}): {mmm_r[sel_r][-1]:+.4f}')

    sel_late_r = (yrs_r >= RAMIP_PERIOD_LATE[0]) & (yrs_r <= RAMIP_PERIOD_LATE[1])
    ramip_late_mmm = float(np.nanmean(mmm_r[sel_late_r]))
    # per-model late mean → inter-model std (Samset Fig 1d caption 정합)
    late_per_model = forced_per[:, sel_late_r].mean(axis=1)
    ramip_late_std = float(np.nanstd(late_per_model, ddof=1))
    print(f'  ramip ⟨{RAMIP_PERIOD_LATE[0]}-{RAMIP_PERIOD_LATE[1]}⟩ '
          f'forced = {ramip_late_mmm:+.4f} ± {ramip_late_std:.4f} '
          f'(inter-model std)')

    save_csv(yrs_o, vals_o, val_anom, yrs_r, mmm_r, std_r, forced_per,
             obs_late, obs_early, obs_diff,
             ramip_late_mmm, ramip_late_std)
    plot_fig(yrs_o, val_anom, yrs_r, mmm_r, std_r)


if __name__ == '__main__':
    main()
