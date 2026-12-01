"""
step_A_merra2_modis_jja_breakyear.py
=====================================
EA-box JJA AOD time series — MERRA-2 (long record) + MODIS Combined (overlay).

step_A_merra2_jja_breakyear.ipynb 의 plot 양식 그대로, 한 panel 에 두 source overlay.
piecewise linear fit + breakyear T* + 95% CI 는 **MERRA-2 만** (MODIS 는 marker line).

Data
----
MERRA-2 monthly TOTEXTTAU (long record, default 1980-2023).
MODIS Combined Dark Target + Deep Blue AOD@550 (default 2005~). 자료는 2000-2026 보유.

CONFIG 블록 + CLI args 로 세부 옵션 조절.

CLI
---
  conda activate p3.11_cpu
  python analysis/step_A_merra2_modis_jja_breakyear.py
  python analysis/step_A_merra2_modis_jja_breakyear.py --modis-start 2003
  python analysis/step_A_merra2_modis_jja_breakyear.py --no-ci
  python analysis/step_A_merra2_modis_jja_breakyear.py --no-modis  # MERRA-2 만
  python analysis/step_A_merra2_modis_jja_breakyear.py --output /tmp/test.png

Output
------
  compound/figure/step_A_merra2_modis_jja_ea_aod_breakyear.png
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)
if _COMPOUND not in sys.path:
    sys.path.insert(0, _COMPOUND)
from utils import area_mean, jja_annual_mean, piecewise_linear_fit  # noqa: E402


# ============================================================================
# CONFIG  ★ 옵션 자유롭게 수정
# ============================================================================
# --- MERRA-2 ---
MERRA2_DIR        = '/atmdata3/MERRA/MERRA2/M2TMNXAER/Extinction_AOT'
MERRA2_FILE_TMPL  = 'MERRA2_100.tavgM_2d_aer_Nx.{yr}.nc4.nc4'
MERRA2_VAR        = 'TOTEXTTAU'
MERRA2_YEAR_RANGE = (1980, 2023)   # piecewise fit & plot 범위

# --- MODIS ---
MODIS_NC_DIR      = '/geodata1/MODIS/monthly_aod550_combined'
MODIS_FILE_TMPL   = 'modis_aod550_{yr}.nc'
MODIS_VAR         = 'aod550'
MODIS_YEAR_RANGE  = (2005, 2023)   # plot 시작 연도 (자료 자체는 2000-2026 보유)

# --- EA box (compound/ standard region) ---
EA_BOX_LON   = ( 95.0, 133.0)
EA_BOX_LAT   = ( 20.0,  53.0)
EA_BOX_LABEL = 'EA_95-133E_20-53N'

# --- MERRA-2 line style ---
MERRA2_COLOR  = 'k'
MERRA2_MARKER = 'o'
MERRA2_MS     = 6
MERRA2_LW     = 1.5
MERRA2_LABEL  = 'MERRA-2'

# --- MODIS line style ---
MODIS_COLOR   = 'dodgerblue'
MODIS_MARKER  = 'D'
MODIS_MS      = 6
MODIS_LW      = 1.5
MODIS_LABEL   = 'MODIS'

# --- piecewise fit / CI overlay (MERRA-2 only) ---
FIT_COLOR     = 'dimgray'        # MERRA-2 piecewise fit dashed line (어두운 회색계열)
FIT_LW        = 1.5
FIT_LS        = '--'
T_LINE_COLOR  = 'crimson'        # T* break year vline (CI 색과 일치, fit과 분리)
T_LINE_LW     = 1.0
T_LINE_ALPHA  = 1
CI_COLOR      = 'crimson'
CI_ALPHA      = 0.10

# --- MODIS post-T* trend (linear fit, MODIS_TREND_START 부터 plot 끝까지) ---
MODIS_TREND_START = 2011         # MODIS 추세 fit 시작 연도 (default: T*=2011 정합)
MODIS_TREND_COLOR = 'midnightblue'       # 어두운 남색계열 (예: 'navy', 'midnightblue', '#1a3a72')
MODIS_TREND_LW    = 1.5
MODIS_TREND_LS    = '--'

# --- general plot options ---
FIG_SIZE   = (9, 4.5)
FIG_DPI    = 300
SHOW_TITLE = False
TITLE      = 'MERRA-2 vs MODIS JJA AOD (East Asia)'
SHOW_GRID  = False
LEGEND_KW  = dict(frameon=False, prop={'style': 'italic', 'size': 14},
                  loc='upper left')
SPINES_OFF = ('top', 'right')      # open box
XLABEL     = ''
YLABEL     = 'AOD'
LABEL_SIZE = 14

# --- output path ---
FIG_PATH = os.path.join(_COMPOUND, 'figure',
                        'step_A_merra2_modis_jja_ea_aod_breakyear.png')

# ============================================================================


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def load_merra2_jja_ts(year_start: int, year_end: int,
                       lon_range: Tuple[float, float],
                       lat_range: Tuple[float, float]
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """MERRA-2 EA box JJA annual mean (cos-lat area weighted). Returns (years, ts)."""
    files = []
    for yr in range(year_start, year_end + 2):    # +1 buffer for season-crossing
        fp = os.path.join(MERRA2_DIR, MERRA2_FILE_TMPL.format(yr=yr))
        if os.path.exists(fp):
            files.append(fp)
    if not files:
        raise FileNotFoundError(f'No MERRA-2 files in {MERRA2_DIR}')
    ds = xr.open_mfdataset(files, combine='by_coords')[[MERRA2_VAR]]
    ds = ds.sel(lat=slice(lat_range[0], lat_range[1]),
                lon=slice(lon_range[0], lon_range[1]))
    arr = ds[MERRA2_VAR].values
    lat = ds['lat'].values
    times = pd.DatetimeIndex(ds['time'].values)
    ds.close()
    ts_m = area_mean(arr, lat)
    ts_a, yr_a = jja_annual_mean(ts_m, times.month.values, times.year.values)
    keep = (yr_a >= year_start) & (yr_a <= year_end) & np.isfinite(ts_a)
    return yr_a[keep], ts_a[keep]


def load_modis_jja_ts(year_start: int, year_end: int,
                      lon_range: Tuple[float, float],
                      lat_range: Tuple[float, float]
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """MODIS EA box JJA annual mean (cos-lat weighted, NaN-aware).
    Returns (years, ts).
    """
    files = []
    for yr in range(year_start, year_end + 1):
        fp = os.path.join(MODIS_NC_DIR, MODIS_FILE_TMPL.format(yr=yr))
        if os.path.exists(fp):
            files.append(fp)
    if not files:
        raise FileNotFoundError(f'No MODIS nc files in {MODIS_NC_DIR}')
    ds = xr.open_mfdataset(files, combine='by_coords')[[MODIS_VAR]]
    da = ds[MODIS_VAR].sel(lat=slice(lat_range[0], lat_range[1]),
                            lon=slice(lon_range[0], lon_range[1]))
    da_jja = da.where(da['time'].dt.month.isin([6, 7, 8]), drop=True)
    weights = np.cos(np.deg2rad(da_jja['lat']))
    ts = da_jja.weighted(weights).mean(dim=['lat', 'lon'], skipna=True)
    ts_yr = ts.groupby(ts['time'].dt.year).mean(dim='time', skipna=True)
    yrs = ts_yr['year'].values.astype(int)
    vals = ts_yr.values.astype(float)
    ds.close()
    keep = np.isfinite(vals) & (yrs >= year_start) & (yrs <= year_end)
    return yrs[keep], vals[keep]


# ---------------------------------------------------------------------------
# Plot  ★ 사용자 수정 가능 영역
# ---------------------------------------------------------------------------
def plot_overlay(yr_m2, ts_m2, fit, y_fit,
                 yr_md, ts_md,
                 md_trend_x, md_trend_y,
                 save_path: str,
                 show_fit: bool = True,
                 show_ci: bool = True,
                 show_modis: bool = True,
                 show_modis_trend: bool = True) -> None:
    fig, ax = plt.subplots(1, 1, figsize=FIG_SIZE)

    # MERRA-2 line
    ax.plot(yr_m2, ts_m2,
            f'{MERRA2_MARKER}-', color=MERRA2_COLOR,
            lw=MERRA2_LW, ms=MERRA2_MS, label=MERRA2_LABEL, zorder=3)

    # piecewise fit dashed (MERRA-2 only) — line graph 위로 (zorder=5)
    if show_fit:
        ax.plot(yr_m2, y_fit, FIT_LS, color=FIT_COLOR, lw=FIT_LW, zorder=5)

    # T* vline + 95% CI band (MERRA-2 only)
    T = fit['T']; Tlo, Thi = fit['T_ci95']
    ax.axvline(T, color=T_LINE_COLOR, ls='--', lw=T_LINE_LW, alpha=T_LINE_ALPHA, zorder=1)
    if show_ci:
        ax.axvspan(Tlo, Thi, color=CI_COLOR, alpha=CI_ALPHA,
                   label=f'95% CI [{Tlo}, {Thi}], T*={T}', zorder=0)

    # MODIS overlay
    if show_modis and yr_md is not None and len(yr_md) > 0:
        ax.plot(yr_md, ts_md,
                f'{MODIS_MARKER}-', color=MODIS_COLOR,
                lw=MODIS_LW, ms=MODIS_MS, label=MODIS_LABEL, zorder=4)

    # MODIS post-T* trend dashed (linear OLS, no CI) — line graph 위로 (zorder=5)
    if show_modis_trend and md_trend_x is not None and len(md_trend_x) >= 2:
        ax.plot(md_trend_x, md_trend_y, MODIS_TREND_LS, color=MODIS_TREND_COLOR,
                lw=MODIS_TREND_LW, zorder=5)

    if SHOW_TITLE:
        ax.set_title(TITLE, loc='left', fontweight='bold')
    ax.set_xlabel(XLABEL, size=LABEL_SIZE)
    ax.set_ylabel(YLABEL, size=LABEL_SIZE)
    ax.legend(**LEGEND_KW)
    if SHOW_GRID:
        ax.grid(True, alpha=0.3)
    for s in SPINES_OFF:
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'figure saved: {save_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='MERRA-2 + MODIS JJA AOD overlay (CI fit on MERRA-2 only).')
    ap.add_argument('--merra2-start', type=int, default=MERRA2_YEAR_RANGE[0])
    ap.add_argument('--merra2-end',   type=int, default=MERRA2_YEAR_RANGE[1])
    ap.add_argument('--modis-start',  type=int, default=MODIS_YEAR_RANGE[0])
    ap.add_argument('--modis-end',    type=int, default=MODIS_YEAR_RANGE[1])
    ap.add_argument('--no-ci',    action='store_true', help='95% CI band 끔')
    ap.add_argument('--no-fit',   action='store_true', help='piecewise fit dashed line 끔')
    ap.add_argument('--no-modis', action='store_true', help='MODIS overlay 끔')
    ap.add_argument('--no-modis-trend', action='store_true',
                    help='MODIS post-T* trend dashed line 끔')
    ap.add_argument('--modis-trend-start', type=int, default=MODIS_TREND_START,
                    help=f'MODIS trend fit 시작 연도 (default: {MODIS_TREND_START})')
    ap.add_argument('--output', default=FIG_PATH, help=f'저장 경로 (default: {FIG_PATH})')
    args = ap.parse_args()

    print(f'EA box: lon{EA_BOX_LON}, lat{EA_BOX_LAT}')

    # --- MERRA-2 ---
    print(f'[MERRA-2] loading {args.merra2_start}-{args.merra2_end} ...')
    yr_m2, ts_m2 = load_merra2_jja_ts(args.merra2_start, args.merra2_end,
                                       EA_BOX_LON, EA_BOX_LAT)
    print(f'  n={len(yr_m2)}  mean={ts_m2.mean():.4f}')

    # piecewise fit (MERRA-2 only)
    fit = piecewise_linear_fit(yr_m2, ts_m2)
    T = fit['T']
    b1, b2, a = fit['b1'], fit['b2'], fit['a']
    Tlo, Thi = fit['T_ci95']
    y_fit = np.where(yr_m2 <= T, a + b1 * (yr_m2 - T), a + b2 * (yr_m2 - T))
    print(f'  T*={T}  95% CI [{Tlo}, {Thi}]')
    print(f'  b1={b1:+.5f}/yr (p={fit["p_b1"]:.4f})')
    print(f'  b2={b2:+.5f}/yr (p={fit["p_b2"]:.4f})')

    # --- MODIS ---
    yr_md, ts_md = None, None
    md_trend_x, md_trend_y = None, None
    md_slope, md_pval, md_n_trend = None, None, 0
    if not args.no_modis:
        print(f'[MODIS] loading {args.modis_start}-{args.modis_end} ...')
        yr_md, ts_md = load_modis_jja_ts(args.modis_start, args.modis_end,
                                          EA_BOX_LON, EA_BOX_LAT)
        print(f'  n={len(yr_md)}  mean={ts_md.mean():.4f}')

        # MODIS post-T* linear trend (OLS, no CI)
        mask = yr_md >= args.modis_trend_start
        if mask.sum() >= 2:
            x = yr_md[mask].astype(float)
            y = ts_md[mask].astype(float)
            res = stats.linregress(x, y)
            md_slope = float(res.slope)
            md_pval  = float(res.pvalue)
            md_n_trend = int(mask.sum())
            md_trend_x = x
            md_trend_y = md_slope * x + float(res.intercept)
            print(f'  trend ({args.modis_trend_start}-{args.modis_end}, '
                  f'n={md_n_trend}): slope={md_slope:+.5f}/yr  p={md_pval:.4f}')

    plot_overlay(yr_m2, ts_m2, fit, y_fit,
                 yr_md, ts_md,
                 md_trend_x, md_trend_y,
                 save_path=args.output,
                 show_fit=not args.no_fit,
                 show_ci=not args.no_ci,
                 show_modis=not args.no_modis,
                 show_modis_trend=not args.no_modis_trend)

    # ── Trend Summary (terminal, 한글) ──
    print()
    print('=== Trend Summary ===')
    print(f"MERRA-2 (1980 ~ T*={fit['T']})       증가추세 b1 = "
          f"{fit['b1']:+.5f}/yr  (p={fit['p_b1']:.4f})")
    print(f"MERRA-2 (T*={fit['T']} ~ {args.merra2_end})    감소추세 b2 = "
          f"{fit['b2']:+.5f}/yr  (p={fit['p_b2']:.4f})")
    if md_slope is not None:
        print(f"MODIS   ({args.modis_trend_start} ~ {args.modis_end}, n={md_n_trend})  "
              f"감소추세 b  = {md_slope:+.5f}/yr  (p={md_pval:.4f})")


if __name__ == '__main__':
    main()
