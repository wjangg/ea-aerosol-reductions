"""
step_A3_modis_jja_aod_diff_map.py
==================================
MODIS Combined Dark Target + Deep Blue AOD@550nm — JJA difference map.

step_A3_merra2_jja_aod_diff_map.py 구조 그대로, 변수만 MODIS aod550 으로 swap.
같은 figure 양식 (CONFIG, plot_diff_map, --mode/--vlim CLI) 유지.

세 mode 지원 (CLI `--mode` 로 선택):
  - mean    : (P2 mean) − (P1 mean)         — AOD 절대 변화량  [aod550]
  - trend   : β_P2 − β_P1 = Δβ              — AOD trend 가속/감속  [aod550 / yr]
  - p2trend : β_P2 단독                      — P2 (cleanup era) trend 만  [aod550 / yr]
                  여기서 β = per-grid OLS slope of JJA-mean AOD vs year.

Domain (default) : 70-170°E, 5-55°N (East Asia, reference 도메인 일치).
Periods (default):
  P1 = 2005-2014  (Samset 2025 baseline)
  P2 = 2014-2023  (Samset 2025 cleanup era; 양 끝 포함, 2014 양쪽 공유)

출력
----
  compound/figure/step_A3_modis_jja_aod_diff_map_{mode}.png

사용자 수정 포인트 (모두 파일 상단 CONFIG 블록):
  - DOMAIN_LON, DOMAIN_LAT          : map 범위
  - P1_RANGE, P2_RANGE              : 두 period 의 (start, end) — 양 끝 포함
  - COLORMAP                        : 색상
  - VLIM_MEAN, VLIM_TREND, VLIM_P2TREND : mode 별 ±스케일 (CLI `--vlim` 으로 override)
  - N_LEVELS                        : contourf 단계 수
  - TITLE_*                         : title 문자열
  - FIG_*                           : figsize/dpi
plot_diff_map() 내부 (gridline, coastline 두께 등) 도 자유롭게 수정.

CLI
---
  conda activate p3.11_cpu
  python analysis/step_A3_modis_jja_aod_diff_map.py                 # default: mean, vlim=0.20
  python analysis/step_A3_modis_jja_aod_diff_map.py --mode trend    # Δβ
  python analysis/step_A3_modis_jja_aod_diff_map.py --mode mean --vlim 0.10
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)


# ============================================================================
# CONFIG  ★ 이 블록 수정으로 figure 옵션 자유롭게 조정 가능
# ============================================================================
MODIS_NC_DIR  = '/geodata1/MODIS/monthly_aod550_combined'
FILE_TMPL     = 'modis_aod550_{yr}.nc'
VAR           = 'aod550'

# Map domain
DOMAIN_LON = (70.0, 170.0)
DOMAIN_LAT = ( 5.0,  55.0)

# EA box overlay (compound/ standard region) — None 으로 두면 box 안 그림.
EA_BOX_LON = ( 95.0, 133.0)
EA_BOX_LAT = ( 20.0,  53.0)
EA_BOX_LW  = 1.5
EA_BOX_COL = 'k'

# Two JJA periods (양 끝 포함, 사용자 표기 그대로)
P1_RANGE = (2005, 2014)
P2_RANGE = (2014, 2023)

# Colormap settings
COLORMAP     = 'PiYG_r'         # 다른 옵션: 'BrBG', 'coolwarm', 'PuOr_r', 'seismic'
VLIM_MEAN    = 0.30             # ±VLIM for --mode mean    (aod550)
VLIM_TREND   = 0.05             # ±VLIM for --mode trend   (aod550 / yr)
VLIM_P2TREND = 0.05             # ±VLIM for --mode p2trend (aod550 / yr)
N_LEVELS     = 21               # contourf 단계 (홀수 → 0 중앙)

# Title (mode 별)
TITLE_MEAN    = 'MODIS JJA AOD mean difference'
TITLE_TREND   = 'MODIS JJA AOD trend difference'
TITLE_P2TREND = 'MODIS JJA AOD trend (P2 only)'

# Figure size / dpi
FIG_SIZE = (7, 4)
FIG_DPI  = 300

# Cartopy projection
PROJ_DATA = ccrs.PlateCarree()
PROJ_MAP  = ccrs.PlateCarree(central_longitude=120)

# Save path (mode 자동 삽입)
FIG_PATH_TMPL = os.path.join(_COMPOUND, 'figure',
                             'step_A3_modis_jja_aod_diff_map_{mode}.png')

# ============================================================================


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_modis_jja_grid(year_start: int, year_end: int,
                        lon_range: Tuple[float, float],
                        lat_range: Tuple[float, float]
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (jja_year_mean, lat, lon, years).

    jja_year_mean shape: (n_year, nlat, nlon) — JJA(6,7,8) 의 연도별 mean.
    """
    files = []
    for yr in range(year_start, year_end + 1):
        fp = os.path.join(MODIS_NC_DIR, FILE_TMPL.format(yr=yr))
        if os.path.exists(fp):
            files.append(fp)
        else:
            print(f'  [WARN] missing: {fp}', file=sys.stderr)
    if not files:
        raise FileNotFoundError(f'No MODIS nc files under {MODIS_NC_DIR}')

    ds = xr.open_mfdataset(files, combine='by_coords')[[VAR]]
    ds = ds.sel(lat=slice(lat_range[0], lat_range[1]),
                lon=slice(lon_range[0], lon_range[1]))
    da = ds[VAR]
    times = pd.DatetimeIndex(da['time'].values)
    months = times.month
    years  = times.year

    # JJA monthly only
    jja_mask = (months == 6) | (months == 7) | (months == 8)
    da_jja = da.isel(time=jja_mask)
    yrs_jja = years[jja_mask]
    arr = da_jja.values                        # (n_jja_month, nlat, nlon)
    lat = da_jja['lat'].values
    lon = da_jja['lon'].values
    ds.close()

    # Annual JJA mean (3 month nanmean)
    uniq_yrs = np.array(sorted(set(yrs_jja)))
    out = np.full((uniq_yrs.size, arr.shape[1], arr.shape[2]),
                  np.nan, dtype=np.float32)
    for iy, yr in enumerate(uniq_yrs):
        sel = (yrs_jja == yr)
        if sel.sum() == 0:
            print(f'  [WARN] year {yr}: 0 JJA months')
            continue
        out[iy] = np.nanmean(arr[sel], axis=0)
        if sel.sum() < 3:
            print(f'  [WARN] year {yr}: only {int(sel.sum())} JJA months')
    return out, lat, lon, uniq_yrs


def period_mean(jja_year: np.ndarray, years: np.ndarray,
                period: Tuple[int, int]) -> Tuple[np.ndarray, int]:
    """Per-grid temporal mean of JJA AOD over `period` (양 끝 포함).

    Returns (mean_field, n_year).
    """
    sel = (years >= period[0]) & (years <= period[1])
    n = int(sel.sum())
    if n == 0:
        raise ValueError(f'no years in period {period}')
    return np.nanmean(jja_year[sel], axis=0), n


def period_trend(jja_year: np.ndarray, years: np.ndarray,
                 period: Tuple[int, int]) -> Tuple[np.ndarray, int]:
    """Per-grid OLS slope (β) of JJA-mean AOD vs year (NaN-aware)."""
    sel = (years >= period[0]) & (years <= period[1])
    n = int(sel.sum())
    if n < 2:
        raise ValueError(f'insufficient years in period {period} (n={n})')
    y = jja_year[sel]                                 # (n, nlat, nlon)
    x = years[sel].astype(np.float64)
    x_centered = x - x.mean()
    var_x = float((x_centered ** 2).sum())
    with np.errstate(invalid='ignore'):
        slope = np.nansum(y * x_centered[:, None, None], axis=0) / var_x
    # mask pixels with all-NaN
    all_nan = np.all(np.isnan(y), axis=0)
    slope[all_nan] = np.nan
    return slope.astype(np.float32), n


# ---------------------------------------------------------------------------
# Plot  ★ 사용자 수정 가능 영역
# ---------------------------------------------------------------------------
def plot_diff_map(diff: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                  p1: Tuple[int, int], p2: Tuple[int, int],
                  n1: int, n2: int, save_path: str,
                  vlim: float, cb_label: str, title_kind: str,
                  period_label: str = '',
                  title_override: str | None = None) -> None:
    """Plot per-grid diff field as a diverging contourf map (Cartopy)."""
    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_subplot(1, 1, 1, projection=PROJ_MAP)

    extent = [DOMAIN_LON[0], DOMAIN_LON[1], DOMAIN_LAT[0], DOMAIN_LAT[1]]
    ax.set_extent(extent, crs=PROJ_DATA)

    levels = np.linspace(-vlim, +vlim, N_LEVELS)
    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=+vlim)

    cs = ax.contourf(lon, lat, diff,
                     levels=levels, cmap=COLORMAP, norm=norm,
                     extend='both', transform=PROJ_DATA)

    ax.coastlines(linewidth=0.8, color='k')
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor='gray', alpha=0.6)

    if EA_BOX_LON is not None and EA_BOX_LAT is not None:
        lo1, lo2 = EA_BOX_LON
        la1, la2 = EA_BOX_LAT
        ax.plot([lo1, lo2, lo2, lo1, lo1],
                [la1, la1, la2, la2, la1],
                color=EA_BOX_COL, linewidth=EA_BOX_LW,
                transform=PROJ_DATA, zorder=5)

    gl = ax.gridlines(draw_labels=True, color='none')
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {'size': 9}
    gl.ylabel_style = {'size': 9}

    cbar = fig.colorbar(cs, ax=ax, orientation='vertical',
                        pad=0.02, shrink=0.7, aspect=20,
                        ticks=np.linspace(-vlim, +vlim, 5))
    cbar.set_label(cb_label, fontsize=12)
    cbar.ax.tick_params(labelsize=9)
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:g}'))

    if period_label:
        ax.text(0.985, 0.025, period_label,
                transform=ax.transAxes,
                ha='right', va='bottom',
                fontsize=12, color='k', zorder=6)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'figure saved: {save_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser(
        description='MODIS JJA AOD550 map: mean diff / Δβ trend / P2 single trend.')
    ap.add_argument('--mode', choices=['mean', 'trend', 'p2trend'], default='mean',
                    help='mean: P2 mean − P1 mean. '
                         'trend: β_P2 − β_P1 (Δβ). '
                         'p2trend: β_P2 단독. default: mean')
    ap.add_argument('--vlim', type=float, default=None,
                    help='Override colorbar ±VLIM. '
                         'default: VLIM_MEAN=0.20 / VLIM_TREND=VLIM_P2TREND=0.05')
    args = ap.parse_args()

    mode = args.mode
    if args.vlim is not None:
        vlim = args.vlim
    elif mode == 'mean':
        vlim = VLIM_MEAN
    elif mode == 'trend':
        vlim = VLIM_TREND
    else:
        vlim = VLIM_P2TREND
    fig_path = FIG_PATH_TMPL.format(mode=mode)

    yr_min = min(P1_RANGE[0], P2_RANGE[0])
    yr_max = max(P1_RANGE[1], P2_RANGE[1])
    print(f'mode = {mode}, vlim = ±{vlim}')
    print(f'load MODIS JJA AOD {yr_min}-{yr_max}, '
          f'domain lon{DOMAIN_LON} lat{DOMAIN_LAT} ...')
    jja_year, lat, lon, years = load_modis_jja_grid(
        yr_min, yr_max, DOMAIN_LON, DOMAIN_LAT,
    )
    print(f'  shape (year, lat, lon) = {jja_year.shape}, '
          f'years {years.min()}-{years.max()}')

    if mode == 'mean':
        v_p1, n1 = period_mean(jja_year, years, P1_RANGE)
        v_p2, n2 = period_mean(jja_year, years, P2_RANGE)
        diff = v_p2 - v_p1
        cb_label = 'Δ AOD'
        title_kind = 'diff (P2 − P1)'
        period_label = (rf'$\mu$({P2_RANGE[0]}-{P2_RANGE[1]})''\n'
                        rf' vs $\mu$({P1_RANGE[0]}-{P1_RANGE[1]})')
        print(f'  P1 ({P1_RANGE[0]}-{P1_RANGE[1]}, n={n1}) mean : '
              f'{np.nanmean(v_p1):+.4f}, max {np.nanmax(v_p1):+.4f}')
        print(f'  P2 ({P2_RANGE[0]}-{P2_RANGE[1]}, n={n2}) mean : '
              f'{np.nanmean(v_p2):+.4f}, max {np.nanmax(v_p2):+.4f}')
        print(f'  diff (P2−P1)   mean : {np.nanmean(diff):+.4f}, '
              f'min {np.nanmin(diff):+.4f}, max {np.nanmax(diff):+.4f}')
        title_override = TITLE_MEAN
    elif mode == 'trend':
        v_p1, n1 = period_trend(jja_year, years, P1_RANGE)
        v_p2, n2 = period_trend(jja_year, years, P2_RANGE)
        diff = v_p2 - v_p1
        cb_label = r'$\Delta\beta$ AOD (/yr)'
        title_kind = 'trend diff (β_P2 − β_P1)'
        period_label = (rf'$\beta$({P2_RANGE[0]}-{P2_RANGE[1]})''\n'
                        rf'vs $\beta$({P1_RANGE[0]}-{P1_RANGE[1]})')
        print(f'  P1 β: mean {np.nanmean(v_p1):+.5f}, '
              f'min {np.nanmin(v_p1):+.5f}, max {np.nanmax(v_p1):+.5f} [/yr]')
        print(f'  P2 β: mean {np.nanmean(v_p2):+.5f}, '
              f'min {np.nanmin(v_p2):+.5f}, max {np.nanmax(v_p2):+.5f} [/yr]')
        print(f'  Δβ : mean {np.nanmean(diff):+.5f}, '
              f'min {np.nanmin(diff):+.5f}, max {np.nanmax(diff):+.5f} [/yr]')
        title_override = TITLE_TREND
    else:                                          # 'p2trend'
        v_p2, n2 = period_trend(jja_year, years, P2_RANGE)
        n1 = 0
        diff = v_p2
        cb_label = r'$\beta$ AOD (/yr)'
        title_kind = f'trend β P2 ({P2_RANGE[0]}-{P2_RANGE[1]})'
        period_label = rf'$\beta$({P2_RANGE[0]}-{P2_RANGE[1]})'
        print(f'  P2 β: mean {np.nanmean(v_p2):+.5f}, '
              f'min {np.nanmin(v_p2):+.5f}, max {np.nanmax(v_p2):+.5f} [/yr]')
        title_override = TITLE_P2TREND

    plot_diff_map(diff, lat, lon, P1_RANGE, P2_RANGE, n1, n2, fig_path,
                  vlim=vlim, cb_label=cb_label, title_kind=title_kind,
                  period_label=period_label,
                  title_override=title_override)


if __name__ == '__main__':
    main()
