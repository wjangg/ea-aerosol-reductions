"""
step_A6_compound_freq_ea_timeseries.py
======================================
EA box JJA 1980-2023 의 4 종 compound month frequency 시계열.
Stage A breakyear figure 양식 — single panel, 마커 line, 범례 좌상단.

  - warmwet (Hot-Wet)   : red
  - warmdry (Hot-Dry)   : darkgoldenrod
  - coldwet (Cool-Wet)  : lightseagreen
  - colddry (Cool-Dry)  : blue

Input: /geodata3/ginseng15/compound/jja/compound_freq_<type>_jja_1980-2023.nc
       (변수 'count' = months per JJA, dims year × lat × lon)

EA box (cos-lat weighted, land-only) area-mean per year → 4 시계열.

Output:
  compound/figure/step_A6_compound_freq_ea_timeseries.png
  compound/analysis/cache/step_A6_compound_freq_ea_timeseries.csv

CLI:
  conda activate p3.11_cpu
  python analysis/step_A6_compound_freq_ea_timeseries.py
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
if _COMPOUND not in sys.path:
    sys.path.insert(0, _COMPOUND)
from utils import piecewise_linear_fit                              # noqa: E402


# ============================================================================
# CONFIG  ★ 사용자 옵션 수정은 이 블록에서만 ★
# ============================================================================
JJA_DIR    = '/geodata3/ginseng15/compound/jja'
LSM_PATH   = '/metdata3/ginseng15/ERA5.landseamask.nc'

# 4 type → (label, color)
COMPOUND_TYPES = [
    ('warmwet', 'Hot-Humid',  'red'),
    ('warmdry', 'Hot-Dry',    'darkgoldenrod'),
    ('coldwet', 'Cool-Humid', 'lightseagreen'),
    ('colddry', 'Cool-Dry',   'blue'),
]

# EA box (cos-lat weighted, land-only)
EA_BOX_LAT = (20.0, 53.0)
EA_BOX_LON = ( 95.0, 133.0)
USE_LAND_MASK = True

# Year range
YEAR_RANGE = (1980, 2023)

# Plot 양식 (Stage A breakyear 양식 — `'o-' color='k' lw=1.0 ms=4`)
LINE_LW     = 1.0
MARKER      = 'o'
MARKER_SIZE = 4
LEGEND_LOC  = 'upper left'

# 2×2 panel 의 Stevens 사분면 배치 (row-major (a)(b)(c)(d) ordering)
# (row, col) | label | tag :
#   (0, 0) Cool-Wet  (a)         (0, 1) Hot-Wet  (b)
#   (1, 0) Cool-Dry  (c)         (1, 1) Hot-Dry  (d)
PANEL_LAYOUT = {
    'coldwet': (0, 0, '(a) Cool-Humid'),
    'warmwet': (0, 1, '(b) Hot-Humid'),
    'colddry': (1, 0, '(c) Cool-Dry'),
    'warmdry': (1, 1, '(d) Hot-Dry'),
}

# Figure size (2×2)
FIG_SIZE  = (9, 6.5)
DPI       = 300
HSPACE    = 0.30
WSPACE    = 0.18

# Y label
Y_LABEL = 'Frequency (months / JJA)'

# ─── Break significance criteria ─────────────────────────────────────────────
# 통과 시 그 panel 에만 piecewise fit + T* vline + 95% CI shading 그림.
# 미통과 시 시계열 (검정 'o-') 만.
BREAK_CI_MAX_YR   = 10        # CI 폭 ≤ N yr (break year well-localized)
BREAK_ABS_B2_MIN  = 0.01      # |post slope| ≥ N mo/JJA/yr (magnitude)
BREAK_PVAL_MAX    = 0.05      # post slope p < N (significance)
# 'auto' = 위 3 기준 모두 충족 panel 만 fit 표시
# 또는 list of keys (e.g. ['warmwet']) — 수동 지정
SHOW_BREAK_PANELS = 'auto'

# Output paths
FIG_PATH = os.path.join(_COMPOUND, 'figure',
                        'step_A6_compound_freq_ea_timeseries.png')
CSV_PATH = os.path.join(_COMPOUND, 'analysis', 'cache',
                        'step_A6_compound_freq_ea_timeseries.csv')

# ============================================================================


def cos_lat_box_mean(arr_yr_lat_lon, lat, lon, mask=None):
    """arr (year, lat, lon) → (year,) cos-lat weighted EA box mean."""
    lat_m = (lat >= EA_BOX_LAT[0]) & (lat <= EA_BOX_LAT[1])
    lon_m = (lon >= EA_BOX_LON[0]) & (lon <= EA_BOX_LON[1])
    sub = arr_yr_lat_lon[:, lat_m, :][:, :, lon_m]                 # (yr, lat, lon)
    w = np.cos(np.deg2rad(lat[lat_m]))[None, :, None]
    w_full = np.broadcast_to(w, sub.shape).copy()
    if mask is not None:
        m_sub = mask[lat_m, :][:, lon_m]
        w_full = w_full * m_sub[None, :, :]
    finite = np.isfinite(sub) & (w_full > 0)
    sub_clean = np.where(finite, sub, 0.0)
    return (sub_clean * w_full).sum(axis=(1, 2)) / w_full.sum(axis=(1, 2))


def load_land_mask(lat_ref, lon_ref):
    ds = xr.open_dataset(LSM_PATH)
    lsm = ds['lsm'].squeeze()
    lat_lsm = ds['latitude'].values
    lon_lsm = ds['longitude'].values
    if lat_lsm[0] > lat_lsm[-1]:
        lsm = lsm.sortby('latitude')
        lat_lsm = lsm['latitude'].values
    out = lsm.sel(latitude=lat_ref, longitude=lon_ref, method='nearest').values
    ds.close()
    return out > 0.5


def load_freq(typ: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = os.path.join(JJA_DIR, f'compound_freq_{typ}_jja_{YEAR_RANGE[0]}-{YEAR_RANGE[1]}.nc')
    ds = xr.open_dataset(p)
    arr = ds['count'].values                                       # (yr, lat, lon)
    yrs = ds['year'].values.astype(int)
    lat = ds['latitude'].values
    lon = ds['longitude'].values
    ds.close()
    return yrs, arr, lat, lon


# ---------------------------------------------------------------------------
def main():
    print(f'EA box: lat {EA_BOX_LAT}, lon {EA_BOX_LON}, land_only={USE_LAND_MASK}')

    rows = []
    series = {}                                                    # {label: (year, ts)}
    lsm = None
    for key, label, color in COMPOUND_TYPES:
        yrs, arr, lat, lon = load_freq(key)
        if lsm is None and USE_LAND_MASK:
            lsm = load_land_mask(lat, lon)
        ts = cos_lat_box_mean(arr, lat, lon, mask=lsm if USE_LAND_MASK else None)
        series[label] = (yrs, ts, color, key)
        for y, v in zip(yrs, ts):
            rows.append(dict(year=int(y), type=key, label=label,
                             value=float(v)))
        print(f'  {label:9s} ({key}): mean={np.nanmean(ts):.4f}, '
              f'min={np.nanmin(ts):.4f}, max={np.nanmax(ts):.4f}')

    # CSV
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)
    print(f'\ncsv saved   : {CSV_PATH}')

    # Plot — 2×2 panel, Stevens 배치 (Stage A breakyear figure style 패널별)
    # sharey=True → y 통일, gridline OFF, top/right spine hide, piecewise fit + T* + 95% CI
    fig, axes = plt.subplots(2, 2, figsize=FIG_SIZE, dpi=DPI,
                             sharex=True, sharey=True)
    fig.subplots_adjust(hspace=HSPACE, wspace=WSPACE)

    for key, (yrs, ts, color, _) in [(k, series[lbl])
                                      for k in PANEL_LAYOUT
                                      for lbl in series
                                      if series[lbl][3] == k]:
        r, c, title = PANEL_LAYOUT[key]
        ax = axes[r, c]

        # piecewise linear fit (Stage A 양식 — black 'o-' line)
        fit = piecewise_linear_fit(yrs, ts)
        T = int(fit['T'])
        b1, b2 = fit['b1'], fit['b2']
        a = fit['a']
        Tlo, Thi = fit['T_ci95']
        ci_w = Thi - Tlo

        # break 유의 판정
        if SHOW_BREAK_PANELS == 'auto':
            sig_break = (ci_w <= BREAK_CI_MAX_YR
                         and abs(b2) >= BREAK_ABS_B2_MIN
                         and fit['p_b2'] < BREAK_PVAL_MAX)
        else:
            sig_break = key in SHOW_BREAK_PANELS

        # 시계열 (모든 panel 공통)
        ax.plot(yrs, ts, 'o-', color='k', lw=LINE_LW, ms=MARKER_SIZE)

        # 유의 break panel 만 fit/T*/CI overlay
        if sig_break:
            y_fit = np.where(yrs <= T, a + b1 * (yrs - T), a + b2 * (yrs - T))
            ax.plot(yrs, y_fit, '-', color='crimson', lw=2.0)
            ax.axvline(T, color='crimson', ls='--', lw=1.0, alpha=0.7)
            ax.axvspan(Tlo, Thi, color='crimson', alpha=0.15,
                       label=f'T*={T}\n95% CI [{Tlo}, {Thi}]')
            ax.legend(loc=LEGEND_LOC, frameon=False,
                      prop={'style': 'italic', 'size': 9})

        ax.set_xlim(YEAR_RANGE[0], YEAR_RANGE[1])
        ax.set_title(title, loc='left', fontweight='bold', fontsize=11)

        # Stage A 양식: top/right spine hide, gridline OFF
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False)

        verdict = 'BREAK' if sig_break else '----'
        print(f'  {title:18s}: T*={T} ({Tlo}-{Thi}, w={ci_w}), '
              f'b1={b1:+.5f} (p={fit["p_b1"]:.3f}), '
              f'b2={b2:+.5f} (p={fit["p_b2"]:.3f})  [{verdict}]')

    # 축 라벨 — 좌측 column 만 y, 하단 row 만 x
    for r in (0, 1):
        axes[r, 0].set_ylabel(Y_LABEL, fontsize=10)
    # for c in (0, 1):
    #     axes[1, c].set_xlabel('Year', fontsize=11)

    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'\nfigure saved: {FIG_PATH}')


if __name__ == '__main__':
    main()
