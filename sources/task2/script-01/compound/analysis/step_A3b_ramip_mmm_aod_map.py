"""
step_A3b_ramip_mmm_aod_map.py
=============================
Stage A 보조 figure (RAMIP version) — RAMIP MMM forced AOD response map.

step_A3_merra2_jja_aod_diff_map.py 가 MERRA-2 관측의 P1 vs P2 차이를 본다면, 본
스크립트는 RAMIP 의 cleanup forced response (eas126aer − ssp370) 의 single-window
(default 2035-2049) 결과를 시각화.

두 mode 지원:
  - **mean**  : forced TS = ens-mean(eas) − ens-mean(ssp) 의 window 시간 평균
                → "cleanup 의 정상상태 forced AOD response (절대값)"
  - **trend** : 동일 forced TS 의 OLS β over window
                → "cleanup forced AOD trend (/yr)"

Pipeline (per mode 동일 path):
  for each of 9 models:
    load cache_jja/<model>/ssp370_ensmean_od550aer_jja.nc        (year, mo, lat, lon, native)
    load cache_jja/<model>/ssp370-eas126aer_ensmean_od550aer_jja.nc
    forced_TS = eas - ssp                                         (year, mo, lat, lon)
    if mode='mean' : field = forced_TS[window].mean(axis=(year, month))
    if mode='trend': field = OLS β of forced_TS over window flattened (year × month)
    conservative regrid → 2° common grid
  MMM = mean across 9 models

Output (compound/figure/):
  step_A3b_ramip_mmm_aod_map_mean.png
  step_A3b_ramip_mmm_aod_map_trend.png

CONFIG (사용자 수정은 이 블록에서만):
  - DOMAIN_LON, DOMAIN_LAT      : map 범위
  - WINDOW                       : (year_start, year_end) 양 끝 포함
  - VAR                          : 변수명 (default 'od550aer')
  - VLIM_MEAN, VLIM_TREND        : 색바 ±스케일
  - COLORMAP, N_LEVELS, EA_BOX_*: A3 와 동일

CLI
---
  conda activate p3.11_cpu
  python analysis/step_A3b_ramip_mmm_aod_map.py                  # default: mean
  python analysis/step_A3b_ramip_mmm_aod_map.py --mode trend     # β
  python analysis/step_A3b_ramip_mmm_aod_map.py --mode both      # 두 figure 동시
  python analysis/step_A3b_ramip_mmm_aod_map.py --mode mean --vlim 0.30
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Tuple

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings('ignore', category=UserWarning, module='xesmf')

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)


# ============================================================================
# CONFIG  ★ 이 블록 수정으로 figure 옵션 자유롭게 조정 가능
# ============================================================================
# 입력 cache
CACHE_JJA_ROOT = '/geodata3/ginseng15/compound/ramip/cache_jja'
VAR            = 'od550aer'

# 9 model
MODELS = (
    'UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
    'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
    'MIROC6', 'EC-Earth3-AerChem',
)
EXP_SSP = 'ssp370'
EXP_EAS = 'ssp370-eas126aer'

# Window (양 끝 포함)
WINDOW = (2035, 2049)
JJA_MONTHS = (6, 7, 8)

# 2° common grid (R7sb 와 동일)
TARGET_LAT = np.arange(-89, 90, 2.0)        # 90 cells
TARGET_LON = np.arange(1, 360, 2.0)         # 180 cells

# Map domain
DOMAIN_LON = (60.0, 180.0)
DOMAIN_LAT = (0.0,  60.0)

# EA box overlay
EA_BOX_LON = ( 95.0, 133.0)
EA_BOX_LAT = ( 20.0,  53.0)
EA_BOX_LW  = 1.5
EA_BOX_COL = 'k'

# Colormap (A3 와 동일 — AOD 부호 직관: clean/cleanup 음수 = green)
COLORMAP   = 'PiYG_r'
VLIM_MEAN  = 0.20            # ±VLIM for forced AOD mean (od550aer 단위)
VLIM_TREND = 0.005           # ±VLIM for forced AOD trend (od550aer / yr)
N_LEVELS   = 21              # contourf 단계 (홀수 → 0 중앙)

# Title (None → 자동)
TITLE_MEAN  = 'RAMIP MMM forced AOD (mean)'
TITLE_TREND = 'RAMIP MMM forced AOD trend'

# Figure size / dpi
FIG_SIZE = (7, 4)
FIG_DPI  = 300

# Cartopy projection
PROJ_DATA = ccrs.PlateCarree()
PROJ_MAP  = ccrs.PlateCarree(central_longitude=120)

# Save path
FIG_PATH_TMPL = os.path.join(_COMPOUND, 'figure',
                             'step_A3b_ramip_mmm_aod_map_{mode}.png')

# ============================================================================


# ---------------------------------------------------------------------------
# Per-model forced field (mean or trend) on native grid
# ---------------------------------------------------------------------------
def cache_path(model: str, exp: str, kind: str = 'ensmean') -> str:
    return os.path.join(CACHE_JJA_ROOT, model,
                        f'{exp}_{kind}_{VAR}_jja.nc')


def per_model_forced_field(model: str, mode: str,
                           window: Tuple[int, int]
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (field, lat, lon) on native grid.

    field shape: (lat, lon) — mean (raw unit) or trend (raw unit / yr).
    """
    p_ssp = cache_path(model, EXP_SSP)
    p_eas = cache_path(model, EXP_EAS)
    if not (os.path.exists(p_ssp) and os.path.exists(p_eas)):
        raise FileNotFoundError(f'{model}: cache missing\n  {p_ssp}\n  {p_eas}')

    ds_s = xr.open_dataset(p_ssp); arr_s = ds_s[VAR].values  # (yr, mo, lat, lon)
    lat = ds_s['lat'].values.copy(); lon = ds_s['lon'].values.copy()
    yrs = ds_s['year'].values
    ds_s.close()
    ds_e = xr.open_dataset(p_eas); arr_e = ds_e[VAR].values
    ds_e.close()

    if arr_s.shape != arr_e.shape:
        raise ValueError(f'{model}: shape mismatch {arr_s.shape} vs {arr_e.shape}')

    forced = arr_e - arr_s                                 # (yr, mo, lat, lon)

    sel = (yrs >= window[0]) & (yrs <= window[1])
    n_y = int(sel.sum())
    if n_y < 2:
        raise ValueError(f'{model}: window {window} has only {n_y} years')
    sub = forced[sel]                                      # (n_y, mo, lat, lon)
    n_m = sub.shape[1]

    if mode == 'mean':
        field = sub.mean(axis=(0, 1)).astype(np.float32)   # (lat, lon)
    elif mode == 'trend':
        # OLS β per grid over n_y × n_m samples
        flat = sub.reshape(n_y * n_m, sub.shape[-2], sub.shape[-1]).astype(np.float64)
        t = np.empty(n_y * n_m, dtype=np.float64)
        for iy in range(n_y):
            for im, mo_ in enumerate(JJA_MONTHS[:n_m]):
                t[iy * n_m + im] = (window[0] + iy) + (mo_ - JJA_MONTHS[0]) / 12.0
        dt = t - t.mean()
        S_tt = (dt ** 2).sum()
        beta = (dt[:, None, None] * (flat - flat.mean(axis=0))).sum(axis=0) / S_tt
        field = beta.astype(np.float32)
    else:
        raise ValueError(f'unknown mode: {mode}')

    return field, lat, lon


def regrid_to_2deg(field, lat_src, lon_src):
    """Conservative regrid native (lat, lon) → 2° common."""
    import xesmf as xe
    src = xr.Dataset(
        {'data': (('lat', 'lon'), field)},
        coords={'lat': (['lat'], lat_src), 'lon': (['lon'], lon_src)},
    )
    tgt = xr.Dataset(
        coords={'lat': (['lat'], TARGET_LAT), 'lon': (['lon'], TARGET_LON)}
    )
    rg = xe.Regridder(src, tgt, method='conservative',
                      periodic=True, ignore_degenerate=True)
    out = rg(src['data'])
    return out.values


def build_mmm_field(mode: str, window: Tuple[int, int]
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Per-model forced field → 2° regrid → MMM.

    Returns (mmm_field 2°, lat 2°, lon 2°, used_models).
    """
    print(f'[MMM build] mode={mode}, window={window}, n_models={len(MODELS)}')
    stack = []
    used = []
    for m in MODELS:
        try:
            f_native, lat_n, lon_n = per_model_forced_field(m, mode, window)
        except Exception as e:
            print(f'  [skip] {m}: {type(e).__name__}: {e}')
            continue
        f_2deg = regrid_to_2deg(f_native, lat_n, lon_n)
        stack.append(f_2deg)
        used.append(m)
        ea_lat = (TARGET_LAT >= 20) & (TARGET_LAT <= 45)
        ea_lon = (TARGET_LON >= 100) & (TARGET_LON <= 130)
        sub = f_2deg[ea_lat, :][:, ea_lon]
        w = np.cos(np.deg2rad(TARGET_LAT[ea_lat]))[:, None]
        ea_mean = float((sub * w).sum() / (w.size * sub.shape[1]))
        print(f'  {m:18s}: native shape {f_native.shape}  EA-mean = {ea_mean:+.5e}')

    mmm = np.nanmean(np.stack(stack, axis=0), axis=0).astype(np.float32)
    return mmm, TARGET_LAT, TARGET_LON, used


# ---------------------------------------------------------------------------
# Plot  ★ 사용자 수정 가능 영역
# ---------------------------------------------------------------------------
def plot_field(field: np.ndarray, lat: np.ndarray, lon: np.ndarray,
               save_path: str, vlim: float, cb_label: str,
               title: str, period_label: str = '') -> None:
    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_subplot(1, 1, 1, projection=PROJ_MAP)

    extent = [DOMAIN_LON[0], DOMAIN_LON[1], DOMAIN_LAT[0], DOMAIN_LAT[1]]
    ax.set_extent(extent, crs=PROJ_DATA)

    levels = np.linspace(-vlim, +vlim, N_LEVELS)
    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=+vlim)

    cs = ax.contourf(lon, lat, field,
                     levels=levels, cmap=COLORMAP, norm=norm,
                     extend='both', transform=PROJ_DATA)

    ax.coastlines(linewidth=0.8, color='k')
    ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor='gray', alpha=0.6)

    if EA_BOX_LON is not None and EA_BOX_LAT is not None:
        lo1, lo2 = EA_BOX_LON; la1, la2 = EA_BOX_LAT
        ax.plot([lo1, lo2, lo2, lo1, lo1],
                [la1, la1, la2, la2, la1],
                color=EA_BOX_COL, linewidth=EA_BOX_LW,
                transform=PROJ_DATA, zorder=5)

    gl = ax.gridlines(draw_labels=True, color='none')
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = {'size': 9}
    gl.ylabel_style = {'size': 9}

    # ax.set_title(title, loc='left', fontweight='bold', fontsize=11)

    cbar = fig.colorbar(cs, ax=ax, orientation='vertical',
                        pad=0.02, shrink=0.7, aspect=20,
                        ticks=np.linspace(-vlim, +vlim, 5))
    cbar.set_label(cb_label, fontsize=12)
    cbar.ax.tick_params(labelsize=9)
    # `%g` → trailing zero 제거 (e.g. 0.0050 → 0.005, 0.0025 그대로).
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
def _emit_one(mode: str, vlim_override=None):
    if mode == 'mean':
        vlim = vlim_override if vlim_override is not None else VLIM_MEAN
        cb_label = r'forced AOD = (eas − ssp)'
        title = TITLE_MEAN
        period_label = (rf'mean({WINDOW[0]}-{WINDOW[1]})')
    else:
        vlim = vlim_override if vlim_override is not None else VLIM_TREND
        cb_label = r'$\beta$ AOD (/yr)'
        title = TITLE_TREND
        period_label = (rf'$\beta$({WINDOW[0]}-{WINDOW[1]})')

    print(f'\n=== mode = {mode}, vlim = ±{vlim} ===')
    field, lat, lon, used = build_mmm_field(mode, WINDOW)

    ea_lat = (lat >= 20) & (lat <= 45)
    ea_lon = (lon >= 100) & (lon <= 130)
    sub = field[ea_lat, :][:, ea_lon]
    w = np.cos(np.deg2rad(lat[ea_lat]))[:, None]
    ea_mean = float((sub * w).sum() / (w.size * sub.shape[1]))
    print(f'  MMM EA-mean ({mode}) = {ea_mean:+.5e}')
    print(f'  global mean = {np.nanmean(field):+.5e}, '
          f'min = {np.nanmin(field):+.5e}, max = {np.nanmax(field):+.5e}')

    fig_path = FIG_PATH_TMPL.format(mode=mode)
    plot_field(field, lat, lon, fig_path, vlim=vlim,
               cb_label=cb_label, title=title, period_label=period_label)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=(
        'RAMIP MMM forced AOD (eas - ssp) map. '
        'mean = forced AOD time-mean; trend = forced AOD OLS β.'))
    ap.add_argument('--mode', choices=['mean', 'trend', 'both'], default='both',
                    help='default: both (두 figure 모두 생성)')
    ap.add_argument('--vlim', type=float, default=None,
                    help='Override colorbar ±VLIM. mode=both 시 적용 안 됨.')
    args = ap.parse_args()

    if args.mode == 'both':
        _emit_one('mean', None)
        _emit_one('trend', None)
    else:
        _emit_one(args.mode, args.vlim)


if __name__ == '__main__':
    main()
