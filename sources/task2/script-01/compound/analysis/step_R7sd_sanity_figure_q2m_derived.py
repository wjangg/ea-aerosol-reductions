"""
step_R7sd_sanity_figure_q2m_derived.py
======================================
RAMIP Sanity Check Step 4 — q2m_derived MMM forced β figure (**A2 path**, σ̄_MMM 환산).

handoff §3 작업 1 / `plan/checklist_ramip_q2m_derived.md` §3.3 (a) + 2026-04-30 사용자 수정 요청:
  - (a) spatial map / (b) bivariate scatter 패널을 **별도 png 출력** 가능 (`SAVE_MODE`).
  - 사용자가 한 곳에서 옵션 수정 가능하도록 ★ CONFIG 블록 ★ 분리 (step_R58b 패턴).
  - extent 사용자 지정 (default 60-180°E, 0-60°N — 동아시아 ~ 서태평양 광역).
  - coastlines 명시적 z-order (imshow 위) → 해안선 가시성 보장.

handoff (2026-04-29 settled) §2.9, §2.10 핵심:
  - σ̄_MMM 환산은 figure 단계에서만 (raw β / σ̄_MMM 으로 σ unit 정렬).

★ Significance hatching 의미 ★ :
  - `MMM_<var>_pvalue_member_w<window>_2deg.nc` 의 `pvalue_member` 필드 = R7sc 가 산출한
    paired t-test p-value (per grid).
  - H0: 9 모델 × ~10 멤버 = ~90 멤버 pool 의 forced β_member (= TS_member(eas) − ens-mean(ssp))
    의 평균이 0.
  - p < `HATCH_PVAL_THRESH` (default 0.05) 인 grid 에 빗금 → "이 grid 에서 cleanup forced
    response 가 90 멤버 변동 대비 통계적으로 0 과 다름" 의미.
  - hatching 변수는 `HATCH_VAR` ('q' / 't' / 'both' / 'none') 로 선택.

Inputs
------
  /geodata3/ginseng15/compound/ramip/mmm/MMM_{tas,q2m_derived}_beta_forced_w<window>_2deg_raw.nc
  /geodata3/ginseng15/compound/ramip/mmm/MMM_{tas,q2m_derived}_pvalue_member_w<window>_2deg.nc
  /geodata3/ginseng15/compound/ramip/mmm/MMM_{tas,q2m_derived}_sigma_bar_2deg.nc
  compound/analysis/cache/step_R7_sanity_pass_fail_2deg_w<window>_raw.csv

Outputs (SAVE_MODE 별)
----------------------
  'separate' (default):
    compound/figure/step_R7_sanity_mmm_bivariate_q2m_derived_2deg_w<window>_panel_a_map.png
    compound/figure/step_R7_sanity_mmm_bivariate_q2m_derived_2deg_w<window>_panel_b_scatter.png
  'combined':
    compound/figure/step_R7_sanity_mmm_bivariate_q2m_derived_2deg_w<window>.png  (구 layout 호환)
  'both':
    위 3 파일 모두 생성.

CLI
---
  conda activate p3.11_cpu
  python step_R7sd_sanity_figure_q2m_derived.py
  python step_R7sd_sanity_figure_q2m_derived.py --window 2035-2049 --save-mode both
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings('ignore', category=UserWarning, module='xesmf')

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)


# ============================================================================
# CONFIG  ★ 사용자 옵션 수정은 이 블록에서만 ★
# ============================================================================
# 입출력 경로
CACHE_DIR  = os.path.join(_COMPOUND, 'analysis', 'cache')
MMM_DIR    = '/geodata3/ginseng15/compound/ramip/mmm'
FIG_DIR    = os.path.join(_COMPOUND, 'figure')
ERA5_LSM_F = '/metdata3/ginseng15/ERA5.landseamask.nc'

# y-axis 변수 (기본 q2m_derived). 다른 변수로 바꾸려면 Q_VAR 만 변경
# (단 MMM cache 가 해당 var 으로 존재해야 함)
Q_VAR        = 'q2m_derived'
# mathtext 라벨: 정의 자체에 `$` 포함 → 사용 위치에서 plain 으로 그대로 사용 가능.
# 다른 mathtext 와 결합 시 `$..$` 두 번 겹치지 않도록 주의 (사용 위치에서는 `$` 없이).
Q_LABEL_TEX  = r'$\beta_{q2m}$'
Q_LABEL_PLAIN = 'q2m'

# 저장 모드: 'separate' = 패널별 png 2개 / 'combined' = 결합 png 1개 / 'both' = 3개
SAVE_MODE = 'separate'

# Figure 크기 / DPI
FIG_SIZE_A   = (7, 4)         # panel (a) only (지도)
FIG_SIZE_B   = (5, 5)         # panel (b) only (scatter; 정사각)
FIG_SIZE_AB  = (8.0, 11.0)        # combined vertical 2-panel
DPI          = 300

# 지도 extent + projection
EXTENT       = [60, 180, 0, 60]   # [lon_min, lon_max, lat_min, lat_max]
PROJ_CENTRAL_LON = 120

# EA box (정량 산출 box; outline 표시)
EA_LAT       = (20, 53)
EA_LON       = (95, 133)
EA_BOX_COLOR = 'k'
EA_BOX_LW    = 1.5

# Coastline / land / ocean feature
COASTLINE_COLOR = 'k'
COASTLINE_LW    = 0.8
DRAW_BORDERS    = False           # 국경선 추가 여부
# Ocean / land base facecolor (None = feature 추가 안 함, axes default = 흰색)
OCEAN_FACECOLOR = 'white'         # 'white' / None / '#f0f4f8' (옛 옅은 청회) 등
LAND_FACECOLOR  = 'white'         # 'white' / None / '#f4f1ea' (옅은 베이지) 등
GRIDLINE_ALPHA  = 0.35
GRIDLINE_LW     = 0.4

# Bivariate (Stevens 2D) scheme (R58b §3 verbatim)
MODE         = 'stevens2d'
BAND_AXIS    = 'per_axis'
N_LEVELS     = 5                  # 사분면 강도 5단계 (None = 연속)
BAND_EDGES   = None               # ex) [0, 0.2, 0.5, 1.0]
DARK_FACTOR  = 0.2
STEVENS = {'wm': 'red', 'cm': 'lightseagreen', 'cd': 'blue', 'wd': 'darkgoldenrod'}

# σ unit β scale (panel a bivariate map RGB scale + 사분면 배경 강도)
VMAX_AB      = 0.02

# Panel (b) scatter — x/y axis range (별도 토글; VMAX_AB 와 분리해 자유 조정)
SCATTER_AXIS_LIM   = 0.029
SCATTER_AXIS_TICKS = (-0.02, 0.0, 0.02)

# Significance hatching (Q_VAR / 'tas' / 'both' / 'none')
HATCH_VAR        = 'q'            # 'q'=Q_VAR / 't'=tas / 'both' / 'none'
HATCH_PVAL_THRESH = 0.1
HATCH_PATTERN    = '////'
HATCH_LW         = 0.4
HATCH_ALPHA      = 1.0            # contourf 의 hatch lw / alpha (matplotlib >=3.7)

# Bivariate legend (panel a 의 inset)
LEGEND_INSET_BBOX = [0.78, 0.15, 0.19, 0.32]   # [x, y, w, h] in axes-fraction
LEGEND_FONT       = 9

# Scatter (panel b)
DOT_SIZE_PER_MODEL = 70
DOT_SIZE_MMM       = 80
ERROR_BAR_LW       = 1.6
ERROR_BAR_CAPSIZE  = 6
SCATTER_LEGEND_NCOL = 1

# Errorbar 종류 — toggle:
#   'sigma' : ±k · σ           ("분포 spread", n 무관)
#   'se'    : ±k · σ/√n        ("mean 의 standard error", n 작을수록 σ보다 √n 만큼 작음)
# n=10 멤버일 때 'sigma' → ±1σ ≈ 분포 68% range,
#                'se'    → ±1·SE ≈ 평균값의 68% CI (mean uncertainty)
ERRORBAR_TYPE = 'se'

# z-score multiplier (sigma 또는 SE 에 곱함)
#   1.0   : ±1   (~68%)
#   1.645 : ±1.645 (~90% range / IPCC 'likely')
#   1.96  : ±1.96  (~95% CI under normality)   ← default
#   2.0   : ±2   (~95.4%)
ERRORBAR_SIGMA = 1.96

# per-model errorbar style (회색 — MMM 검정과 시각 위계 구분)
PERMODEL_EBAR_COLOR    = 'gray'
PERMODEL_EBAR_ALPHA    = 1.0
PERMODEL_EBAR_LW       = 0.8
PERMODEL_EBAR_CAPSIZE  = 2

# Z-order layering (낮을수록 아래)
Z_OCEAN     = 0.5
Z_LAND      = 0.6
Z_BIVAR     = 1.5
Z_HATCH     = 3.0
Z_EABOX     = 4.5
Z_COAST     = 5.0
Z_GRID      = 5.5

# Output filename suffix
FILENAME_BASE = 'step_R7_sanity_mmm_bivariate_q2m_derived_2deg'
# ============================================================================
# END OF CONFIG
# ============================================================================


PROJ_DATA = ccrs.PlateCarree()


# ----- Bivariate RGB helpers ----------------------------------------------
def _band_edges_from(n_levels, band_edges):
    if band_edges is not None:
        return np.asarray(band_edges, dtype=np.float64)
    return np.linspace(0.0, 1.0, int(n_levels) + 1)


def discretize_magnitude(x, n_levels=None, band_edges=None):
    x = np.asarray(x, dtype=np.float64)
    if n_levels is None and band_edges is None:
        return x
    edges = _band_edges_from(n_levels, band_edges)
    centers = (edges[:-1] + edges[1:]) / 2.0
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(centers) - 1)
    return centers[idx]


def discretize_signed(x, n_levels=None, band_edges=None):
    x = np.asarray(x, dtype=np.float64)
    if n_levels is None and band_edges is None:
        return x
    snapped_mag = discretize_magnitude(np.abs(x), n_levels, band_edges)
    return np.sign(x) * snapped_mag


def bivariate_rgb(t, m, vmax,
                  mode=MODE, band_axis=BAND_AXIS,
                  n_levels=N_LEVELS, band_edges=BAND_EDGES,
                  dark_factor=DARK_FACTOR):
    t = np.asarray(t, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    t_n = np.clip(t / vmax, -1, 1)
    m_n = np.clip(m / vmax, -1, 1)
    finite = np.isfinite(t) & np.isfinite(m)
    t_s = discretize_signed(t_n, n_levels, band_edges)
    m_s = discretize_signed(m_n, n_levels, band_edges)

    q_wm = (t_s >= 0) & (m_s >= 0)
    q_cm = (t_s < 0)  & (m_s >= 0)
    q_cd = (t_s < 0)  & (m_s < 0)
    q_wd = (t_s >= 0) & (m_s < 0)

    dist_inf = np.maximum(np.abs(t_s), np.abs(m_s))
    strength = (np.abs(t_s) + np.abs(m_s)) / 2.0

    base = np.ones(t.shape + (3,))
    for q, key in [(q_wm, 'wm'), (q_cm, 'cm'), (q_cd, 'cd'), (q_wd, 'wd')]:
        corner = np.array(mcolors.to_rgb(STEVENS[key]))
        for c in range(3):
            base[..., c][q] = (1.0 - strength[q]) * 1.0 + strength[q] * corner[c]
    darken = 1.0 - dark_factor * dist_inf
    base = base * darken[..., None]
    base[~finite] = 1.0
    # alpha channel: NaN → 0 (transparent), valid → 1
    rgba = np.concatenate([base, np.where(finite, 1.0, 0.0)[..., None]], axis=-1)
    return np.clip(rgba, 0, 1)


# ----- Geo helpers --------------------------------------------------------
def coslat_area_mean(arr, lat, lon, la=EA_LAT, lo=EA_LON, mask=None):
    lat_m = (lat >= la[0]) & (lat <= la[1])
    lon_m = (lon >= lo[0]) & (lon <= lo[1])
    sub = arr[lat_m, :][:, lon_m]
    if sub.size == 0:
        return float('nan')
    w = np.cos(np.deg2rad(lat[lat_m]))[:, None]
    w = np.broadcast_to(w, sub.shape).copy()
    if mask is not None:
        sub_mask = mask[lat_m, :][:, lon_m]
        w = w * sub_mask
    finite = np.isfinite(sub) & (w > 0)
    if not finite.any():
        return float('nan')
    sub_clean = np.where(finite, sub, 0.0)
    return float((sub_clean * w).sum() / np.where(finite, w, 0).sum())


def land_mask_2deg(dst_lat, dst_lon):
    """ERA5 lsm 0.25° → 2° conservative regrid → boolean."""
    import xesmf as xe
    ds = xr.open_dataset(ERA5_LSM_F)
    lsm = ds['lsm'].squeeze().rename({'latitude': 'lat', 'longitude': 'lon'})
    if lsm['lat'][0] > lsm['lat'][-1]:
        lsm = lsm.sortby('lat')
    target = xr.Dataset({'lat': (['lat'], dst_lat), 'lon': (['lon'], dst_lon)})
    rg = xe.Regridder(lsm.to_dataset(name='lsm'), target,
                      method='conservative', periodic=True, ignore_degenerate=True)
    out = rg(lsm)
    ds.close()
    return out.values > 0.5


def load_mmm_field(var: str, kind: str, window: str) -> xr.DataArray:
    if kind == 'beta':
        p = os.path.join(MMM_DIR, f'MMM_{var}_beta_forced_w{window}_2deg_raw.nc')
        v = 'beta_mmm'
    elif kind == 'pvalue':
        p = os.path.join(MMM_DIR, f'MMM_{var}_pvalue_member_w{window}_2deg.nc')
        v = 'pvalue_member'
    elif kind == 'sigma':
        p = os.path.join(MMM_DIR, f'MMM_{var}_sigma_bar_2deg.nc')
        v = 'sigma_bar_mmm'
    else:
        raise ValueError(kind)
    ds = xr.open_dataset(p)
    da = ds[v].load()
    da.attrs = {**dict(ds.attrs), **dict(da.attrs)}
    ds.close()
    return da


def load_per_model_member_std(window: str, models: list, q_var: str,
                              sigma_T_mmm: float, sigma_Q_mmm: float):
    """Per-model within-member std of EA-mean forced β (raw), normalized by σ̄_MMM.

    각 모델 native grid 의 beta_member (member, lat, lon) 파일에서:
      - EA box (cos-lat weighted) area-mean per member 계산 → (n_member,)
      - inter-member std (ddof=1)
      - σ̄_MMM 으로 normalize → σ unit
    panel (b) scatter 의 per-model errorbar 용.

    Returns
    -------
    err_T, err_Q : (n_model,) σ-normalized inter-member std
    n_members    : (n_model,) int — 각 모델의 멤버 수 (SE 환산 시 √n 사용)
    """
    JJA_DIR = '/geodata3/ginseng15/compound/ramip/jja'
    err_T, err_Q, n_members = [], [], []
    for m in models:
        sigs = []
        n_m = None
        for v, sigma_norm in [('tas', sigma_T_mmm), (q_var, sigma_Q_mmm)]:
            fp = os.path.join(
                JJA_DIR, f'{m}_{v}_beta_member_forced_w{window}_native_raw.nc')
            ds = xr.open_dataset(fp)
            arr = ds['beta_member'].values    # (member, lat, lon)
            la = ds['lat'].values
            lo = ds['lon'].values
            la_m = (la >= EA_LAT[0]) & (la <= EA_LAT[1])
            lo_m = (lo >= EA_LON[0]) & (lo <= EA_LON[1])
            sub = arr[:, la_m, :][:, :, lo_m]
            w = np.cos(np.deg2rad(la[la_m]))[None, :, None]
            w = np.broadcast_to(w, sub.shape).copy()
            finite = np.isfinite(sub)
            sub_clean = np.where(finite, sub, 0.0)
            w_eff = w * finite
            denom = w_eff.sum(axis=(1, 2))
            denom = np.where(denom > 0, denom, np.nan)
            ea_per_mem = (sub_clean * w_eff).sum(axis=(1, 2)) / denom
            std_raw = float(np.nanstd(ea_per_mem, ddof=1)) if np.isfinite(ea_per_mem).sum() > 1 else np.nan
            sigs.append(std_raw / sigma_norm if (sigma_norm and np.isfinite(std_raw)) else np.nan)
            if n_m is None:
                n_m = int(arr.shape[0])
            ds.close()
        err_T.append(sigs[0])
        err_Q.append(sigs[1])
        n_members.append(n_m)
    return (np.asarray(err_T, dtype=float),
            np.asarray(err_Q, dtype=float),
            np.asarray(n_members, dtype=int))


# ----- Map base + features ------------------------------------------------
def _setup_geo_axes(ax):
    """공통 cartopy ax 세팅 — extent, ocean/land features, gridlines."""
    ax.set_extent(EXTENT, crs=PROJ_DATA)

    # Light ocean / land base (color 가 옅어 bivariate 위로 visible 하지 않게)
    if OCEAN_FACECOLOR is not None:
        ax.add_feature(cfeature.OCEAN, facecolor=OCEAN_FACECOLOR, zorder=Z_OCEAN)
    if LAND_FACECOLOR is not None:
        ax.add_feature(cfeature.LAND, facecolor=LAND_FACECOLOR, zorder=Z_LAND)

    if DRAW_BORDERS:
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, edgecolor='gray',
                       zorder=Z_COAST - 0.1)

    gl = ax.gridlines(draw_labels=True, color='none')
    gl.top_labels = gl.right_labels = False
    return ax


def _draw_coastlines(ax):
    """Coastlines 명시적 호출 — bivariate imshow 위 (zorder=Z_COAST)."""
    ax.coastlines(linewidth=COASTLINE_LW, color=COASTLINE_COLOR,
                  zorder=Z_COAST)


def _overlay_ea_box(ax):
    la1, la2 = EA_LAT; lo1, lo2 = EA_LON
    ax.plot([lo1, lo2, lo2, lo1, lo1], [la1, la1, la2, la2, la1],
            color=EA_BOX_COLOR, lw=EA_BOX_LW, transform=PROJ_DATA,
            zorder=Z_EABOX)


def _draw_bivariate_legend(ax_a, vmax):
    ax_lg = ax_a.inset_axes(LEGEND_INSET_BBOX)
    n = max(80, (N_LEVELS or 4) * 20)
    xs = np.linspace(-vmax, vmax, n); ys = np.linspace(-vmax, vmax, n)
    Xlg, Ylg = np.meshgrid(xs, ys)
    rgba_lg = bivariate_rgb(Xlg, Ylg, vmax)
    ax_lg.imshow(rgba_lg, origin='lower',
                 extent=(-vmax, vmax, -vmax, vmax), aspect='equal')
    edges = _band_edges_from(N_LEVELS, BAND_EDGES)
    for e in edges:
        if e == 0:
            continue
        for sign in (1, -1):
            ax_lg.axvline(sign * e * vmax, color='k', lw=0.3, alpha=0.5)
            ax_lg.axhline(sign * e * vmax, color='k', lw=0.3, alpha=0.5)
    ax_lg.axhline(0, color='k', lw=0.5); ax_lg.axvline(0, color='k', lw=0.5)
    # R58b 와 동일 — 단순 β_{T2m}, β_{q2m} 만 표기 (σ̄_MMM 환산은 axes/colorbar 에 명시).
    ax_lg.set_xlabel(r'$\beta_{T2m}$', fontsize=LEGEND_FONT, labelpad=1)
    ax_lg.set_ylabel(Q_LABEL_TEX, fontsize=LEGEND_FONT, labelpad=0.5)
    ax_lg.tick_params(labelsize=LEGEND_FONT - 1, pad=1, length=2)
    ax_lg.set_xticks([-vmax, 0, vmax]); ax_lg.set_yticks([-vmax, 0, vmax])
    for spine in ax_lg.spines.values():
        spine.set_linewidth(1)
    for x, y, lbl in [
        (+vmax * 0.5, +vmax * 0.5, 'Hot\nHumid'),
        (-vmax * 0.5, +vmax * 0.5, 'Cool\nHumid'),
        (-vmax * 0.5, -vmax * 0.5, 'Cool\nDry'),
        (+vmax * 0.5, -vmax * 0.5, 'Hot\nDry')]:
        ax_lg.text(x, y, lbl, ha='center', va='center',
                   fontsize=LEGEND_FONT, color='k', fontweight='bold')
    ax_lg.set_zorder(5)
    ax_lg.patch.set_facecolor('white'); ax_lg.patch.set_alpha(0.95)


def _quadrant_background(ax, vmax):
    for q_key, x_sign, y_sign in [('wm', +1, +1), ('cm', -1, +1),
                                  ('cd', -1, -1), ('wd', +1, -1)]:
        corner = np.array(mcolors.to_rgb(STEVENS[q_key]))
        light = 0.85 * np.ones(3) + 0.15 * corner
        ax.fill_betweenx([0, y_sign * vmax],
                         0, x_sign * vmax,
                         color=light, alpha=1, zorder=0)


# ----- Panel drawers ------------------------------------------------------
def draw_panel_a(ax, payload):
    """Panel (a): bivariate spatial map.

    payload keys:
      bt_std (lat, lon), bq_std (lat, lon)
      lat_2d, lon_2d
      lsm_2d (bool)
      sig_t (bool), sig_q (bool)
      n_models, n_pool, mmm_T_v, mmm_Q_v
    """
    bt_std = payload['bt_std']; bq_std = payload['bq_std']
    lat_2d = payload['lat_2d']; lon_2d = payload['lon_2d']
    lsm    = payload['lsm_2d']
    sig_t  = payload['sig_t'];  sig_q = payload['sig_q']

    _setup_geo_axes(ax)

    # land-only bivariate (ocean = NaN → transparent via RGBA)
    bt_land = np.where(lsm, bt_std, np.nan)
    bq_land = np.where(lsm, bq_std, np.nan)
    rgba = bivariate_rgb(bt_land, bq_land, VMAX_AB)
    origin = 'lower' if lat_2d[0] < lat_2d[-1] else 'upper'
    ax.imshow(rgba,
              extent=(lon_2d.min(), lon_2d.max(), lat_2d.min(), lat_2d.max()),
              origin=origin, transform=PROJ_DATA,
              aspect='auto', interpolation='nearest', zorder=Z_BIVAR)

    # significance hatching
    if HATCH_VAR != 'none':
        if   HATCH_VAR == 'q':    sig = sig_q
        elif HATCH_VAR == 't':    sig = sig_t
        elif HATCH_VAR == 'both': sig = sig_q & sig_t
        else: raise ValueError(HATCH_VAR)
        # matplotlib >=3.7: ContourSet.collections deprecated.
        # rcParams 로 hatch 색·linewidth 적용 (이후 contourf 가 picks up).
        with plt.rc_context({'hatch.color': 'k',
                             'hatch.linewidth': HATCH_LW}):
            ax.contourf(lon_2d, lat_2d, sig.astype(int),
                        levels=[0.5, 1.5], colors='none',
                        hatches=[HATCH_PATTERN],
                        transform=PROJ_DATA, zorder=Z_HATCH)

    _overlay_ea_box(ax)
    _draw_coastlines(ax)
    _draw_bivariate_legend(ax, VMAX_AB)

    n_models = payload['n_models']; n_pool = payload['n_pool']
    mmm_T_v = payload['mmm_T_v'];   mmm_Q_v = payload['mmm_Q_v']
    title = (f'(a) RAMIP MMM forced  T2m × {Q_LABEL_PLAIN}  '
             f'(σ̄_MMM-norm, w{payload["window"]}, '
             f'n_models={n_models}, n_pool={n_pool}). '
             f'EA-mean: T={mmm_T_v:+.4f}, q={mmm_Q_v:+.4f}/yr. '
             f'Hatch: {HATCH_VAR} paired t-test p<{HATCH_PVAL_THRESH}')
    # ax.set_title(title, loc='left', fontsize=10, fontweight='bold')


def draw_panel_b(ax, payload):
    """Panel (b): EA-mean bivariate scatter."""
    common_models = payload['common_models']
    pts_T = payload['pts_T']; pts_Q = payload['pts_Q']
    pts_T_err = payload.get('pts_T_err'); pts_Q_err = payload.get('pts_Q_err')
    pts_n     = payload.get('pts_n')
    mmm_T_v = payload['mmm_T_v']; mmm_Q_v = payload['mmm_Q_v']
    inter_T_sig = payload['inter_T_sig']; inter_Q_sig = payload['inter_Q_sig']
    n_models    = payload['n_models']

    _quadrant_background(ax, SCATTER_AXIS_LIM)
    ax.axhline(0, color='k', lw=0.6); ax.axvline(0, color='k', lw=0.6)

    def _scale(std, n):
        """ERRORBAR_TYPE 에 따라 std 또는 SE 환산 후 z 곱."""
        if ERRORBAR_TYPE == 'se':
            return std / np.sqrt(max(n, 1)) * ERRORBAR_SIGMA
        return std * ERRORBAR_SIGMA   # 'sigma'

    cmap = plt.get_cmap('Set1')
    for i, m in enumerate(common_models):
        col = cmap(i % 10)
        # per-model within-member errorbar (sigma 또는 SE)
        if pts_T_err is not None and pts_Q_err is not None \
                and np.isfinite(pts_T_err[i]) and np.isfinite(pts_Q_err[i]):
            n_m = int(pts_n[i]) if pts_n is not None else 1
            ax.errorbar(pts_T[i], pts_Q[i],
                        xerr=_scale(pts_T_err[i], n_m),
                        yerr=_scale(pts_Q_err[i], n_m),
                        fmt='none', ecolor=PERMODEL_EBAR_COLOR,
                        elinewidth=PERMODEL_EBAR_LW,
                        capsize=PERMODEL_EBAR_CAPSIZE,
                        zorder=3, alpha=PERMODEL_EBAR_ALPHA)
        ax.scatter(pts_T[i], pts_Q[i], s=DOT_SIZE_PER_MODEL, marker='o',
                   facecolor=col, edgecolor='k', linewidth=0.8,
                   zorder=4, label=m)

    ax.scatter(mmm_T_v, mmm_Q_v, s=DOT_SIZE_MMM, marker='D',
               facecolor='white', edgecolor='k', linewidth=1.6,
               zorder=6, label='MMM')

    # MMM inter-model errorbar — 같은 ERRORBAR_TYPE / ERRORBAR_SIGMA 적용
    ax.errorbar(mmm_T_v, mmm_Q_v,
                xerr=_scale(inter_T_sig, n_models),
                yerr=_scale(inter_Q_sig, n_models),
                fmt='none', ecolor='k',
                elinewidth=ERROR_BAR_LW, capsize=ERROR_BAR_CAPSIZE,
                zorder=5)

    ax.set_xlim(-SCATTER_AXIS_LIM, SCATTER_AXIS_LIM)
    ax.set_ylim(-SCATTER_AXIS_LIM, SCATTER_AXIS_LIM)
    ax.set_aspect('equal')
    # axis 값은 β/σ̄_MMM (dimensionless · yr⁻¹) — 단위 표기 제거
    ax.set_xlabel(r'$\beta_{T2m}$', fontsize=12)
    ax.set_ylabel(Q_LABEL_TEX, fontsize=12)
    ax.set_xticks(list(SCATTER_AXIS_TICKS))
    ax.set_yticks(list(SCATTER_AXIS_TICKS))
    # ax.set_title(
    #     f'(b) EA-mean ({EA_LAT[0]}-{EA_LAT[1]}N, '
    #     f'{EA_LON[0]}-{EA_LON[1]}E land) bivariate.  '
    #     f'Star = MMM. Cross = ±1σ inter-model std.',
    #     loc='left', fontsize=10, fontweight='bold')
    ax.legend(loc='lower left', ncol=SCATTER_LEGEND_NCOL,
              fontsize=8.5, frameon=False,
              prop={'style': 'italic', 'size': 9})


# ----- main ---------------------------------------------------------------
def build_payload(window: str) -> dict:
    print(f'load MMM 2° fields (w{window}, q-var = {Q_VAR}) ...')
    bt_raw   = load_mmm_field('tas', 'beta',   window)
    bq_raw   = load_mmm_field(Q_VAR, 'beta',   window)
    pT       = load_mmm_field('tas', 'pvalue', window)
    pQ       = load_mmm_field(Q_VAR, 'pvalue', window)
    sigT_grid = load_mmm_field('tas', 'sigma',  window)
    sigQ_grid = load_mmm_field(Q_VAR, 'sigma',  window)

    lat_2d = bt_raw['lat'].values; lon_2d = bt_raw['lon'].values
    n_models = int(bt_raw.attrs.get('n_models', 0))
    n_pool   = int(bt_raw.attrs.get('n_pool_members', 0))
    print(f'  n_models = {n_models}, n_pool = {n_pool}')

    print('regrid ERA5 lsm → 2° (conservative) ...')
    lsm_2d = land_mask_2deg(lat_2d, lon_2d)

    bt_grid = bt_raw.values
    bq_grid = bq_raw.values
    sigT_v = np.where(sigT_grid.values > 0, sigT_grid.values, np.nan)
    sigQ_v = np.where(sigQ_grid.values > 0, sigQ_grid.values, np.nan)
    bt_std = bt_grid / sigT_v
    bq_std = bq_grid / sigQ_v

    sig_t = (pT.values < HATCH_PVAL_THRESH) & lsm_2d
    sig_q = (pQ.values < HATCH_PVAL_THRESH) & lsm_2d

    # ── EA-mean inputs (csv) ──
    csv_p = os.path.join(CACHE_DIR,
                         f'step_R7_sanity_pass_fail_2deg_w{window}_raw.csv')
    if not os.path.exists(csv_p):
        raise FileNotFoundError(f'{csv_p} not found — R7sc 먼저 실행 필요')
    df = pd.read_csv(csv_p)

    def _rows(var):
        return (df[(df['var'] == var) & (df['level'] == 'per-model')],
                df[(df['var'] == var) & (df['level'] == 'MMM')])

    pm_T, mmm_T = _rows('tas')
    pm_Q, mmm_Q = _rows(Q_VAR)
    if mmm_T.empty or mmm_Q.empty:
        raise ValueError(f'MMM rows missing for tas or {Q_VAR} in csv')

    sigma_mmm_T = float(mmm_T['sigma_model_native_eamean'].iloc[0])
    sigma_mmm_Q = float(mmm_Q['sigma_model_native_eamean'].iloc[0])

    pm_T = pm_T.set_index('model'); pm_Q = pm_Q.set_index('model')
    common_models = [m for m in pm_T.index if m in pm_Q.index]
    pts_T = pm_T.loc[common_models, 'beta_std_sigma_mmm'].values
    pts_Q = pm_Q.loc[common_models, 'beta_std_sigma_mmm'].values

    mmm_T_v = float(mmm_T['beta_std_sigma_mmm'].iloc[0])
    mmm_Q_v = float(mmm_Q['beta_std_sigma_mmm'].iloc[0])

    inter_T_std_raw = float(mmm_T['inter_model_std_raw'].iloc[0])
    inter_Q_std_raw = float(mmm_Q['inter_model_std_raw'].iloc[0])
    inter_T_sig = inter_T_std_raw / sigma_mmm_T if sigma_mmm_T else np.nan
    inter_Q_sig = inter_Q_std_raw / sigma_mmm_Q if sigma_mmm_Q else np.nan

    raw_T_ea = float(mmm_T['beta_raw_native_eamean'].iloc[0])
    raw_Q_ea = float(mmm_Q['beta_raw_native_eamean'].iloc[0])
    print(f'  EA-mean MMM β_T_raw = {raw_T_ea:+.5e} K/yr, '
          f'β_T/σ̄ = {mmm_T_v:+.5f}/yr  ±{inter_T_sig:.4f}')
    print(f'  EA-mean MMM β_q_raw = {raw_Q_ea:+.5e} kg/kg/yr, '
          f'β_q/σ̄ = {mmm_Q_v:+.5f}/yr  ±{inter_Q_sig:.4f}')

    # per-model within-member std (σ-normalized) + n_member for panel (b) errorbars
    print('compute per-model within-member std (σ-normalized) ...')
    pts_T_err, pts_Q_err, pts_n = load_per_model_member_std(
        window, common_models, Q_VAR,
        sigma_T_mmm=sigma_mmm_T, sigma_Q_mmm=sigma_mmm_Q,
    )
    print(f'  per-model member std σ-norm  T range: '
          f'[{np.nanmin(pts_T_err):.4f}, {np.nanmax(pts_T_err):.4f}]')
    print(f'  per-model member std σ-norm  Q range: '
          f'[{np.nanmin(pts_Q_err):.4f}, {np.nanmax(pts_Q_err):.4f}]')
    print(f'  per-model n_member: {pts_n.tolist()}')

    return dict(
        window=window,
        bt_std=bt_std, bq_std=bq_std,
        lat_2d=lat_2d, lon_2d=lon_2d,
        lsm_2d=lsm_2d,
        sig_t=sig_t, sig_q=sig_q,
        n_models=n_models, n_pool=n_pool,
        common_models=common_models,
        pts_T=pts_T, pts_Q=pts_Q,
        pts_T_err=pts_T_err, pts_Q_err=pts_Q_err,
        pts_n=pts_n,
        mmm_T_v=mmm_T_v, mmm_Q_v=mmm_Q_v,
        inter_T_sig=inter_T_sig, inter_Q_sig=inter_Q_sig,
    )


def save_panel_a(payload, out_path):
    proj_map = ccrs.PlateCarree(central_longitude=PROJ_CENTRAL_LON)
    fig = plt.figure(figsize=FIG_SIZE_A)
    ax = fig.add_subplot(1, 1, 1, projection=proj_map)
    draw_panel_a(ax, payload)
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'saved → {out_path}')


def save_panel_b(payload, out_path):
    fig = plt.figure(figsize=FIG_SIZE_B)
    ax = fig.add_subplot(1, 1, 1)
    draw_panel_b(ax, payload)
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'saved → {out_path}')


def save_combined(payload, out_path):
    proj_map = ccrs.PlateCarree(central_longitude=PROJ_CENTRAL_LON)
    fig = plt.figure(figsize=FIG_SIZE_AB)
    gs  = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.32)
    axA = fig.add_subplot(gs[0, 0], projection=proj_map)
    axB = fig.add_subplot(gs[1, 0])
    draw_panel_a(axA, payload)
    draw_panel_b(axB, payload)
    fig.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'saved → {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', default='2035-2049',
                    help='Trend window "YYYY-YYYY" (default 2035-2049)')
    ap.add_argument('--save-mode', default=SAVE_MODE,
                    choices=['separate', 'combined', 'both'],
                    help=f'Output 분기 (default {SAVE_MODE})')
    args = ap.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    payload = build_payload(args.window)
    win = args.window
    base = f'{FILENAME_BASE}_w{win}'

    if args.save_mode in ('separate', 'both'):
        save_panel_a(payload, os.path.join(FIG_DIR, f'{base}_panel_a_map.png'))
        save_panel_b(payload, os.path.join(FIG_DIR, f'{base}_panel_b_scatter.png'))
    if args.save_mode in ('combined', 'both'):
        save_combined(payload, os.path.join(FIG_DIR, f'{base}.png'))


if __name__ == '__main__':
    main()
