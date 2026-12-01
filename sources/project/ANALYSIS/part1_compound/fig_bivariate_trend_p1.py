#!/usr/bin/env python
"""fig_bivariate_trend_p1.py
==========================
Part 1 (reanalysis compound) bivariate T2m-q2m trend map, land-only, two periods
(JJA 1999-2011 / JJA 2011-2023) — regenerated in the GRIMs_fixedSST tree to match
the plotting *format* of the species-attribution paper Figure 3 (fig_chain_map).

Ported from:
  /home/ginseng15/task2/script-01/compound/analysis/step_R58b_bivariate_trend_map_landonly_q2m.py

Format changes vs the original (to match species_attribution Fig. 3):
  - Map extent widened/shifted to fig_chain_map's window: [60, 168, 10, 63].
  - Projection PlateCarree() (central 0), set_xticks/yticks + Lon/Lat formatters,
    Nimbus Sans font — identical tick/label styling to fig_chain_map.
  - Panel label "(a) Trend: JJA ..." -> bold letter "a" top-left + title "JJA ...".
  - Bivariate legend matrix drawn on the TOP panel only (was both).
  - Stevens2D bivariate colours kept EXACTLY as the original.

Region box: kept as Part 1's compound EA box (100-130E, 20-45N). Fig. 3 uses the
GRIMs experiment box (95-133E, 20-53N); set EA_BOX_* below if you want them equal.

Data (read from the compound tree, absolute paths):
  - <COMPOUND>/analysis/cache/step_R58_trend_grid_{t2m,q2m}_P2.nc   (P2 cache = 2012-2023; unused when P2_CUSTOM_RANGE set)
  - /geodata3/ginseng15/compound/jja/anom_std_{t2m,q2m}_jja_monthly.nc  (P1 recompute)
  - /metdata3/ginseng15/ERA5.landseamask.nc

CLI
---
  /home/ginseng15/.conda/envs/p3.11_cpu/bin/python fig_bivariate_trend_p1.py
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.default': 'regular'})

# ============================================================================
# CONFIG
# ============================================================================
COMPOUND  = '/home/ginseng15/task2/script-01/compound'
CACHE_DIR = os.path.join(COMPOUND, 'analysis', 'cache')
LSM_PATH  = '/metdata3/ginseng15/ERA5.landseamask.nc'
ANOM_STD_DIR = '/geodata3/ginseng15/compound/jja'

HERE     = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, 'fig_bivariate_trend_p1.png')

MOISTURE    = 'q2m'
MOIST_LABEL = 'q2m'

# Map domain — matched to species_attribution Fig. 3 (fig_chain_map WIN).
DOMAIN_LON = (60.0, 168.0)
DOMAIN_LAT = (10.0,  63.0)
XTICKS = [60, 90, 120, 150]
YTICKS = [20, 40, 60]

# EA box overlay — Part 1 compound region (set to (95,133)/(20,53) to match Fig. 3).
EA_BOX_LON: Optional[Tuple[float, float]] = (95.0, 133.0)
EA_BOX_LAT: Optional[Tuple[float, float]] = ( 20.0,  53.0)
EA_BOX_LW  = 1.1
EA_BOX_COL = 'k'

# Cartopy projection — central 0 like fig_chain_map.
PROJ_DATA = ccrs.PlateCarree()
PROJ_MAP  = ccrs.PlateCarree()

# Bivariate Stevens2D options (UNCHANGED — keeps the original colours).
MODE        = 'stevens2d'
BAND_AXIS   = 'per_axis'
N_LEVELS    = 5
BAND_EDGES  = None
DARK_FACTOR = 0.2
STEVENS = {'wm': 'red', 'cm': 'lightseagreen', 'cd': 'blue', 'wd': 'darkgoldenrod'}

VMAX_AB = 0.15

# P1/P2 recomputed from anom_std raw over (start, end). The R58 cache P2 is 2012-2023;
# 2026-09-01: P2 recomputed as (2011, 2023) so the data match the paper convention
# (2011 shared by both windows) and the panel label.
P1_CUSTOM_RANGE: Optional[Tuple[int, int]] = (1999, 2011)
P2_CUSTOM_RANGE: Optional[Tuple[int, int]] = (2011, 2023)
P1_LABEL = (f'JJA {P1_CUSTOM_RANGE[0]}-{P1_CUSTOM_RANGE[1]}'
            if P1_CUSTOM_RANGE is not None else 'JJA 1980-2011')
P2_LABEL = (f'JJA {P2_CUSTOM_RANGE[0]}-{P2_CUSTOM_RANGE[1]}'
            if P2_CUSTOM_RANGE is not None else 'JJA 2012-2023')

FIG_SIZE = (8.0, 8.2)
HSPACE   = 0.16
DPI      = 300

# Bivariate legend inset (top panel only), axes-relative [x, y, w, h].
LEGEND_BOUNDS = [0.79, 0.10, 0.19, 0.34]
# ============================================================================


# ---------------------------------------------------------------------------
# Bivariate RGB helpers (verbatim from step_R58b)
# ---------------------------------------------------------------------------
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
    snapped = discretize_magnitude(np.abs(x), n_levels, band_edges)
    return np.sign(x) * snapped


def bivariate_rgb(t, m, vmax,
                  mode=MODE, band_axis=BAND_AXIS,
                  n_levels=N_LEVELS, band_edges=BAND_EDGES,
                  dark_factor=DARK_FACTOR):
    t = np.asarray(t, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    t_n = np.clip(t / vmax, -1, 1)
    m_n = np.clip(m / vmax, -1, 1)
    finite = np.isfinite(t) & np.isfinite(m)

    if band_axis == 'per_axis':
        t_s = discretize_signed(t_n, n_levels, band_edges)
        m_s = discretize_signed(m_n, n_levels, band_edges)
    else:
        t_s, m_s = t_n, m_n

    q_wm = (t_s >= 0) & (m_s >= 0)
    q_cm = (t_s < 0)  & (m_s >= 0)
    q_cd = (t_s < 0)  & (m_s < 0)
    q_wd = (t_s >= 0) & (m_s < 0)

    if mode == 'stevens2d':
        if band_axis == 'per_axis':
            dist_inf = np.maximum(np.abs(t_s), np.abs(m_s))
            strength = (np.abs(t_s) + np.abs(m_s)) / 2.0
        else:
            strength = np.clip((np.abs(t_s) + np.abs(m_s)) / 2.0, 0, 1)
            strength = discretize_magnitude(strength, n_levels, band_edges)
            dist_inf = strength
        base = np.ones(t.shape + (3,))
        for q, key in [(q_wm, 'wm'), (q_cm, 'cm'), (q_cd, 'cd'), (q_wd, 'wd')]:
            corner = np.array(mcolors.to_rgb(STEVENS[key]))
            for c in range(3):
                base[..., c][q] = (1.0 - strength[q]) * 1.0 + strength[q] * corner[c]
        darken = 1.0 - dark_factor * dist_inf
        base = base * darken[..., None]
        base[~finite] = 1.0
        return np.clip(base, 0, 1)

    raise ValueError(f'unsupported mode: {mode} (현 버전은 stevens2d only)')


# ---------------------------------------------------------------------------
# Map helpers
# ---------------------------------------------------------------------------
def overlay_ea(ax):
    if EA_BOX_LON is None or EA_BOX_LAT is None:
        return
    lo1, lo2 = EA_BOX_LON
    la1, la2 = EA_BOX_LAT
    ax.plot([lo1, lo2, lo2, lo1, lo1],
            [la1, la1, la2, la2, la1],
            color=EA_BOX_COL, lw=EA_BOX_LW, transform=PROJ_DATA, zorder=5)


def base_map(ax, show_xlabels: bool):
    ax.set_extent([DOMAIN_LON[0], DOMAIN_LON[1], DOMAIN_LAT[0], DOMAIN_LAT[1]],
                  crs=PROJ_DATA)
    ax.coastlines(linewidth=0.65)
    ax.set_xticks(XTICKS, crs=PROJ_DATA)
    ax.set_yticks(YTICKS, crs=PROJ_DATA)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=9, length=3)
    ax.tick_params(labelbottom=show_xlabels, labelleft=True)


def imshow_rgb(ax, rgb, lat, lon):
    ax.imshow(rgb,
              extent=(float(lon.min()), float(lon.max()),
                      float(lat.min()), float(lat.max())),
              origin='upper', transform=PROJ_DATA, interpolation='nearest')


def draw_legend_inset(ax_a, vmax_ab):
    ax_lg = ax_a.inset_axes(LEGEND_BOUNDS)
    n = max(80, (N_LEVELS or 4) * 20)
    xs = np.linspace(-vmax_ab, vmax_ab, n)
    ys = np.linspace(-vmax_ab, vmax_ab, n)
    Xlg, Ylg = np.meshgrid(xs, ys)
    rgb_lg = bivariate_rgb(Xlg, Ylg, vmax_ab)
    ax_lg.imshow(rgb_lg, origin='lower',
                 extent=(-vmax_ab, vmax_ab, -vmax_ab, vmax_ab), aspect='equal')
    if BAND_AXIS == 'per_axis' and (N_LEVELS is not None or BAND_EDGES is not None):
        edges = _band_edges_from(N_LEVELS, BAND_EDGES)
        for e in edges:
            if e == 0:
                continue
            for sign in (1, -1):
                ax_lg.axvline(sign * e * vmax_ab, color='k', lw=0.3, alpha=0.5)
                ax_lg.axhline(sign * e * vmax_ab, color='k', lw=0.3, alpha=0.5)
    ax_lg.axhline(0, color='k', lw=0.5); ax_lg.axvline(0, color='k', lw=0.5)
    ax_lg.set_xlabel(r'$\beta_{T2m}$', fontsize=10, labelpad=1)
    ax_lg.set_ylabel(rf'$\beta_{{{MOIST_LABEL}}}$', fontsize=10, labelpad=0.5)
    ax_lg.tick_params(labelsize=7, pad=1, length=2)
    ax_lg.set_xticks([-vmax_ab, 0, vmax_ab])
    ax_lg.set_yticks([-vmax_ab, 0, vmax_ab])
    for spine in ax_lg.spines.values():
        spine.set_linewidth(1)
    for x, y, lbl in [
        (+vmax_ab * 0.5, +vmax_ab * 0.5, 'Hot\nHumid'),
        (-vmax_ab * 0.5, +vmax_ab * 0.5, 'Cool\nHumid'),
        (-vmax_ab * 0.5, -vmax_ab * 0.5, 'Cool\nDry'),
        (+vmax_ab * 0.5, -vmax_ab * 0.5, 'Hot\nDry'),
    ]:
        ax_lg.text(x, y, lbl, ha='center', va='center', fontsize=9,
                   color='k', fontweight='bold')
    ax_lg.set_zorder(5)
    ax_lg.patch.set_facecolor('white'); ax_lg.patch.set_alpha(0.95)


# ---------------------------------------------------------------------------
# Data load + land mask (verbatim logic from step_R58b)
# ---------------------------------------------------------------------------
def _ols_beta(t, Y):
    n = len(t)
    dt = t - t.mean()
    S_tt = (dt ** 2).sum()
    dt_b = dt.reshape((n,) + (1,) * (Y.ndim - 1))
    y_bar = Y.mean(axis=0)
    dY = Y - y_bar
    return (dt_b * dY).sum(axis=0) / S_tt


def compute_beta_from_anom(var: str, period: Tuple[int, int]):
    path = os.path.join(ANOM_STD_DIR, f'anom_std_{var}_jja_monthly.nc')
    ds = xr.open_dataset(path)
    da = ds[var]
    years = da['year'].values.astype(int)
    months = da['month'].values.astype(int)
    lat = da['latitude'].values
    lon = da['longitude'].values
    vals = da.values.astype(np.float64)
    ds.close()

    t = np.empty(len(years) * len(months), dtype=np.float64)
    for iy, yr in enumerate(years):
        for im, mo in enumerate(months):
            t[iy * len(months) + im] = yr + (mo - 6) / 12.0
    flat = vals.reshape(len(years) * len(months), len(lat), len(lon))

    mask = (t >= period[0]) & (t < period[1] + 1)
    t_sel = t[mask]; Y = flat[mask]
    beta = _ols_beta(t_sel, Y)
    return beta, lat, lon, int(mask.sum())


def load_caches():
    ds_t_p2 = xr.open_dataset(os.path.join(CACHE_DIR, 'step_R58_trend_grid_t2m_P2.nc'))
    ds_m_p2 = xr.open_dataset(os.path.join(CACHE_DIR, f'step_R58_trend_grid_{MOISTURE}_P2.nc'))
    lat = ds_t_p2['latitude'].values
    lon = ds_t_p2['longitude'].values
    bt2 = ds_t_p2['beta'].values
    bm2 = ds_m_p2['beta'].values
    ds_t_p2.close(); ds_m_p2.close()
    if P2_CUSTOM_RANGE is not None:
        bt2, lat_t, lon_t, n_t = compute_beta_from_anom('t2m', P2_CUSTOM_RANGE)
        bm2, lat_m, lon_m, n_m = compute_beta_from_anom(MOISTURE, P2_CUSTOM_RANGE)
        if not (np.allclose(lat_t, lat) and np.allclose(lon_t, lon) and
                np.allclose(lat_m, lat) and np.allclose(lon_m, lon)):
            raise RuntimeError('lat/lon mismatch between anom_std raw and R58 cache (P2)')
        print(f'  P2 source: recomputed from anom_std raw '
              f'(period {P2_CUSTOM_RANGE[0]}-{P2_CUSTOM_RANGE[1]}, n={n_t} t / {n_m} {MOISTURE} samples)')
    else:
        print('  P2 source: cache (2012-2023)')

    if P1_CUSTOM_RANGE is None:
        ds_t_p1 = xr.open_dataset(os.path.join(CACHE_DIR, 'step_R58_trend_grid_t2m_P1.nc'))
        ds_m_p1 = xr.open_dataset(os.path.join(CACHE_DIR, f'step_R58_trend_grid_{MOISTURE}_P1.nc'))
        bt1 = ds_t_p1['beta'].values
        bm1 = ds_m_p1['beta'].values
        ds_t_p1.close(); ds_m_p1.close()
        print('  P1 source: cache (1980-2011)')
    else:
        bt1, lat_t, lon_t, n_t = compute_beta_from_anom('t2m', P1_CUSTOM_RANGE)
        bm1, lat_m, lon_m, n_m = compute_beta_from_anom(MOISTURE, P1_CUSTOM_RANGE)
        if not (np.allclose(lat_t, lat) and np.allclose(lon_t, lon) and
                np.allclose(lat_m, lat) and np.allclose(lon_m, lon)):
            raise RuntimeError('lat/lon mismatch between anom_std raw and R58 cache')
        print(f'  P1 source: recomputed from anom_std raw '
              f'(period {P1_CUSTOM_RANGE[0]}-{P1_CUSTOM_RANGE[1]}, '
              f'n={n_t} t / {n_m} {MOISTURE} samples)')

    ds_lsm = xr.open_dataset(LSM_PATH)
    lsm_da = ds_lsm['lsm'].squeeze()
    land_mask = lsm_da.sel(latitude=lat, longitude=lon, method='nearest').values > 0.5
    ds_lsm.close()

    arrs = {'bt1': bt1, 'bt2': bt2, 'bm1': bm1, 'bm2': bm2}
    for k, v in arrs.items():
        arrs[k] = np.where(land_mask, v, np.nan)
    arrs['lat'] = lat; arrs['lon'] = lon
    return arrs


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def draw_panel(ax, d, period: str, letter: str, title: str, show_xlabels: bool):
    lat, lon = d['lat'], d['lon']
    if period == 'P1':
        rgb = bivariate_rgb(d['bt1'], d['bm1'], VMAX_AB)
    elif period == 'P2':
        rgb = bivariate_rgb(d['bt2'], d['bm2'], VMAX_AB)
    else:
        raise ValueError(period)
    base_map(ax, show_xlabels)
    overlay_ea(ax)
    imshow_rgb(ax, rgb, lat, lon)
    ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='bottom', ha='left')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=6)


def main():
    print(f'moisture metric = {MOISTURE}')
    d = load_caches()
    n_land = int(np.isfinite(d['bt1']).sum())
    print(f'land mask: {n_land}/{d["bt1"].size} cells retained')

    fig = plt.figure(figsize=FIG_SIZE)
    gs = fig.add_gridspec(2, 1, hspace=HSPACE)
    ax_a = fig.add_subplot(gs[0, 0], projection=PROJ_MAP)
    ax_b = fig.add_subplot(gs[1, 0], projection=PROJ_MAP)

    draw_panel(ax_a, d, 'P1', 'a', P1_LABEL, show_xlabels=False)
    draw_panel(ax_b, d, 'P2', 'b', P2_LABEL, show_xlabels=True)
    draw_legend_inset(ax_a, VMAX_AB)   # top panel only

    fig.savefig(OUT_PATH, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'saved -> {OUT_PATH}')


if __name__ == '__main__':
    main()
