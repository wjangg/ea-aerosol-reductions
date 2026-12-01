#!/usr/bin/env python
"""fig_part1_ramip_4panel.py
=========================
Part 1 (RAMIP) composite — thematic 2x2 with UNEQUAL columns (Option 1):
wide maps in a wider left column; the time series + square scatter share a
narrower right column.

Layout:
  a  RAMIP MMM AOD trend map (wide, Fig.3 framing)  |  b  EA AOD MODIS vs RAMIP (line)
  c  RAMIP MMM T2m-q2m bivariate map (wide)         |  d  per-model beta scatter (square)
The per-model legend for d lives in the gap between c and d.

Maps a,c share the paper Figure-3 framing (extent 60-168E, 10-63N; set_xticks
tick style). Data-loaders are imported from the compound scripts (no re-derivation);
c reuses r7sd.bivariate_rgb / _draw_bivariate_legend; d reuses r7sd.draw_panel_b.

Heavy I/O (9-model xesmf) is pickled; --rebuild to recompute.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.default': 'regular'})

HERE     = os.path.dirname(os.path.abspath(__file__))
ROOT     = Path(HERE).parents[1]
COMPOUND = '/home/ginseng15/task2/script-01/compound'
for _p in (COMPOUND, os.path.join(COMPOUND, 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import step_A3b_ramip_mmm_aod_map as aodmmm            # noqa: E402
import step_A5_modis_obs_vs_ramip as obsramip          # noqa: E402
import step_R7sd_sanity_figure_q2m_derived as r7sd     # noqa: E402
import step_R7sc_mmm_pass_fail as r7sc               # noqa: E402

PKL     = os.path.join(HERE, 'fig_part1_ramip_4panel_data.pkl')
OUTPATH = os.path.join(HERE, 'fig_part1_ramip_4panel.png')
COMPARISON = ROOT / 'ANALYSIS/wrapup/subtasks/aod_land_comparison_811fee0'
DELIVERABLES = (
    ROOT / 'latex_ppt/figures/fig_part1_ramip.png',
    ROOT / 'latex_ppt/figures/research_summary_20260907/ramip_manuscript.png',
    ROOT / 'latex_ppt/figures/research_figure_list_20260907/fig_part1_ramip.png',
)
WINDOW  = '2035-2049'


# paper Figure 1 AOD colormap (BuBr: neg=blue, pos=brown) — same as first composite
BuBr = LinearSegmentedColormap.from_list('BuBr', [
    '#053061', '#2166ac', '#4393c3', '#92c5de', '#d1e5f0',
    '#f7f7f7',
    '#f6e8c3', '#dfc27d', '#bf812d', '#8c510a', '#543005'])

PR = ccrs.PlateCarree()
PROJ_MAP = ccrs.PlateCarree(central_longitude=120)     # a & c

# shared map framing (paper Figure 3)
EXTENT_LON = (60.0, 168.0)
EXTENT_LAT = (10.0, 63.0)
XTICKS = [60, 90, 120, 150]
YTICKS = [20, 40, 60]
MAP_ASPECT = (EXTENT_LAT[1] - EXTENT_LAT[0]) / (EXTENT_LON[1] - EXTENT_LON[0])
EA_LON = (95.0, 133.0)
EA_LAT = (20.0, 53.0)

VMAX_C  = 0.015                                        # c bivariate scale (per request)
TEAL    = 'teal'                                       # RAMIP colour
TICK_FS = 10                                           # consistent tick-label size

FIG_W, FIG_H = 12.0, 7.0
DPI = 300


# ---------------------------------------------------------------------------
# Data (compute once, pickle)
# ---------------------------------------------------------------------------
def load_land_aod_series():
    """Load the audited land-only series and verify its modelwise construction."""
    with (COMPARISON / 'aod_yearly_comparison.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    obs = sorted((r for r in rows if r['dataset'] == 'MODIS' and r['mask'] == 'land'),
                 key=lambda r: int(r['year']))
    ramip = sorted((r for r in rows if r['dataset'] == 'RAMIP' and r['mask'] == 'land'),
                   key=lambda r: int(r['year']))
    yrs_o = np.array([int(r['year']) for r in obs])
    val_anom = np.array([float(r['value']) for r in obs])
    yrs_r = np.array([int(r['year']) for r in ramip])
    mmm_r = np.array([float(r['value']) for r in ramip])
    std_r = np.array([float(r['sd']) for r in ramip])
    np.testing.assert_array_equal(yrs_o, np.arange(2010, 2024))
    np.testing.assert_array_equal(yrs_r, np.arange(2015, 2050))
    assert val_anom[0] == 0

    # The audit file stores the ensemble-mean experiment difference for each
    # model. Reconstruct the plotted equal-weight MMM and intermodel SD here.
    with (COMPARISON / 'ramip_per_model.csv').open(newline='') as stream:
        model_rows = [r for r in csv.DictReader(stream) if r['mask'] == 'land']
    models = sorted({r['model'] for r in model_rows})
    assert len(models) == 9
    per_model_land = np.array([
        [float(next(r['forced_AOD'] for r in model_rows
                    if r['model'] == model and int(r['year']) == year))
         for year in yrs_r]
        for model in models])
    np.testing.assert_allclose(per_model_land.mean(axis=0), mmm_r, rtol=0, atol=2e-16)
    np.testing.assert_allclose(per_model_land.std(axis=0, ddof=1), std_r, rtol=0, atol=2e-16)

    obs_window = float(val_anom[(yrs_o >= 2019) & (yrs_o <= 2023)].mean())
    ramip_window = float(per_model_land[:, (yrs_r >= 2035) & (yrs_r <= 2049)]
                         .mean(axis=1).mean())
    magnitude_ratio = ramip_window / obs_window
    with (COMPARISON / 'comparison_summary.json').open() as stream:
        audited = json.load(stream)['summary']['land']
    expected = [audited['modis_2019_2023_minus_2010'],
                audited['ramip_2035_2049_forced_mean'], audited['magnitude_ratio']]
    np.testing.assert_allclose(
        [obs_window, ramip_window, magnitude_ratio], expected, rtol=0, atol=2e-15)
    return dict(yrs_o=yrs_o, val_anom=val_anom, yrs_r=yrs_r,
                mmm_r=mmm_r, std_r=std_r,
                panel_b_region='EA land: 20-53N, 95-133E',
                panel_b_model_order='ensemble-mean difference within model, then equal model weight',
                panel_b_uncertainty='annual intermodel standard deviation (ddof=1)',
                panel_b_source=str((COMPARISON / 'aod_yearly_comparison.csv').relative_to(ROOT)),
                panel_b_checks=dict(modis_2019_2023_minus_2010=obs_window,
                    ramip_2035_2049_forced_mean=ramip_window,
                    magnitude_ratio=magnitude_ratio))


def cache_data(data):
    with open(PKL, 'wb') as stream:
        pickle.dump(data, stream)
    print(f'cached -> {PKL}')


def land_member_errors(data):
    """Match the member error bars to the existing native-grid EA-land points.

    Keep the original scenario contrast, normalization and +/-1.96 SE rule.
    Do not rewrite the historical cache when repairing a loaded payload.
    """
    payload = dict(data['payload'])
    if payload.get('member_error_region') == 'EA land: 20-53N, 95-133E':
        return data
    with open(os.path.join(r7sd.CACHE_DIR,
              f'step_R7_sanity_pass_fail_2deg_w{WINDOW}_raw.csv'), newline='') as stream:
        rows = list(csv.DictReader(stream))
    samples, masks = {}, {}
    for var, axis in [('tas', 'T'), (r7sd.Q_VAR, 'Q')]:
        sigma, = [float(row['sigma_model_native_eamean']) for row in rows
                  if row['level'] == 'MMM' and row['var'] == var]
        errors, members = [], []
        for i, model in enumerate(payload['common_models']):
            path = Path(r7sc.NATIVE_DIR) / f'{model}_{var}_beta_member_forced_w{WINDOW}_native_raw.nc'
            with xr.open_dataset(path) as ds:
                lat, lon = ds['lat'].values, ds['lon'].values
                # Same conservative >0.5 ERA5 land mask as the point estimates.
                # A failed mask must raise, never silently fall back to ocean.
                grid = (lat.tobytes(), lon.tobytes())
                if grid not in masks:
                    masks[grid] = r7sc.regrid_lsm(lat, lon, method='conservative')
                mask = masks[grid]
                values = np.array([r7sc.coslat_area_mean(field, lat, lon, mask=mask)
                                   for field in ds['beta_member'].values]) / sigma
            assert np.isfinite(values).all() and len(values) == payload['pts_n'][i], model
            point_path = Path(r7sc.NATIVE_DIR) / f'{model}_{var}_beta_forced_w{WINDOW}_native_raw.nc'
            with xr.open_dataset(point_path) as ds:
                np.testing.assert_array_equal(ds['lat'].values, lat)
                np.testing.assert_array_equal(ds['lon'].values, lon)
                point = r7sc.coslat_area_mean(ds['beta'].values, lat, lon, mask=mask) / sigma
            np.testing.assert_allclose(point, payload['pts_' + axis][i], rtol=0, atol=1e-12,
                                       err_msg=f'{model} {var}: point/mask mismatch')
            errors.append(values.std(ddof=1))
            members.append(values)
            print(f'EA-land member spread: {model} {var} = {errors[-1]:.10f}', flush=True)
        payload['pts_' + axis + '_err'] = np.asarray(errors)
        samples[axis] = np.asarray(members)
    payload['member_error_region'] = 'EA land: 20-53N, 95-133E'
    payload['land_member_slopes_normalized'] = samples
    return dict(data, payload=payload)


def build_data():
    print('[a] RAMIP MMM AOD trend (9-model xesmf) ...')
    a_field, a_lat, a_lon, _ = aodmmm.build_mmm_field('trend', aodmmm.WINDOW)
    print('[b] MODIS EA-land AOD + RAMIP EA-land forced MMM ...')
    panel_b = load_land_aod_series()
    print('[c,d] R7sd sanity bivariate payload ...')
    payload = r7sd.build_payload(WINDOW)
    data = dict(a_field=a_field, a_lat=a_lat, a_lon=a_lon,
                payload=payload, **panel_b)
    data = land_member_errors(data)
    cache_data(data)
    return data


def load_data(require_land=True):
    with open(PKL, 'rb') as f:
        data = pickle.load(f)
    if require_land and data.get('panel_b_region') != 'EA land: 20-53N, 95-133E':
        raise RuntimeError('Cached panel b is not the EA-land series; rerun with --refresh-aod-series.')
    return land_member_errors(data)


# ---------------------------------------------------------------------------
# Panel drawers
# ---------------------------------------------------------------------------
def _map_ticks(ax, show_xlabels):
    ax.set_extent([EXTENT_LON[0], EXTENT_LON[1], EXTENT_LAT[0], EXTENT_LAT[1]], crs=PR)
    ax.set_xticks(XTICKS, crs=PR)
    ax.set_yticks(YTICKS, crs=PR)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=TICK_FS, length=3, labelbottom=show_xlabels, labelleft=True)


def draw_a(fig, ax, cax, D, show_xlabels):
    """RAMIP MMM AOD trend map (BuBr, Fig.3 framing)."""
    field, lat, lon = D['a_field'], D['a_lat'], D['a_lon']
    vlim = aodmmm.VLIM_TREND
    levels = np.linspace(-vlim, vlim, aodmmm.N_LEVELS)
    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    cs = ax.contourf(lon, lat, field, levels=levels, cmap=BuBr, norm=norm,
                     extend='both', transform=PR)
    ax.coastlines(linewidth=0.65, color='k')
    lo1, lo2 = EA_LON; la1, la2 = EA_LAT
    ax.plot([lo1, lo2, lo2, lo1, lo1], [la1, la1, la2, la2, la1],
            color='k', lw=1.1, transform=PR, zorder=5)
    _map_ticks(ax, show_xlabels)
    ax.set_title('AOD trend', fontsize=14, fontweight='bold', pad=6)
    cb = fig.colorbar(cs, cax=cax, extend='both', ticks=np.linspace(-vlim, vlim, 5))
    cb.ax.tick_params(labelsize=9)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:g}'))
    cb.ax.set_title('[/yr]', size=11, pad=5)


def draw_c(ax, D, show_xlabels, physical_scales=None):
    """RAMIP MMM T2m-q2m bivariate map (Fig.3 framing; reuses r7sd content)."""
    p = D['payload']
    bt, bq = p['bt_std'], p['bq_std']
    if physical_scales is not None:
        # Fixed colour coordinates, not division by climatological variability.
        bt = bt / physical_scales[0] * VMAX_C
        bq = bq / physical_scales[1] * VMAX_C
    lat, lon = p['lat_2d'], p['lon_2d']
    lsm, sig = p['lsm_2d'], p['sig_q']
    ax.set_extent([EXTENT_LON[0], EXTENT_LON[1], EXTENT_LAT[0], EXTENT_LAT[1]], crs=PR)
    ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=0.5)
    ax.add_feature(cfeature.LAND, facecolor='white', zorder=0.6)
    bt_land = np.where(lsm, bt, np.nan)
    bq_land = np.where(lsm, bq, np.nan)
    rgba = r7sd.bivariate_rgb(bt_land, bq_land, VMAX_C)
    origin = 'lower' if lat[0] < lat[-1] else 'upper'
    ax.imshow(rgba, extent=(lon.min(), lon.max(), lat.min(), lat.max()),
              origin=origin, transform=PR, interpolation='nearest', zorder=1.5)
    with plt.rc_context({'hatch.color': 'k', 'hatch.linewidth': 0.4}):
        ax.contourf(lon, lat, sig.astype(int), levels=[0.5, 1.5], colors='none',
                    hatches=['////'], transform=PR, zorder=3.0)
    lo1, lo2 = EA_LON; la1, la2 = EA_LAT
    ax.plot([lo1, lo2, lo2, lo1, lo1], [la1, la1, la2, la2, la1],
            color='k', lw=1.1, transform=PR, zorder=4.5)
    ax.coastlines(linewidth=0.65, color='k', zorder=5.0)
    _map_ticks(ax, show_xlabels)
    if physical_scales is None:
        draw_c_legend(ax, VMAX_C)
    else:
        draw_c_legend(ax, VMAX_C, physical_scales=physical_scales)
    ax.set_title('JJA 2035-2049', fontsize=13, fontweight='bold', pad=6)


def draw_c_legend(ax, vmax, physical_scales=None):
    """Compact bivariate matrix legend for c (bottom-right, over white ocean).

    Each tick/axis number gets its own small white bbox so it stays readable
    without a large box blanking the map (e.g. Japan).
    """
    ax_lg = ax.inset_axes([0.805, 0.17, 0.17, 0.30])
    ax_lg.set_zorder(6)
    n = 120
    xs = np.linspace(-vmax, vmax, n)
    X, Y = np.meshgrid(xs, xs)
    ax_lg.imshow(r7sd.bivariate_rgb(X, Y, vmax), origin='lower',
                 extent=(-vmax, vmax, -vmax, vmax), aspect='equal')
    edges = r7sd._band_edges_from(r7sd.N_LEVELS, r7sd.BAND_EDGES)
    for e in edges:
        if e == 0:
            continue
        for s in (1, -1):
            ax_lg.axvline(s * e * vmax, color='k', lw=0.3, alpha=0.5)
            ax_lg.axhline(s * e * vmax, color='k', lw=0.3, alpha=0.5)
    ax_lg.axhline(0, color='k', lw=0.5); ax_lg.axvline(0, color='k', lw=0.5)
    ax_lg.set_xlabel(r'$\beta_{T2m}$', fontsize=8, labelpad=1)
    ax_lg.set_ylabel(r'$\beta_{q2m}$', fontsize=8, labelpad=1)
    ax_lg.tick_params(labelsize=6, pad=1.5, length=2)
    ax_lg.set_xticks([-vmax, 0, vmax]); ax_lg.set_yticks([-vmax, 0, vmax])
    if physical_scales is not None:
        tmax, qmax = physical_scales
        ax_lg.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/vmax*tmax:g}'))
        ax_lg.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y/vmax*qmax:g}'))
        ax_lg.set_xlabel('[K/decade]', fontsize=8, labelpad=1)
        ax_lg.set_ylabel(r'[g kg$^{-1}$/decade]', fontsize=8, labelpad=1)
    for sp in ax_lg.spines.values():
        sp.set_linewidth(0.8)
    for x, y, lbl in [(vmax * .5, vmax * .5, 'Hot\nHumid'),
                      (-vmax * .5, vmax * .5, 'Cool\nHumid'),
                      (-vmax * .5, -vmax * .5, 'Cool\nDry'),
                      (vmax * .5, -vmax * .5, 'Hot\nDry')]:
        ax_lg.text(x, y, lbl, ha='center', va='center', fontsize=6.5, fontweight='bold')
    wbb = dict(facecolor='white', edgecolor='none', alpha=0.9, pad=0.4)
    for lb in ax_lg.get_xticklabels() + ax_lg.get_yticklabels():
        lb.set_bbox(wbb)
    ax_lg.xaxis.label.set_bbox(wbb)
    ax_lg.yaxis.label.set_bbox(wbb)
    ax_lg.patch.set_alpha(0)


def draw_b(ax, D):
    """EA-land AOD: MODIS (top axis) vs RAMIP forced MMM (bottom axis)."""
    yrs_o, val_anom = D['yrs_o'], D['val_anom']
    yrs_r, mmm_r, std_r = D['yrs_r'], D['mmm_r'], D['std_r']
    ax_t = ax.twiny()
    r0, r1 = obsramip.RAMIP_RANGE
    sel_r = (yrs_r >= r0) & (yrs_r <= r1)
    yr_r, m_r, s_r = yrs_r[sel_r], mmm_r[sel_r], std_r[sel_r]
    line_r, = ax.plot(yr_r, m_r, color=TEAL, lw=2, label='RAMIP')
    ax.plot(yr_r, m_r + s_r, color=TEAL, lw=1.0, ls=obsramip.DASHED_STYLE)
    ax.plot(yr_r, m_r - s_r, color=TEAL, lw=1.0, ls=obsramip.DASHED_STYLE)
    ax.axhline(0, color='k', lw=1, zorder=-1)
    ax.axvline(2035, color='0.45', lw=0.8, zorder=0)

    o0, o1 = obsramip.OBS_RANGE
    sel_o = (yrs_o >= o0) & (yrs_o <= o1)
    line_o, = ax_t.plot(yrs_o[sel_o], val_anom[sel_o], color='k', lw=2, label='MODIS')

    ax.set_xlim(r0, r1)
    ax.set_xticks([2015, 2025, 2035, 2045])
    ax.tick_params(axis='x', colors=TEAL, labelsize=TICK_FS)
    ax.spines['bottom'].set_color(TEAL)
    ax.spines['top'].set_visible(False)
    ax.set_yticks([0.0, -0.1, -0.2, -0.3])              # sparser y-ticks
    ax.tick_params(axis='y', labelsize=TICK_FS)

    ax_t.set_xlim(o0, o1)
    ax_t.set_xticks([2010, 2015, 2020])
    ax_t.tick_params(axis='x', colors='k', labelsize=TICK_FS)
    ax_t.spines['top'].set_color('k')
    ax_t.spines['bottom'].set_visible(False)

    ax.legend([line_o, line_r], ['MODIS', 'RAMIP'], loc='lower left',
              frameon=False, prop={'style': 'italic', 'size': 10})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--refresh-aod-series', action='store_true',
                    help='keep cached map/T/q panels and replace panel b with audited EA-land series')
    args = ap.parse_args()
    if args.rebuild and args.refresh_aod_series:
        ap.error('--rebuild and --refresh-aod-series are mutually exclusive')
    if args.rebuild or not os.path.exists(PKL):
        D = build_data()
    elif args.refresh_aod_series:
        D = load_data(require_land=False)
        D.update(load_land_aod_series())
        cache_data(D)
    else:
        D = load_data()

    render(D, OUTPATH, DELIVERABLES)


def make_figure(D, physical_scales=None, scenario_summary=None):
    """Build the original four panels without writing historical outputs."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ar = FIG_W / FIG_H
    wM = 0.44
    hM = MAP_ASPECT * wM * ar
    xL = 0.05
    yC = 0.07
    yA = yC + hM + 0.095

    ax_a = fig.add_axes([xL, yA, wM, hM], projection=PROJ_MAP)
    ax_c = fig.add_axes([xL, yC, wM, hM], projection=PROJ_MAP)
    cax_a = fig.add_axes([xL + wM + 0.008, yA, 0.011, hM])

    # right column: d square (height == c height); b squished so its letter lands
    # at the same height as a's letter (top axis would otherwise push it up).
    wSq = hM / ar
    xR = 0.66
    delta = 0.025                                        # b taller (less squished)
    ax_b = fig.add_axes([xR, yA, wSq, hM - delta])
    ax_d = fig.add_axes([xR, yC, wSq, hM])
    # per-model legend for d, in the gap between c and d (d's y-axis is moved to
    # the right so its left side is clean and the legend does not collide with it)
    ax_leg = fig.add_axes([0.515, yC, 0.135, hM])
    ax_leg.axis('off')

    draw_a(fig, ax_a, cax_a, D, show_xlabels=False)
    draw_c(ax_c, D, show_xlabels=True, physical_scales=physical_scales)
    draw_b(ax_b, D)
    if physical_scales is None:
        r7sd.draw_panel_b(ax_d, D['payload'])
    else:
        saved = r7sd.SCATTER_AXIS_LIM, r7sd.SCATTER_AXIS_TICKS
        try:
            r7sd.SCATTER_AXIS_LIM, r7sd.SCATTER_AXIS_TICKS = .35, (-.2, 0, .2)
            r7sd.draw_panel_b(ax_d, D['payload'])
        finally:
            r7sd.SCATTER_AXIS_LIM, r7sd.SCATTER_AXIS_TICKS = saved
        ax_d.set_xlabel('[K/decade]', fontsize=12)
        ax_d.set_ylabel(r'[g kg$^{-1}$/decade]', fontsize=12)
    # Preserve the requested original zoom; long error bars may be clipped.
    ax_d.yaxis.set_label_position('right')
    ax_d.yaxis.tick_right()
    ax_d.tick_params(axis='both', labelsize=TICK_FS)
    handles, labels = ax_d.get_legend_handles_labels()
    if ax_d.get_legend():
        ax_d.get_legend().remove()
    ax_leg.legend(handles, labels, loc='center', frameon=False,
                  prop={'style': 'italic', 'size': 9},
                  handletextpad=0.4, labelspacing=0.7, borderaxespad=0)
    if scenario_summary is not None:
        draw_scenario_inset(ax_d, scenario_summary)

    top_y = yA + hM + 0.015
    bot_y = yC + hM + 0.015
    for x, yy, s in [(xL, top_y, 'a'), (xR, top_y, 'b'), (xL, bot_y, 'c'), (xR, bot_y, 'd')]:
        fig.text(x, yy, s, fontsize=13, fontweight='bold', va='bottom', ha='left')
    return fig


def draw_scenario_inset(ax, summary):
    """Keep scenario background trends separate from the original response zoom."""
    inset = ax.inset_axes([.08, .64, .32, .31])
    for point, sd, marker, color, label in zip(
            summary['scenario_points'], summary['scenario_sd'], ('s', '*'),
            ('#4e5964', 'teal'), ('C', 'E')):
        inset.errorbar(*point, xerr=sd[0], yerr=sd[1], fmt=marker, color=color,
                       markersize=3.5 if marker == 's' else 5.5,
                       elinewidth=.7, capsize=1.5, zorder=3)
        inset.annotate(label, point, xytext=(-7, -8) if label == 'C' else (4, 4),
                       textcoords='offset points', fontsize=6, color=color)
    inset.annotate('', xy=summary['scenario_points'][1], xytext=summary['scenario_points'][0],
                   arrowprops=dict(arrowstyle='->', color='k', lw=.7, shrinkA=3, shrinkB=4))
    inset.set(xlim=(.25, .85), ylim=(.15, .65), xticks=[.3, .6], yticks=[.2, .5])
    inset.set_title('MMM: SSP370 → eas126aer', fontsize=5.5, pad=3)
    inset.set_xlabel(r'$\beta_{T2m}$', fontsize=6, labelpad=0)
    inset.set_ylabel(r'$\beta_{q2m}$', fontsize=6, labelpad=0)
    inset.tick_params(labelsize=5.5, length=2, pad=1)
    for spine in inset.spines.values():
        spine.set_linewidth(.6)
    return inset


def render(D, output_path, deliverables=()):
    """Reuse the original layout without overwriting unrelated deliverables."""
    fig = make_figure(D)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    for target in deliverables:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, target)
    print(f'saved -> {output_path}')
    if deliverables:
        print('copied -> ' + ', '.join(str(path) for path in deliverables))
    return fig


if __name__ == '__main__':
    main()
