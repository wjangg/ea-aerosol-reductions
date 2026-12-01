#!/usr/bin/env python
"""fig_part1_compound_4panel.py
==============================
Part 1 (reanalysis + obs compound) summary — one 4-panel figure, styled to match
the species-attribution paper (fig_chain_map / fig_global_perf).

Layout (2x2):
  a  bivariate T2m-q2m trend map, JJA 1999-2011   |  b  same, JJA 2011-2023
  c  EA-box JJA AOD time series (MERRA-2 + MODIS)  |  d  MODIS JJA dAOD map

Data-loaders are IMPORTED from the original compound scripts (no re-derivation):
  - fig_bivariate_trend_p1.load_caches / bivariate_rgb   (a, b)
  - step_A_merra2_modis_jja_breakyear.load_{merra2,modis}_jja_ts + utils fit  (c)
  - step_A3_modis_jja_aod_diff_map.load_modis_jja_grid / period_mean          (d)

Panel d colours use the paper Figure 1 AOD colormap ("BuBr": neg=blue, pos=brown).

Heavy I/O is cached to fig4panel_data.npz; delete it (or --rebuild) to recompute.
2026-09-01: bottom-left cell split into c (AOD) / d (hot-humid month frequency,
EA land, +1sigma T and q), sharing the 1980-2023 axis; the dAOD map becomes e.
Output filename kept (fig_part1_compound_4panel.png -> latex_ppt/figures/fig_part1_obs.png).

CLI
---
  /home/ginseng15/.conda/envs/p3.11_cpu/bin/python fig_part1_compound_4panel.py
  /home/ginseng15/.conda/envs/p3.11_cpu/bin/python fig_part1_compound_4panel.py --rebuild
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy import stats

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.default': 'regular'})

HERE     = os.path.dirname(os.path.abspath(__file__))
COMPOUND = '/home/ginseng15/task2/script-01/compound'
for _p in (HERE, COMPOUND, os.path.join(COMPOUND, 'analysis')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fig_bivariate_trend_p1 as biv                      # noqa: E402
import step_A3_modis_jja_aod_diff_map as aodmap           # noqa: E402
import step_A_merra2_modis_jja_breakyear as brk           # noqa: E402
import step_A6_compound_freq_ea_timeseries as a6           # noqa: E402  (hot-humid freq)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import stagem_common as sc                                  # noqa: E402  (P1/P2 windows)
from utils import piecewise_linear_fit                    # noqa: E402

CACHE   = os.path.join(HERE, 'fig4panel_data.npz')
OUTPATH = os.path.join(HERE, 'fig_part1_compound_4panel.png')

# --- paper Figure 1 AOD colormap (BuBr: neg=blue, pos=brown) ---
BuBr = LinearSegmentedColormap.from_list('BuBr', [
    '#053061', '#2166ac', '#4393c3', '#92c5de', '#d1e5f0',
    '#f7f7f7',
    '#f6e8c3', '#dfc27d', '#bf812d', '#8c510a', '#543005'])

# --- shared map framing (a, b, d identical → equal physical panel size) ---
EXTENT_LON = biv.DOMAIN_LON          # (60, 168)
EXTENT_LAT = biv.DOMAIN_LAT          # (10, 63)
MAP_XTICKS = biv.XTICKS              # [60, 90, 120, 150]
MAP_YTICKS = biv.YTICKS              # [20, 40, 60]
MAP_ASPECT = (EXTENT_LAT[1] - EXTENT_LAT[0]) / (EXTENT_LON[1] - EXTENT_LON[0])

# --- panel d (AOD map) ---
AOD_DOMAIN_LON = (60.0, 168.0)       # match a/b so the EA box sits centred
AOD_DOMAIN_LAT = (10.0, 63.0)
AOD_VLIM       = 0.30
AOD_NLEVELS    = 21

# --- panel c (line graph) styling ---
C_MERRA_COLOR = 'k'
C_MODIS_COLOR = 'royalblue'
C_FIT_COLOR   = 'dimgray'
C_TREND_COLOR = 'royalblue'
C_LINE_LW     = 1.5
C_FIT_LW      = 0.9                   # trend lines: thin solid (was dashed)
C_MS          = 4.5

# --- figure layout (explicit add_axes → identical panels) ---
FIG_W, FIG_H = 11.0, 6.0              # match paper Figure 3 (fig_chain_map) canvas
PANEL_W  = 0.40
COL_GAP  = 0.05
ROW_GAP  = 0.075
MARGIN_L = 0.055
MARGIN_B = 0.09
DPI      = 300

PR = ccrs.PlateCarree()


# ---------------------------------------------------------------------------
# Data (compute once, cache)
# ---------------------------------------------------------------------------
def build_data():
    print('[a,b] bivariate trend caches ...')
    d = biv.load_caches()

    print('[c] MERRA-2 + MODIS EA-box JJA AOD time series ...')
    yr_m2, ts_m2 = brk.load_merra2_jja_ts(*brk.MERRA2_YEAR_RANGE,
                                          brk.EA_BOX_LON, brk.EA_BOX_LAT)
    fit = piecewise_linear_fit(yr_m2, ts_m2)
    T = fit['T']; Tlo, Thi = fit['T_ci95']
    y_fit = np.where(yr_m2 <= T, fit['a'] + fit['b1'] * (yr_m2 - T),
                     fit['a'] + fit['b2'] * (yr_m2 - T))
    yr_md, ts_md = brk.load_modis_jja_ts(*brk.MODIS_YEAR_RANGE,
                                         brk.EA_BOX_LON, brk.EA_BOX_LAT)
    mask = yr_md >= brk.MODIS_TREND_START
    res = stats.linregress(yr_md[mask].astype(float), ts_md[mask].astype(float))
    md_tx = yr_md[mask].astype(float)
    md_ty = res.slope * md_tx + res.intercept

    print('[d] hot-humid month frequency, EA land (step_A6 loader) ...')
    yrs_hh, arr_hh, hlat, hlon = a6.load_freq('warmwet')
    lsm_hh = a6.load_land_mask(hlat, hlon)
    ts_hh = a6.cos_lat_box_mean(arr_hh, hlat, hlon, mask=lsm_hh)
    yrs_hh = np.asarray(yrs_hh, float); ts_hh = np.asarray(ts_hh, float)
    for w0, w1 in (sc.P1, sc.P2):
        kk = (yrs_hh >= w0) & (yrs_hh <= w1)
        r = stats.linregress(yrs_hh[kk], ts_hh[kk])
        print(f'    hot-humid beta {w0}-{w1}: {r.slope*10:+.3f} /decade (p={r.pvalue:.3f})')

    print('[e] MODIS JJA AOD grid + period means ...')
    jja_year, alat, alon, years = aodmap.load_modis_jja_grid(
        aodmap.P1_RANGE[0], aodmap.P2_RANGE[1], AOD_DOMAIN_LON, AOD_DOMAIN_LAT)
    v_p1, _ = aodmap.period_mean(jja_year, years, aodmap.P1_RANGE)
    v_p2, _ = aodmap.period_mean(jja_year, years, aodmap.P2_RANGE)
    aod_diff = v_p2 - v_p1

    np.savez_compressed(
        CACHE,
        bt1=d['bt1'], bm1=d['bm1'], bt2=d['bt2'], bm2=d['bm2'],
        blat=d['lat'], blon=d['lon'],
        yr_m2=yr_m2, ts_m2=ts_m2, y_fit=y_fit,
        T=np.array([T]), Tlo=np.array([Tlo]), Thi=np.array([Thi]),
        yr_md=yr_md, ts_md=ts_md, md_tx=md_tx, md_ty=md_ty,
        yr_hh=yrs_hh, ts_hh=ts_hh,
        aod_diff=aod_diff, alat=alat, alon=alon)
    print(f'cached -> {CACHE}')


def load_data():
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Panel drawers
# ---------------------------------------------------------------------------
def _panel_letter(ax, letter):
    ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='bottom', ha='left')


def draw_bivariate(ax, bt, bm, lat, lon, letter, title, show_ylabels,
                   physical_scales=None):
    """a / b — Stevens2D bivariate trend map (extent/style from biv, matched Fig.3)."""
    if physical_scales is not None:
        bt = bt / physical_scales[0] * biv.VMAX_AB
        bm = bm / physical_scales[1] * biv.VMAX_AB
    rgb = biv.bivariate_rgb(bt, bm, biv.VMAX_AB)
    ax.set_extent([biv.DOMAIN_LON[0], biv.DOMAIN_LON[1],
                   biv.DOMAIN_LAT[0], biv.DOMAIN_LAT[1]], crs=PR)
    ax.coastlines(linewidth=0.65)
    biv.overlay_ea(ax)
    ax.imshow(rgb, extent=(float(lon.min()), float(lon.max()),
                           float(lat.min()), float(lat.max())),
              origin='upper', transform=PR, interpolation='nearest')
    ax.set_xticks(biv.XTICKS, crs=PR)
    ax.set_yticks(biv.YTICKS, crs=PR)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=9, length=3)
    ax.tick_params(labelleft=show_ylabels)
    _panel_letter(ax, letter)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=6)


def draw_bivariate_legend(ax, physical_scales=None):
    """Reduced-size bivariate matrix legend (bottom-right of a top panel)."""
    vmax = biv.VMAX_AB
    ax_lg = ax.inset_axes([0.805, 0.135, 0.155, 0.275])
    n = 120
    xs = np.linspace(-vmax, vmax, n)
    Xlg, Ylg = np.meshgrid(xs, xs)
    ax_lg.imshow(biv.bivariate_rgb(Xlg, Ylg, vmax), origin='lower',
                 extent=(-vmax, vmax, -vmax, vmax), aspect='equal')
    edges = biv._band_edges_from(biv.N_LEVELS, biv.BAND_EDGES)
    for e in edges:
        if e == 0:
            continue
        for sign in (1, -1):
            ax_lg.axvline(sign * e * vmax, color='k', lw=0.3, alpha=0.5)
            ax_lg.axhline(sign * e * vmax, color='k', lw=0.3, alpha=0.5)
    ax_lg.axhline(0, color='k', lw=0.5); ax_lg.axvline(0, color='k', lw=0.5)
    ax_lg.set_xlabel(r'$\beta_{T2m}$', fontsize=8, labelpad=2)
    ax_lg.set_ylabel(r'$\beta_{q2m}$', fontsize=8, labelpad=1)
    ax_lg.tick_params(labelsize=6, pad=1, length=2)
    ax_lg.set_xticks([-vmax, 0, vmax]); ax_lg.set_yticks([-vmax, 0, vmax])
    if physical_scales is not None:
        ax_lg.xaxis.set_major_formatter(plt.FuncFormatter(
            lambda value, _: f'{value / vmax * physical_scales[0]:g}'))
        ax_lg.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda value, _: f'{value / vmax * physical_scales[1]:g}'))
        ax_lg.set_xlabel('[K/decade]', fontsize=8, labelpad=2)
        ax_lg.set_ylabel(r'[g kg$^{-1}$/decade]', fontsize=8, labelpad=1)
    for spine in ax_lg.spines.values():
        spine.set_linewidth(0.8)
    for x, y, lbl in [(+vmax * 0.5, +vmax * 0.5, 'Hot\nHumid'),
                      (-vmax * 0.5, +vmax * 0.5, 'Cool\nHumid'),
                      (-vmax * 0.5, -vmax * 0.5, 'Cool\nDry'),
                      (+vmax * 0.5, -vmax * 0.5, 'Hot\nDry')]:
        ax_lg.text(x, y, lbl, ha='center', va='center', fontsize=6.5,
                   color='k', fontweight='bold')
    ax_lg.set_zorder(5)
    ax_lg.patch.set_facecolor('white'); ax_lg.patch.set_alpha(0.95)


def draw_lines(ax, D, letter):
    """c — EA-box JJA AOD time series (MERRA-2 + MODIS), thin-solid fits.

    T* / 95% CI stay as visual guides (pink band + crimson line); their numeric
    values live in the caption, not the legend.
    """
    T = float(D['T'][0]); Tlo = float(D['Tlo'][0]); Thi = float(D['Thi'][0])
    ax.plot(D['yr_m2'], D['ts_m2'], f'{brk.MERRA2_MARKER}-', color=C_MERRA_COLOR,
            lw=C_LINE_LW, ms=C_MS, label=brk.MERRA2_LABEL, zorder=3)
    ax.plot(D['yr_m2'], D['y_fit'], '-', color=C_FIT_COLOR, lw=C_FIT_LW, zorder=5)
    ax.axvline(T, color=brk.T_LINE_COLOR, ls='--', lw=brk.T_LINE_LW,
               alpha=brk.T_LINE_ALPHA, zorder=1)
    ax.axvspan(Tlo, Thi, color=brk.CI_COLOR, alpha=brk.CI_ALPHA, zorder=0)
    ax.plot(D['yr_md'], D['ts_md'], f'{brk.MODIS_MARKER}-', color=C_MODIS_COLOR,
            lw=C_LINE_LW, ms=C_MS, label=brk.MODIS_LABEL, zorder=4)
    ax.plot(D['md_tx'], D['md_ty'], '-', color=C_TREND_COLOR, lw=C_FIT_LW, zorder=5)
    ax.set_xticks([1980, 1990, 2000, 2010, 2020])
    ax.set_xlim(float(D['yr_m2'].min()) - 1, float(D['yr_m2'].max()) + 1)
    ax.tick_params(labelsize=9)
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.30 * (y1 - y0))   # legend headroom
    ax.legend(frameon=False, prop={'style': 'italic', 'size': 9}, loc='upper left',
              ncol=2, handlelength=1.6, columnspacing=1.2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    _panel_letter(ax, letter)
    ax.set_title('AOD', fontsize=13, fontweight='bold', pad=6)


def draw_hh(ax, D, letter):
    """d — EA-land hot-humid month frequency (months/JJA), 1980-2023.

    Series in crimson (panel c uses black for MERRA-2); the two window fits
    (1999-2011, 2011-2023) are thin light-grey solid lines, no legend, no break
    line/band (the hot-humid breakpoint test was dropped — period trends only).
    Slopes live in the caption.
    """
    HH_COLOR, FIT_GREY = 'crimson', '0.60'
    yrs, ts = D['yr_hh'].astype(float), D['ts_hh'].astype(float)
    ax.plot(yrs, ts, 'o-', color=HH_COLOR, lw=1.0, ms=3.2, zorder=3)
    for w0, w1 in (sc.P1, sc.P2):
        kk = (yrs >= w0) & (yrs <= w1)
        ax.plot([w0, w1], np.polyval(np.polyfit(yrs[kk], ts[kk], 1), [w0, w1]),
                ls='-', color=FIT_GREY, lw=1.0, zorder=4)
    ax.set_xticks([1980, 1990, 2000, 2010, 2020])
    ax.set_xlim(float(D['yr_m2'].min()) - 1, float(D['yr_m2'].max()) + 1)
    y0, y1 = ax.get_ylim(); ax.set_ylim(0, y1 + 0.10 * (y1 - y0))
    ax.set_ylabel('months/JJA', fontsize=9)
    ax.tick_params(labelsize=9)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    _panel_letter(ax, letter)
    ax.set_title('Hot\u2013humid frequency', fontsize=13, fontweight='bold', pad=6)


def draw_aod_map(fig, ax, cax, D, letter):
    """d — MODIS JJA dAOD map (P2-P1), BuBr colormap (paper Fig.1 AOD colours).

    Extent/ticks identical to a,b so the EA box is framed the same way.
    """
    diff, lat, lon = D['aod_diff'], D['alat'], D['alon']
    levels = np.linspace(-AOD_VLIM, AOD_VLIM, AOD_NLEVELS)
    norm = TwoSlopeNorm(vmin=-AOD_VLIM, vcenter=0.0, vmax=AOD_VLIM)
    cs = ax.contourf(lon, lat, diff, levels=levels, cmap=BuBr, norm=norm,
                     extend='both', transform=PR)
    ax.set_extent([EXTENT_LON[0], EXTENT_LON[1], EXTENT_LAT[0], EXTENT_LAT[1]], crs=PR)
    ax.coastlines(linewidth=0.65, color='k')
    lo1, lo2 = aodmap.EA_BOX_LON; la1, la2 = aodmap.EA_BOX_LAT
    ax.plot([lo1, lo2, lo2, lo1, lo1], [la1, la1, la2, la2, la1],
            color='k', lw=1.1, transform=PR, zorder=5)
    ax.set_xticks(MAP_XTICKS, crs=PR)
    ax.set_yticks(MAP_YTICKS, crs=PR)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=9, length=3)
    _panel_letter(ax, letter)
    p1, p2 = aodmap.P1_RANGE, aodmap.P2_RANGE
    ax.set_title(rf'$\Delta$AOD  ({p2[0]}-{p2[1]}) $-$ ({p1[0]}-{p1[1]})',
                 fontsize=12, fontweight='bold', pad=6)
    cb = fig.colorbar(cs, cax=cax, extend='both',
                      ticks=np.linspace(-AOD_VLIM, AOD_VLIM, 5))
    cb.ax.tick_params(labelsize=8)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:g}'))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuild', action='store_true', help='recompute cached data')
    args = ap.parse_args()

    if args.rebuild or not os.path.exists(CACHE):
        build_data()
    D = load_data()
    fig = make_figure(D)
    fig.savefig(OUTPATH, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'saved -> {OUTPATH}')


def make_figure(D, physical_scales=None):
    """Build the original five panels without writing historical outputs."""
    fh = MAP_ASPECT * PANEL_W * (FIG_W / FIG_H)      # panel height (fig fraction)
    xL = MARGIN_L
    xR = MARGIN_L + PANEL_W + COL_GAP
    yB = MARGIN_B
    yT = MARGIN_B + fh + ROW_GAP

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax_a = fig.add_axes([xL, yT, PANEL_W, fh], projection=PR)
    ax_b = fig.add_axes([xR, yT, PANEL_W, fh], projection=PR)
    gap_in = 0.06                                      # gap between c and d (fig frac)
    hh = (fh - gap_in) / 2.0
    ax_c = fig.add_axes([xL, yB + hh + gap_in, PANEL_W, hh])   # AOD series
    ax_d = fig.add_axes([xL, yB, PANEL_W, hh])                 # hot-humid frequency
    ax_e = fig.add_axes([xR, yB, PANEL_W, fh], projection=PR)  # dAOD map
    cax  = fig.add_axes([xR + PANEL_W + 0.012, yB, 0.012, fh])   # full panel height

    draw_bivariate(ax_a, D['bt1'], D['bm1'], D['blat'], D['blon'],
                   'a', biv.P1_LABEL, show_ylabels=True, physical_scales=physical_scales)
    draw_bivariate(ax_b, D['bt2'], D['bm2'], D['blat'], D['blon'],
                   'b', biv.P2_LABEL, show_ylabels=False, physical_scales=physical_scales)
    draw_bivariate_legend(ax_a, physical_scales=physical_scales)
    draw_lines(ax_c, D, 'c')
    ax_c.tick_params(labelbottom=False)
    draw_hh(ax_d, D, 'd')
    draw_aod_map(fig, ax_e, cax, D, 'e')

    return fig


if __name__ == '__main__':
    main()
