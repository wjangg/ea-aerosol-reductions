#!/usr/bin/env python
"""
stagem_common.py — Stage M 공용 헬퍼 (2026-08-01)
경로·기간·EA box·coarsen·Welch·metrics csv 갱신·플롯 스타일.
"""
from __future__ import annotations

import csv
import os

import numpy as np
from scipy import stats

ERA5_CACHE = '/geodata3/ginseng15/part1_compound/era5_stagem'
RAMIP_CACHE = '/geodata3/ginseng15/part1_compound/ramip_stagem'
HERE = os.path.dirname(os.path.abspath(__file__))
METRICS_CSV = os.path.join(HERE, 'moisture_circ_metrics.csv')

P1 = (1999, 2011)          # 논문 Fig 1 규약 (fig_bivariate_trend_p1.py, 13yr)
P2 = (2011, 2023)          # 2011 양쪽 포함 (Fig 1 라벨 'JJA 2011-2023')
EA_BOX = (20.0, 53.0, 95.0, 133.0)          # lat_s, lat_n, lon_w, lon_e
G = 9.80665
A_EARTH = 6.371e6


def rcparams(plt):
    plt.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Nimbus Sans', 'Helvetica',
                                             'DejaVu Sans'],
                         'mathtext.default': 'regular', 'font.size': 10,
                         'hatch.color': 'k', 'hatch.linewidth': 0.4})


# ---- part1 house style (fig_part1_ramip_4panel.py 관례) --------------------
XTICKS = [60, 90, 120, 150, 180]
YTICKS = [0, 20, 40, 60]
TICK_FS = 10
DPI = 300


def style_map_ax(ax, extent, show_xlabels=True):
    """기존 part1 지도 스타일: 흰 육지, 검정 해안선 0.65, tick 10pt·len3."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    PR = ccrs.PlateCarree()
    ax.set_extent(extent, crs=PR)
    ax.add_feature(cfeature.LAND, facecolor='white', zorder=0.6)
    ax.coastlines(linewidth=0.65, color='k', zorder=5.0)
    ax.set_xticks([x for x in XTICKS
                   if extent[0] <= x <= extent[1]], crs=PR)
    ax.set_yticks([y for y in YTICKS
                   if extent[2] <= y <= extent[3]], crs=PR)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=TICK_FS, length=3, labelbottom=show_xlabels,
                   labelleft=True)


def draw_ea_box(ax):
    import cartopy.crs as ccrs
    ls, ln, lw_, le = EA_BOX
    ax.plot([lw_, le, le, lw_, lw_], [ls, ls, ln, ln, ls],
            color='k', lw=1.1, transform=ccrs.PlateCarree(), zorder=5)


def panel_letter(ax, s):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='bottom', ha='left')


def house_cbar(fig, cf, ax, unit, nticks=5):
    """지도 세로 길이에 정확히 맞춘 colorbar (cax를 axes 실제 높이로 생성)."""
    import numpy as np_
    try:
        ax.apply_aspect()
    except Exception:
        pass
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.006, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(cf, cax=cax)
    lev = cf.levels
    cb.set_ticks(np_.linspace(lev[0], lev[-1], nticks))
    cb.ax.tick_params(labelsize=9)
    cb.ax.set_title(unit, size=10, pad=5)
    return cb


def split_periods(years, arr):
    """(nyears, ...) → (P1 부분, P2 부분)."""
    years = np.asarray(years)
    return arr[(years >= P1[0]) & (years <= P1[1])], \
           arr[(years >= P2[0]) & (years <= P2[1])]


def welch_p(a1, a2):
    """연도축(0) Welch t-test p-value 장. NaN-safe."""
    return stats.ttest_ind(a1, a2, axis=0, equal_var=False,
                           nan_policy='omit').pvalue


def ols_beta(years, arr):
    """연도축(0) OLS 기울기 β와 p-value(양측). arr (ny, ...)."""
    y = np.asarray(years, float)
    x = y - y.mean()
    a = np.asarray(arr, float)
    am = a.mean(axis=0)
    sxx = (x ** 2).sum()
    beta = np.tensordot(x, a - am, axes=(0, 0)) / sxx
    resid = a - am - beta[None] * x.reshape(-1, *([1] * (a.ndim - 1)))
    n = len(y)
    se = np.sqrt((resid ** 2).sum(axis=0) / (n - 2) / sxx)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df=n - 2)
    return beta, p


def period_beta(years, arr, period):
    """period=(y0,y1) 구간(양끝 포함)의 β, p."""
    years = np.asarray(years)
    m = (years >= period[0]) & (years <= period[1])
    return ols_beta(years[m], arr[m])


def coarsen(a, f):
    """마지막 두 축 block 평균. a: (..., ny, nx)."""
    if f == 1:
        return a
    ny, nx = a.shape[-2] // f * f, a.shape[-1] // f * f
    a = a[..., :ny, :nx]
    sh = a.shape[:-2] + (ny // f, f, nx // f, f)
    return a.reshape(sh).mean(axis=(-3, -1))


def coarsen_coord(c, f):
    if f == 1:
        return np.asarray(c)
    n = len(c) // f * f
    return np.asarray(c)[:n].reshape(-1, f).mean(1)


def ea_box_mean(field, lat, lon, box=EA_BOX):
    """cos(lat) 가중 box 평균. field (..., ny, nx)."""
    ls, ln, lw, le = box
    mlat = (lat >= ls) & (lat <= ln)
    mlon = (lon >= lw) & (lon <= le)
    sub = field[..., mlat, :][..., :, mlon]
    w = np.cos(np.deg2rad(lat[mlat]))[:, None] * np.ones(mlon.sum())[None, :]
    ok = np.isfinite(sub)
    wfull = np.broadcast_to(w, sub.shape)
    return np.nansum(sub * wfull, axis=(-2, -1)) / \
        np.nansum(wfull * ok, axis=(-2, -1))


def update_metrics(rows):
    """metrics csv 부분 갱신 (rowkey=metric+dataset+state 기준 upsert).

    rows: list of dict with keys metric, dataset, state, value, unit, note
    """
    fields = ['metric', 'dataset', 'state', 'value', 'unit', 'note']
    table = {}
    if os.path.exists(METRICS_CSV):
        with open(METRICS_CSV) as f:
            for r in csv.DictReader(f):
                table[(r['metric'], r['dataset'], r['state'])] = r
    for r in rows:
        key = (r['metric'], r['dataset'], r['state'])
        table[key] = {k: str(r.get(k, '')) for k in fields}
    with open(METRICS_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for k in sorted(table):
            w.writerow(table[k])
    return METRICS_CSV


_LSM2 = None


def land_mask_2deg(lat2, lon2):
    """ERA5 lsm(0.25°) → 2° conservative → bool (>0.5). r7sd 관례 재사용."""
    global _LSM2
    if _LSM2 is not None:
        return _LSM2
    import xarray as xr
    import xesmf as xe
    ds = xr.open_dataset('/metdata3/ginseng15/ERA5.landseamask.nc')
    lsm = ds['lsm'].squeeze().rename({'latitude': 'lat', 'longitude': 'lon'})
    if lsm['lat'][0] > lsm['lat'][-1]:
        lsm = lsm.sortby('lat')
    target = xr.Dataset({'lat': (['lat'], np.asarray(lat2)),
                         'lon': (['lon'], np.asarray(lon2))})
    rg = xe.Regridder(lsm.to_dataset(name='lsm'), target,
                      method='conservative', periodic=True,
                      ignore_degenerate=True)
    _LSM2 = rg(lsm).values > 0.5
    ds.close()
    return _LSM2


def westernmost_5880(zg500, lat, lon, lat_band=(25.0, 35.0), thresh=5880.0):
    """thresh gpm 영역(>=thresh)의 최서단 경도 (lat_band 안). 없으면 NaN."""
    m = (lat >= lat_band[0]) & (lat <= lat_band[1])
    mask = zg500[m, :] >= thresh
    if not mask.any():
        return np.nan
    cols = np.where(mask.any(axis=0))[0]
    return float(lon[cols[0]])
