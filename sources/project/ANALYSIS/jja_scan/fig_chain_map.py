#!/usr/bin/env python
"""사슬 지도 2×2 —— 대기 SW 흡수(ATMabs)와 2m 기온(T2m)을 공간에서 확인.

행: ΔATMabs / ΔT2m      열: ΔBC(BCX05-CTRL) / ΔSO2(SO2X05-CTRL)
BC 열은 배출원(중국 동부) 위에 강한 신호, SO2 열은 텅 빔 —— fig_chain 막대의 공간판.
AOD 행은 Figure 1과 중복이라 뺐고, BC-SO2 편차 열은 공간에선 BC열과 거의 같아 뺐다.

연평균 tas/ATMabs 는 nc 720개를 읽어야 해서 annmap_cache.npz 로 캐시한다.
"""
import os

import numpy as np
from netCDF4 import Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy import stats

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.default': 'regular'})

D2 = '/data2/GRIMs_fixedSST'
HERE = os.path.dirname(os.path.abspath(__file__))
NI, NJ = 192, 94
CASES = ['CTRL', 'SO2X05', 'BCX05']
YEARS = list(range(2015, 2035))
WIN = dict(lo0=60, lo1=168, la0=10, la1=63)   # EA box(95-133,20-53) 중앙에 오게 넓힘
EA = dict(lo0=95, lo1=133, la0=20, la1=53)
mlen = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31.])
wmo = mlen / mlen.sum()
PR = ccrs.PlateCarree()
TC = stats.t.ppf(0.975, 19)

with Dataset(f'{D2}/CTRL/2015/grims.201507.monthly.nc') as nc:
    glat = nc['lat'][:].astype(float); glon = nc['lon'][:].astype(float)
LON, LAT = np.meshgrid(glon, glat)
wg = np.cos(np.deg2rad(glat))[:, None] * np.ones((1, NI))


def annual_maps():
    """연평균 tas/ATMabs 연도별 장. 캐시가 있으면 재사용."""
    c = f'{HERE}/annmap_cache.npz'
    if os.path.exists(c):
        z = np.load(c)
        return ({k: z[f'tas_{k}'] for k in CASES},
                {k: z[f'atm_{k}'] for k in CASES}, z['land'])
    tas = {k: np.zeros((20, NJ, NI)) for k in CASES}
    atm = {k: np.zeros((20, NJ, NI)) for k in CASES}
    land = None
    for case in CASES:
        for iy, yr in enumerate(YEARS):
            for i, mm in enumerate(range(1, 13)):
                with Dataset(f'{D2}/{case}/{yr}/grims.{yr}{mm:02d}.monthly.nc') as nc:
                    tas[case][iy] += np.asarray(nc['tas'][0], float) * wmo[i]
                    a = ((np.asarray(nc['rsdt'][0], float) - np.asarray(nc['rsut'][0], float))
                         - (np.asarray(nc['rsds'][0], float) - np.asarray(nc['rsus'][0], float)))
                    atm[case][iy] += a * wmo[i]
                    if land is None:
                        land = np.asarray(nc['slimsk'][0], float) > 0.5
            print(f'  {case} {yr} done', flush=True)
    np.savez_compressed(c, land=land,
                        **{f'tas_{k}': v for k, v in tas.items()},
                        **{f'atm_{k}': v for k, v in atm.items()})
    return tas, atm, land


def diff_stat(a, b):
    d = a - b
    m = d.mean(0)
    se = d.std(0, ddof=1) / np.sqrt(d.shape[0])
    t = np.divide(m, se, out=np.zeros_like(m), where=se > 0)
    return m, t


def main():
    tas, atm, land = annual_maps()

    # 열: ΔBC 먼저, ΔSO2 나중
    COLS = [('BCX05', 'CTRL', r'$\Delta$BC'),
            ('SO2X05', 'CTRL', r'$\Delta$SO$_2$')]
    # 행: (데이터, 좌측라벨, cmap, 색레벨, 컬러바눈금, 단위, land마스크)
    ROWS = [(atm, r'ATM$_\mathrm{abs}$', 'twilight_shifted',
             np.arange(-4, 4.01, 0.5), np.arange(-4, 4.01, 2), '[W m$^{-2}$]', False),
            (tas, r'T$_\mathrm{2m}$', 'RdBu_r',
             np.arange(-0.5, 0.501, 0.05), np.arange(-0.5, 0.501, 0.25), '[K]', True)]
    PANEL = [['a', 'b'], ['c', 'd']]

    fig, axs = plt.subplots(2, 2, figsize=(11, 6.0),
                            subplot_kw={'projection': PR},
                            gridspec_kw={'hspace': 0.14, 'wspace': 0.06})
    for ri, (src, rlab, cmap, levels, cbticks, unit, maskland) in enumerate(ROWS):
        cm = plt.get_cmap(cmap)
        norm = BoundaryNorm(levels, ncolors=cm.N, extend='both')
        for ci, (a, b, ctitle) in enumerate(COLS):
            ax = axs[ri, ci]
            m, t = diff_stat(src[a], src[b])
            mm = np.where(land, m, np.nan) if maskland else m
            pc = ax.pcolormesh(glon, glat, mm, cmap=cm, norm=norm, shading='auto',
                               transform=PR)
            sig = (np.abs(t) > TC) & (~np.isnan(mm))
            ax.scatter(LON[sig], LAT[sig], s=1.4, c='k', alpha=.6,
                       transform=PR, linewidths=0)
            ax.coastlines(lw=.65)
            ax.plot([EA['lo0'], EA['lo1'], EA['lo1'], EA['lo0'], EA['lo0']],
                    [EA['la0'], EA['la0'], EA['la1'], EA['la1'], EA['la0']],
                    color='k', lw=1.1, transform=PR)
            ax.set_extent([WIN['lo0'], WIN['lo1'], WIN['la0'], WIN['la1']], crs=PR)
            # 위경도 tick (gridline 없이). 라벨은 하단행·좌측열만.
            ax.set_xticks([60, 90, 120, 150], crs=PR)
            ax.set_yticks([20, 40, 60], crs=PR)
            ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            ax.tick_params(labelsize=9, length=3)
            ax.tick_params(labelbottom=(ri == 1), labelleft=(ci == 0))
            ax.text(.0, 1.02, PANEL[ri][ci], transform=ax.transAxes, fontsize=13,
                    fontweight='bold', va='bottom', ha='left')
            if ri == 0:
                ax.set_title(ctitle, fontsize=14, fontweight='bold', pad=6)
            if ci == 0:
                ax.text(-.16, .5, rlab, transform=ax.transAxes, rotation=90,
                        va='center', ha='center', fontsize=13, fontweight='bold')
        cb = fig.colorbar(pc, ax=axs[ri, :].tolist(), extend='both', ticks=cbticks,
                          fraction=0.030, aspect=18, shrink=0.90, pad=.02)
        cb.ax.tick_params(labelsize=9)
        cb.ax.set_title(unit, size=9, pad=5)      # 단위만 컬러바 위에

    fig.savefig(f'{HERE}/fig_chain_map.png', dpi=150, bbox_inches='tight')
    print('fig_chain_map.png 저장')


if __name__ == '__main__':
    main()
