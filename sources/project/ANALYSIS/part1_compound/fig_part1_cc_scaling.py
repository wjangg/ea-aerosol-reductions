#!/usr/bin/env python
"""Plot the RAMIP humidity-trend decomposition and its constant-RH reference."""
from __future__ import annotations

import os
import sys

import numpy as np
import netCDF4 as nc
import xarray as xr
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stagem_common as sc
import extract_ramip_stagem as e4

sc.rcparams(plt)
JJA = '/geodata3/ginseng15/compound/jja'
LV, RV = 2.5e6, 461.5
W1, W2 = (1999, 2011), (2011, 2023)
IW = e4.IW
YRS = np.arange(2035, 2050)
RED = 'crimson'


def alpha(TK):
    """CC 기울기 dln(es)/dT [%/K]."""
    return LV / (RV * TK ** 2) * 100.0


def decomp(bT, bQ, bR, Tb, Qb, Rb, w):
    """격자별 trend 분해 → q̄-가중 박스 집계 [% yr⁻¹] + β_T[K yr⁻¹]."""
    tot = bQ / Qb * 100.0
    th = alpha(Tb) * bT
    rh = bR / Rb * 100.0
    res = tot - th - rh
    wq = w * Qb
    box = lambda x: float(np.nansum(wq * x) / np.nansum(wq))
    return dict(tot=box(tot), th=box(th), rh=box(rh), res=box(res),
                dT=float(np.nansum(w * bT) / np.nansum(w)),
                a=alpha(float(np.nansum(w * Tb) / np.nansum(w))))


# ---------- ERA5 (0.25°, land-only, 시기별 trend) ----------
def era5_field(var):
    with nc.Dataset(f'{JJA}/{var}_jja_1980-2023.nc') as d:
        yy = np.asarray(d['year'][:], int)
        la = np.asarray(d['latitude'][:], float)
        lo = np.asarray(d['longitude'][:], float)
        iy = (la >= 20) & (la <= 53)
        ix = (lo >= 95) & (lo <= 133)
        a = np.asarray(d[var][:, iy, :][:, :, ix], np.float64)
    return yy, a, la[iy], lo[ix], iy, ix


def era5_decomp(win):
    yy, Tf, la_e, lo_e, iy, ix = era5_field('t2m')
    _, Qf, _, _, _, _ = era5_field('q2m')
    _, Rf, _, _, _, _ = era5_field('rh2m')
    lsm = xr.open_dataset('/metdata3/ginseng15/ERA5.landseamask.nc')['lsm']
    land = np.asarray(lsm.squeeze().values, np.float64)[np.ix_(iy, ix)] > 0.5
    w = np.cos(np.deg2rad(la_e))[:, None] * np.ones(len(lo_e))
    w = np.where(land, w, 0.0)
    k = (yy >= win[0]) & (yy <= win[1])
    yk = yy[k].astype(float)
    bT, _ = sc.ols_beta(yk, Tf[k])
    bQ, _ = sc.ols_beta(yk, Qf[k])
    bR, _ = sc.ols_beta(yk, Rf[k])
    return decomp(bT, bQ, bR, Tf[k].mean(0), Qf[k].mean(0), Rf[k].mean(0), w)


# ---------- RAMIP (2°, forced trend, 모델별) ----------
def forced_trend_and_base(md, var):
    out = {}
    for exp in e4.EXPS:
        with nc.Dataset(e4.cache_path(md, exp, 'ensmean', var)) as d:
            a = np.asarray(d[var][IW], np.float64)     # (15, 3, lat, lon)
            out[exp] = np.nanmean(a, axis=1)           # (15, lat, lon)
            la, lo = d['lat'][:], d['lon'][:]
    f = out['ssp370-eas126aer'] - out['ssp370']
    b, _ = sc.ols_beta(YRS, f)
    base = np.nanmean(out['ssp370'], axis=0)
    return b, base, la, lo


def main():
    E1 = era5_decomp(W1)
    E2 = era5_decomp(W2)
    for tag, E in (('P1', E1), ('P2', E2)):
        print(f"[ERA5 {tag}] bT={E['dT']:+.4f} K/yr tot={E['tot']:+.3f} %/yr "
              f"(CC x{E['tot']/(E['a']*E['dT']):+.2f}) th={E['th']:+.3f} "
              f"rh={E['rh']:+.3f} res={E['res']:+.3f}")

    lat2, lon2 = e4.LAT2, e4.LON2
    land2 = sc.land_mask_2deg(lat2, lon2)
    iy2 = (lat2 >= 20) & (lat2 <= 53)
    ix2 = (lon2 >= 95) & (lon2 <= 133)
    w2 = np.cos(np.deg2rad(lat2[iy2]))[:, None] * np.ones(int(ix2.sum()))
    w2 = np.where(land2[np.ix_(iy2, ix2)], w2, 0.0)

    def sub(f, la, lo):
        return e4.regrid2(f, la, lo)[np.ix_(iy2, ix2)]

    models = []
    for md in e4.MODELS:
        try:
            bT, Tb, la, lo = forced_trend_and_base(md, 'tas')
            bQ, Qb, _, _ = forced_trend_and_base(md, 'q2m_derived')
            bR, Rb, _, _ = forced_trend_and_base(md, 'hurs')
            d = decomp(sub(bT, la, lo), sub(bQ, la, lo), sub(bR, la, lo),
                       sub(Tb, la, lo), sub(Qb, la, lo), sub(Rb, la, lo), w2)
            d['md'] = md
            models.append(d)
            print(f"[{md:17s}] bT={d['dT']:+.4f} tot={d['tot']:+.3f} "
                  f"th={d['th']:+.3f} rh={d['rh']:+.3f} res={d['res']:+.3f}")
        except Exception as ex:
            print(f'[skip] {md}: {ex}')

    MMM = {k: float(np.mean([m[k] for m in models]))
           for k in ('tot', 'th', 'rh', 'res', 'dT', 'a')}
    nrh = sum(m['rh'] < 0 for m in models)
    print(f"[RAMIP MMM] bT={MMM['dT']:+.4f} K/yr tot={MMM['tot']:+.3f} %/yr "
          f"(CC x{MMM['tot']/(MMM['a']*MMM['dT']):+.2f}) th={MMM['th']:+.3f} "
          f"rh={MMM['rh']:+.3f} res={MMM['res']:+.3f} (RH down {nrh}/9)")
    lr = stats.linregress([m['dT'] for m in models],
                          [m['tot'] for m in models])
    print(f"[cross-model reg] slope={lr.slope:.2f} %/K (CC {MMM['a']:.1f}) "
          f"r={lr.rvalue:.2f} p={lr.pvalue:.3f} n=9")

    # ---------- figure ----------
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(8.8, 3.7),
        gridspec_kw=dict(width_ratios=[1.25, 1.05], wspace=0.30,
                         left=0.075, right=0.985, top=0.88, bottom=0.14))

    xs = [m['dT'] for m in models] + [0.0]
    tt = np.linspace(min(xs) - 0.004, max(xs) + 0.005, 50)
    axA.plot(tt, MMM['a'] * tt, 'k--', lw=1.4,
             label=f"constant-RH (CC, {MMM['a']:.1f}% K$^{{-1}}$)")
    axA.axhline(0, color='k', lw=0.6)
    axA.axvline(0, color='k', lw=0.6)
    axA.scatter([m['dT'] for m in models], [m['tot'] for m in models], s=32,
                c='k', label='RAMIP models', zorder=3)
    axA.scatter([MMM['dT']], [MMM['tot']], s=60, fc='none', ec='k',
                marker='D', lw=1.4, label='RAMIP MMM', zorder=4)
    axA.set_xlabel(r'$\beta_{\mathrm{T2m}}$ [K yr$^{-1}$]', fontsize=10)
    axA.set_ylabel(r'$\beta_{\mathrm{q2m}}/\overline{q}_{2m}$ [% yr$^{-1}$]',
                   fontsize=10)
    axA.set_title('Clausius–Clapeyron scaling', fontsize=12,
                  fontweight='bold', pad=6)
    axA.legend(loc='upper left', bbox_to_anchor=(0.02, 1.02), frameon=False,
               prop=dict(size=7.5, style='italic'))

    keys = ['tot', 'th', 'rh', 'res']
    lab = [r'$\Delta$q/q', r'$\alpha\Delta$T', r'$\Delta$RH/RH', 'Residual']
    x = np.arange(4)
    axB.bar(x, [MMM[k] for k in keys], width=0.5, color='k',
            edgecolor='k', linewidth=0.8, zorder=2)
    spr = [float(np.std([m[k] for m in models])) for k in keys]
    axB.errorbar(x, [MMM[k] for k in keys], yerr=spr, fmt='none',
                 ecolor='0.5', elinewidth=1.8, capsize=5, capthick=1.8,
                 zorder=4)
    axB.axhline(0, color='k', lw=0.9)
    axB.set_xticks(x, lab, fontsize=9.5)
    axB.set_ylabel(r'[% yr$^{-1}$]', fontsize=10)
    axB.set_title(r'$\Delta$q/q decomposition', fontsize=12,
                  fontweight='bold', pad=6)
    ylo, yhi = axB.get_ylim()
    rng = yhi - ylo
    for i, k in enumerate(keys):
        v = np.array([m[k] for m in models])
        agree = int((np.sign(v) == np.sign(MMM[k])).sum())
        p = stats.ttest_1samp(v, 0.0).pvalue
        axB.text(i, MMM[k] + spr[i] + 0.035 * rng, f'{agree}/9',
                 ha='center', fontsize=8.5, color='0.35')
        if p < 0.05:
            axB.text(i, min(MMM[k] - spr[i], 0.0) - 0.09 * rng, '*',
                     ha='center', va='center', fontsize=15,
                     fontweight='bold')
    axB.set_ylim(ylo - 0.14 * rng, yhi + 0.10 * rng)

    for ax, letter in ((axA, 'a'), (axB, 'b')):
        ax.tick_params(labelsize=10, length=3)
        ax.spines[['top', 'right']].set_visible(False)
        ax.text(-0.16, 1.02, letter, transform=ax.transAxes, fontsize=13,
                fontweight='bold', va='bottom', ha='left')

    out = os.path.join(HERE, 'fig_part1_cc_scaling.png')
    fig.savefig(out, dpi=sc.DPI, bbox_inches='tight')
    print(f'[saved] {out}')

    rows = [
        dict(metric='EAland_cc_trend_era5P1', dataset='ERA5', state='P1 trend',
             value=f"bT{E1['dT']:+.4f} dq/q{E1['tot']:+.3f}",
             unit='K/yr, %/yr',
             note=f"th {E1['th']:+.3f} rh {E1['rh']:+.3f} res {E1['res']:+.3f}"),
        dict(metric='EAland_cc_trend_era5P2', dataset='ERA5', state='P2 trend',
             value=f"bT{E2['dT']:+.4f} dq/q{E2['tot']:+.3f}",
             unit='K/yr, %/yr',
             note=f"th {E2['th']:+.3f} rh {E2['rh']:+.3f} res {E2['res']:+.3f}"
                  f" (CC x{E2['tot']/(E2['a']*E2['dT']):.2f})"),
        dict(metric='EAland_cc_trend_ramip', dataset='RAMIP_MMM',
             state='forced trend',
             value=f"bT{MMM['dT']:+.4f} dq/q{MMM['tot']:+.3f}",
             unit='K/yr, %/yr',
             note=f"th {MMM['th']:+.3f} rh {MMM['rh']:+.3f} (down {nrh}/9) "
                  f"res {MMM['res']:+.3f}"),
    ]
    print('[metrics] ->', sc.update_metrics(rows))


if __name__ == '__main__':
    main()
