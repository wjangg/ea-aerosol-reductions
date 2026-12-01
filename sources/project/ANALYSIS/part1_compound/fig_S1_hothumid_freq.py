#!/usr/bin/env python
"""fig_S1_hothumid_freq.py — Supplementary S1: EA-box JJA compound-condition
frequency time series (4 quadrants), ported from compound step_A6.

Format changes vs source:
  - panel tags "(a) Cool-Humid" -> bold letter "a" (top-left) + centered title
  - panel-b (Hot-Humid) T*/CI legend removed (moves to the LaTeX caption)
  - Nimbus Sans, consistent tick sizes
Data loaders are imported from step_A6 (no re-derivation).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.default': 'regular'})

COMPOUND = '/home/ginseng15/task2/script-01/compound'
for p in (COMPOUND, os.path.join(COMPOUND, 'analysis')):
    if p not in sys.path:
        sys.path.insert(0, p)
import step_A6_compound_freq_ea_timeseries as a6           # noqa: E402
from scipy import stats                                    # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stagem_common as sc                                 # noqa: E402

OUT = '/home/ginseng15/GRIMs_fixedSST/ANALYSIS/part1_compound/fig_S1_hothumid_freq.png'

# (row, col, letter, quadrant name)
LAYOUT = {'coldwet': (0, 0, 'a', 'Cool-Humid'),
          'warmwet': (0, 1, 'b', 'Hot-Humid'),
          'colddry': (1, 0, 'c', 'Cool-Dry'),
          'warmdry': (1, 1, 'd', 'Hot-Dry')}

series, lsm = {}, None
for key, label, color in a6.COMPOUND_TYPES:
    yrs, arr, lat, lon = a6.load_freq(key)
    if lsm is None:
        lsm = a6.load_land_mask(lat, lon)
    series[key] = (yrs, a6.cos_lat_box_mean(arr, lat, lon, mask=lsm))

fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), sharex=True, sharey=True)
fig.subplots_adjust(hspace=0.34, wspace=0.16)

GRY, INK = '#9AA0A6', '#222222'


def beta(yy, ss, win):
    k = (yy >= win[0]) & (yy <= win[1])
    r = stats.linregress(yy[k], ss[k])
    return r.slope * 10.0, r.pvalue          # per decade


def star(p):
    return '*' if p < 0.05 else ''


def fmt(v):
    return f'{v:+.3f}'.replace('-', '\u2212')


for key, (r, c, letter, name) in LAYOUT.items():
    yrs, ts = series[key]
    yrs = np.asarray(yrs, float); ts = np.asarray(ts, float)
    ax = axes[r, c]
    b1, p1 = beta(yrs, ts, sc.P1)
    b2, p2 = beta(yrs, ts, sc.P2)
    ax.plot(yrs, ts, 'o-', color=INK, lw=1.0, ms=4, zorder=3)
    for (w0, w1), ls, co, lw in ((sc.P1, '--', GRY, 1.6), (sc.P2, '-', INK, 2.0)):
        kk = (yrs >= w0) & (yrs <= w1)
        ax.plot([w0, w1], np.polyval(np.polyfit(yrs[kk], ts[kk], 1), [w0, w1]),
                ls=ls, color=co, lw=lw, zorder=4)
    print(f'{name:11s} beta(P1)={b1:+.3f}{star(p1)} (p={p1:.3f})  '
          f'beta(P2)={b2:+.3f}{star(p2)} (p={p2:.3f})  [dec^-1]')
    ax.set_xlim(1980, 2023)
    ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='bottom', ha='left')
    ax.set_title(f'{name}\n$\\beta$ {fmt(b1)}{star(p1)} $\\rightarrow$ '
                 f'{fmt(b2)}{star(p2)} dec$^{{-1}}$',
                 fontsize=11, fontweight='bold', pad=5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=10)
    if key == 'coldwet':
        ax.legend([plt.Line2D([], [], color=GRY, ls='--', lw=1.6),
                   plt.Line2D([], [], color=INK, ls='-', lw=2.0)],
                  [f'{sc.P1[0]}\u2013{sc.P1[1]} fit', f'{sc.P2[0]}\u2013{sc.P2[1]} fit'],
                  prop={'style': 'italic', 'size': 7.5}, frameon=False,
                  loc='upper left', handlelength=1.8)

for r in (0, 1):
    axes[r, 0].set_ylabel('Frequency (months / JJA)', fontsize=11)

fig.savefig(OUT, dpi=300, bbox_inches='tight')
plt.close(fig)
print('saved ->', OUT)
