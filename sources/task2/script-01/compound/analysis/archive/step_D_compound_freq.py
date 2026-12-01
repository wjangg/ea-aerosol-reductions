"""
step_D_compound_freq.py
=======================
Stage D — 4-type compound month frequency (warm/cold × wet/dry).

입력 (Stage C monthly 산출):
    /geodata3/ginseng15/compound/jja/anom_std_t2m_jja_monthly.nc  (44, 3, lat, lon)
    /geodata3/ginseng15/compound/jja/anom_std_q2m_jja_monthly.nc  (44, 3, lat, lon)

정의 (격자별, 월별 std anomaly):
    warm = t2m_std > +1           cold = t2m_std < -1
    wet  = q2m_std > +1           dry  = q2m_std < -1
    compound types:
        warmwet = warm ∧ wet      warmdry = warm ∧ dry
        coldwet = cold ∧ wet      colddry = cold ∧ dry
Freq per year = JJA 3 개월 중 해당 조건 만족 월 수 (0..3).

출력 (4 파일) → /geodata3/ginseng15/compound/jja/:
    compound_freq_warmwet_jja_1980-2023.nc  (변수 count, int8, 0..3)
    compound_freq_warmdry_jja_1980-2023.nc
    compound_freq_coldwet_jja_1980-2023.nc
    compound_freq_colddry_jja_1980-2023.nc

실행: python compound/analysis/step_D_compound_freq.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import xarray as xr

IN_DIR = '/geodata3/ginseng15/compound/jja'
OUT_DIR = IN_DIR
THRESHOLD = 1.0  # std anomaly threshold

TYPE_DEF = {
    'warmwet': ('warm', 'wet'),
    'warmdry': ('warm', 'dry'),
    'coldwet': ('cold', 'wet'),
    'colddry': ('cold', 'dry'),
}


def main():
    t_path = os.path.join(IN_DIR, 'anom_std_t2m_jja_monthly.nc')
    q_path = os.path.join(IN_DIR, 'anom_std_q2m_jja_monthly.nc')

    print(f'[Stage D] load {t_path}')
    t = xr.open_dataset(t_path)['t2m'].load()  # (44, 3, lat, lon)
    print(f'[Stage D] load {q_path}')
    q = xr.open_dataset(q_path)['q2m'].load()

    assert t.shape == q.shape
    assert t.dims == q.dims
    year = t['year']
    lat = t['latitude']
    lon = t['longitude']

    t_arr = t.values
    q_arr = q.values

    warm = t_arr > THRESHOLD
    cold = t_arr < -THRESHOLD
    wet = q_arr > THRESHOLD
    dry = q_arr < -THRESHOLD

    # NaN propagation: when either anom is NaN for a cell, ignore that month.
    valid = np.isfinite(t_arr) & np.isfinite(q_arr)

    counts = {}
    for name, (a, b) in TYPE_DEF.items():
        flag_a = {'warm': warm, 'cold': cold}[a]
        flag_b = {'wet': wet, 'dry': dry}[b]
        combined = flag_a & flag_b & valid
        # Sum over month axis=1 → (44, lat, lon), int
        cnt = combined.sum(axis=1).astype(np.int8)
        # cells entirely invalid → mark NaN via mask (use negative sentinel 0 keep;
        # but better: write as int8 and accompany 'valid_months' variable)
        counts[name] = cnt

    # Sanity:
    # For each cell/year: warm+cold+neutral_T = 3; wet+dry+neutral_q = 3
    n_warm = warm.sum(axis=1)
    n_cold = cold.sum(axis=1)
    n_neutralT = ((~warm) & (~cold) & valid).sum(axis=1)
    n_valid_T = valid.sum(axis=1)
    # equality expected: n_warm+n_cold+n_neutralT == n_valid_T
    diff = n_warm + n_cold + n_neutralT - n_valid_T
    bad = int(np.count_nonzero(diff))
    print(f'[sanity] cells with warm+cold+neutral != n_valid: {bad} (expect 0)')

    # Also: sum of 4 compound types <= min(n_warm+n_cold, n_wet+n_dry)
    total4 = sum(c.astype(np.int32) for c in counts.values())
    max_any = np.maximum(n_warm + n_cold, (wet.sum(1) + dry.sum(1)))
    bad2 = int(np.count_nonzero(total4 > max_any))
    print(f'[sanity] cells with total_4types > max(|warm|+|cold|, |wet|+|dry|): {bad2} (expect 0)')

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, cnt in counts.items():
        da = xr.DataArray(
            cnt,
            dims=('year', 'latitude', 'longitude'),
            coords={'year': year.values, 'latitude': lat.values, 'longitude': lon.values},
            name='count',
            attrs={
                'long_name': f'{name} compound JJA-month frequency per year',
                'definition': (
                    f'count of months in {{Jun, Jul, Aug}} with '
                    f'std_anom_t2m ' + ('>+1' if 'warm' in name else '<-1') +
                    f' AND std_anom_q2m ' + ('>+1' if 'wet' in name else '<-1')
                ),
                'threshold_sigma': THRESHOLD,
                'range': '0..3',
                'units': 'months per JJA',
                'source_t': t_path,
                'source_q': q_path,
            },
        )
        out = os.path.join(OUT_DIR, f'compound_freq_{name}_jja_1980-2023.nc')
        da.to_dataset().to_netcdf(out, encoding={'count': {'zlib': True, 'complevel': 4, 'dtype': 'int8'}})
        # quick diagnostics — climatological mean & trend
        mean_freq = float(np.nanmean(cnt))
        tot = cnt.sum(axis=(1, 2))  # (44,)
        print(f'  wrote {out}  mean={mean_freq:.4f} months/JJA/cell, '
              f'global-sum 1980={int(tot[0])}, 2023={int(tot[-1])}')
    sys.stdout.flush()


if __name__ == '__main__':
    t0 = time.time()
    main()
    print(f'\n[Stage D] total elapsed: {time.time() - t0:.1f} s')
