#!/usr/bin/env python
"""compute_2m_q_from_d2m_sp.py (2026-09-04) — ERA5 d2m → q2m, p = ERA5 surface pressure(sp).

원본 compound/prepro/compute_2m_q_from_d2m.py 와 같은 Bolton e_s(Td) 식, p 만 1013.25 hPa 고정 → sp(같은 달·격자).
    Td_C = d2m - 273.15
    e    = 6.112 * exp(17.67 * Td_C / (Td_C + 243.5))      # hPa
    q    = 0.622 * e / (sp/100 - 0.378 * e)                 # kg/kg
입력 : /geodata3/ERA5/monthly/2m_dewpoint_temperature/YYYY.nc (d2m, K)
       /geodata3/ERA5/monthly/surface_pressure/YYYY.nc         (sp, Pa)
출력 : /geodata3/ginseng15/compound/monthly/q2m_sp/YYYY.nc     (q2m, kg/kg) — 원본 출력과 같은 형식, 새 디렉터리
skip-if-exists, 원본·캐시는 읽기만.
"""
import os
import sys
import time

import numpy as np
import xarray as xr

SRC_D2M = '/geodata3/ERA5/monthly/2m_dewpoint_temperature'
SRC_SP = '/geodata3/ERA5/monthly/surface_pressure'
OUT_DIR = '/geodata3/ginseng15/compound/monthly/q2m_sp'
YEAR_START, YEAR_END = 1980, 2023


def bolton_q_from_td(td_k, p_hpa):
    td_c = td_k - 273.15
    e = 6.112 * np.exp(17.67 * td_c / (td_c + 243.5))
    return 0.622 * e / (p_hpa - 0.378 * e)


def process_year(yr):
    out_path = os.path.join(OUT_DIR, f'{yr}.nc')
    if os.path.exists(out_path):
        return f'SKIP (exists): {out_path}'
    d_path, p_path = os.path.join(SRC_D2M, f'{yr}.nc'), os.path.join(SRC_SP, f'{yr}.nc')
    dt, ps = xr.open_dataset(d_path), xr.open_dataset(p_path)
    d2m, sp = dt['d2m'], ps['sp']
    assert sp.attrs.get('units') == 'Pa' and d2m.shape == sp.shape, (sp.attrs.get('units'), d2m.shape, sp.shape)
    assert np.allclose(d2m['latitude'], sp['latitude']) and np.allclose(d2m['longitude'], sp['longitude'])
    assert np.array_equal(d2m['valid_time'].values, sp['valid_time'].values), 'valid_time mismatch'
    q_vals = bolton_q_from_td(d2m.values.astype(np.float64), sp.values.astype(np.float64) / 100.0)
    q = xr.DataArray(q_vals.astype(np.float32), coords=d2m.coords, dims=d2m.dims, name='q2m',
                     attrs={'long_name': '2m specific humidity (Bolton 1980 from d2m, p=ERA5 sp)',
                            'units': 'kg kg-1',
                            'formula': ('q = 0.622 * e / (sp_hPa - 0.378 * e); '
                                        'e = 6.112 * exp(17.67 * Td_C / (Td_C + 243.5)); Td_C = d2m - 273.15'),
                            'reference': 'Bolton 1980, MWR, 108, 1046-1053'})
    ds_out = q.to_dataset()
    ds_out.attrs.update({'source_d2m': d_path, 'source_sp': p_path,
                         'generated_by': 'ANALYSIS/wrapup/subtasks/q2m_sp/compute_2m_q_from_d2m_sp.py',
                         'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                         'surface_pressure': 'ERA5 monthly sp (same month, same grid)'})
    ds_out.to_netcdf(out_path, encoding={'q2m': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
    dt.close(); ps.close()
    return (f'OK {yr}: q2m min={np.nanmin(q_vals):.5f}, max={np.nanmax(q_vals):.5f}, '
            f'mean={np.nanmean(q_vals):.5f} kg/kg')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'[compute_2m_q_sp] output dir: {OUT_DIR}')
    for yr in range(YEAR_START, YEAR_END + 1):
        try:
            msg = process_year(yr)
        except Exception as e:  # noqa: BLE001
            msg = f'FAIL {yr}: {e!r}'
        print(msg); sys.stdout.flush()


if __name__ == '__main__':
    main()
