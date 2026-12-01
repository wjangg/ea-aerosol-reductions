"""
compute_rh2m_from_t2m_d2m.py
============================
ERA5 monthly t2m + d2m → 2m relative humidity (RH).

공식 (Bolton 1980, MWR 108):
    T_C     = t2m - 273.15
    Td_C    = d2m - 273.15
    e_sat   = 6.112 * exp(17.67 * T_C  / (T_C  + 243.5))   # saturation at t2m (hPa)
    e       = 6.112 * exp(17.67 * Td_C / (Td_C + 243.5))   # actual at d2m (hPa)
    rh2m    = e / e_sat     # dimensionless (surface pressure 분자·분모 약분)

입력 : /geodata3/ERA5/monthly/{t2m,2m_dewpoint_temperature}/YYYY.nc (1980–2023)
출력 : /geodata3/ginseng15/compound/monthly/2m_relative_humidity/YYYY.nc
변수명: rh2m (dimensionless, typically 0..1, 수치오차로 1.05 까지 허용)

Round 5 methodology overhaul: q 기반 "wet-dry" 가 Clausius-Clapeyron 온난화
trend 와 결합되어 artifact 유발. RH 로 재정의 시 trend-효과 대부분 상쇄.

실행 : python compound/prepro/compute_rh2m_from_t2m_d2m.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import xarray as xr

SRC_T2M = '/geodata3/ERA5/monthly/t2m'
SRC_D2M = '/geodata3/ERA5/monthly/2m_dewpoint_temperature'
OUT_DIR = '/geodata3/ginseng15/compound/monthly/2m_relative_humidity'
YEAR_START, YEAR_END = 1980, 2023


def bolton_rh_from_t_td(t2m_k: np.ndarray, d2m_k: np.ndarray) -> np.ndarray:
    """RH from t2m (K) + d2m (K) via Bolton 1980 e/e_sat ratio."""
    t_c = t2m_k - 273.15
    td_c = d2m_k - 273.15
    e_sat = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))
    e_act = 6.112 * np.exp(17.67 * td_c / (td_c + 243.5))
    return e_act / e_sat


def process_year(yr: int) -> str:
    out_path = os.path.join(OUT_DIR, f'{yr}.nc')
    if os.path.exists(out_path):
        return f'SKIP (exists): {out_path}'

    t_path = os.path.join(SRC_T2M, f'{yr}.nc')
    d_path = os.path.join(SRC_D2M, f'{yr}.nc')
    if not (os.path.exists(t_path) and os.path.exists(d_path)):
        return f'MISSING input: {t_path} or {d_path}'

    dt = xr.open_dataset(t_path)
    dd = xr.open_dataset(d_path)
    t2m = dt['t2m'].values.astype(np.float64)
    d2m = dd['d2m'].values.astype(np.float64)

    rh = bolton_rh_from_t_td(t2m, d2m)
    da = xr.DataArray(
        rh.astype(np.float32),
        coords=dt['t2m'].coords,
        dims=dt['t2m'].dims,
        name='rh2m',
        attrs={
            'long_name': '2m relative humidity (Bolton 1980 from t2m + d2m)',
            'units': '1',
            'formula': (
                'rh2m = e/e_sat where '
                'e     = 6.112*exp(17.67*(d2m-273.15)/((d2m-273.15)+243.5)); '
                'e_sat = 6.112*exp(17.67*(t2m-273.15)/((t2m-273.15)+243.5))'
            ),
            'reference': 'Bolton 1980, MWR, 108, 1046-1053',
            'valid_range': '[0, 1.05] (>1 indicates numerical supersaturation)',
        },
    )
    ds_out = da.to_dataset()
    ds_out.attrs.update({
        'source_t2m': t_path,
        'source_d2m': d_path,
        'generated_by': 'compound/prepro/compute_rh2m_from_t2m_d2m.py',
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'note': (
            'RH derived from ERA5 2m temperature & dewpoint via Bolton 1980 '
            'e/e_sat ratio. Surface pressure cancels in the ratio — no pressure '
            'approximation needed.'
        ),
    })

    os.makedirs(OUT_DIR, exist_ok=True)
    enc = {'rh2m': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    ds_out.to_netcdf(out_path, encoding=enc)
    dt.close(); dd.close()

    over = float(np.sum(rh > 1.05) / rh.size)
    return (
        f'OK {yr}: rh2m min={float(np.nanmin(rh)):.4f}, '
        f'max={float(np.nanmax(rh)):.4f}, '
        f'mean={float(np.nanmean(rh)):.4f}, '
        f'frac>1.05={over:.4f}'
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'[compute_rh2m] output dir: {OUT_DIR}')
    for yr in range(YEAR_START, YEAR_END + 1):
        try:
            msg = process_year(yr)
        except Exception as e:  # noqa: BLE001
            msg = f'FAIL {yr}: {e!r}'
        print(msg)
        sys.stdout.flush()


if __name__ == '__main__':
    main()
