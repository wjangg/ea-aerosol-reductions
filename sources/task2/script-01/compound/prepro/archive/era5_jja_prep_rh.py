"""
era5_jja_prep_rh.py
===================
Round 5 작업 5-2 — ERA5 rh2m monthly → JJA 집계.

Round 1 era5_jja_prep.py 의 RH 전용 버전.

입력 : /geodata3/ginseng15/compound/monthly/2m_relative_humidity/YYYY.nc (1980–2023)
출력 : /geodata3/ginseng15/compound/jja/rh2m_jja_1980-2023.nc         (44, 721, 1440)
        /geodata3/ginseng15/compound/jja/rh2m_jja_monthly_1980-2023.nc (44, 3, 721, 1440)

실행 : python compound/prepro/era5_jja_prep_rh.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import xarray as xr

YEAR_START, YEAR_END = 1980, 2023
SRC = '/geodata3/ginseng15/compound/monthly/2m_relative_humidity'
OUT_DIR = '/geodata3/ginseng15/compound/jja'
VAR = 'rh2m'


def load_var_years(years):
    paths = [os.path.join(SRC, f'{y}.nc') for y in years]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'Missing: {missing[:3]}')
    ds = xr.open_mfdataset(paths, combine='nested', concat_dim='valid_time')
    da = ds[VAR].sortby('valid_time')
    return da


def jja_aggregate(da):
    t = da['valid_time'].values
    years = np.array([np.datetime64(str(x), 'Y').astype(int) + 1970 for x in t], dtype=np.int32)
    months = np.array([int(str(np.datetime64(str(x), 'M'))[-2:]) for x in t], dtype=np.int32)

    jja_mask = np.isin(months, [6, 7, 8])
    da_j = da.isel(valid_time=jja_mask)
    yrs_j = years[jja_mask]
    mns_j = months[jja_mask]

    unique_years = np.arange(YEAR_START, YEAR_END + 1)
    nyr = len(unique_years)
    lat = da['latitude'].values
    lon = da['longitude'].values
    arr_monthly = np.full((nyr, 3, len(lat), len(lon)), np.nan, dtype=np.float32)
    arr_annual = np.full((nyr, len(lat), len(lon)), np.nan, dtype=np.float32)

    values = da_j.values  # ~1.7 GB float32 — fits
    for iy, yr in enumerate(unique_years):
        sel = yrs_j == yr
        if sel.sum() != 3:
            continue
        sub = values[sel]
        mo_sub = mns_j[sel]
        order = np.argsort(mo_sub)
        sub = sub[order]
        mo_sub = mo_sub[order]
        assert np.array_equal(mo_sub, [6, 7, 8])
        arr_monthly[iy] = sub
        arr_annual[iy] = np.mean(sub, axis=0)

    da_monthly = xr.DataArray(
        arr_monthly,
        dims=('year', 'month', 'latitude', 'longitude'),
        coords={
            'year': unique_years,
            'month': np.array([6, 7, 8], dtype=np.int32),
            'latitude': lat,
            'longitude': lon,
        },
        name=VAR,
        attrs={**da.attrs, 'units': '1',
               'long_name': '2m relative humidity — JJA monthly',
               'temporal_aggregation': 'monthly JJA'},
    )
    da_annual = xr.DataArray(
        arr_annual,
        dims=('year', 'latitude', 'longitude'),
        coords={'year': unique_years, 'latitude': lat, 'longitude': lon},
        name=VAR,
        attrs={**da.attrs, 'units': '1',
               'long_name': '2m relative humidity — JJA annual mean',
               'temporal_aggregation': 'JJA arithmetic mean'},
    )
    return da_monthly, da_annual


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'[era5_jja_prep_rh] output dir: {OUT_DIR}')
    t0 = time.time()
    years = list(range(YEAR_START, YEAR_END + 1))
    da = load_var_years(years)
    da_monthly, da_annual = jja_aggregate(da)

    out_annual = os.path.join(OUT_DIR, f'{VAR}_jja_{YEAR_START}-{YEAR_END}.nc')
    out_monthly = os.path.join(OUT_DIR, f'{VAR}_jja_monthly_{YEAR_START}-{YEAR_END}.nc')
    enc = {VAR: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    da_annual.to_dataset().to_netcdf(out_annual, encoding=enc)
    da_monthly.to_dataset().to_netcdf(out_monthly, encoding=enc)
    print(f'  annual  → {out_annual} shape={da_annual.shape}')
    print(f'  monthly → {out_monthly} shape={da_monthly.shape}')
    print(f'  elapsed {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
