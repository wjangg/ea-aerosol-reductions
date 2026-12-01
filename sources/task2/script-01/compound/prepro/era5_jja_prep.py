"""
era5_jja_prep.py
================
ERA5 monthly (1980–2023) → JJA (Jun/Jul/Aug) 집계.

처리 변수 (handoff §3 작업 5 ERA5 Tier 2 추가, 2026-04-30):
  - t2m  (2m temperature, K)
  - q2m  (2m specific humidity, Bolton-derived from d2m, kg/kg)
  - tcc  (total cloud cover, fraction 0-1) — Tier 2 M1 aerosol-cloud indirect
  - e    (evaporation, m water equiv, ECMWF accumulated unit; 음수 = 표면→대기)
         — Tier 2 M1 thermodynamic source / P-E water budget
  - sst  (sea surface temperature, K; land NaN) — Tier 3 Park 2025 marine pathway

산출 A — 연 JJA mean (year × lat × lon) : Stage C, E, F + Tier 2 분석 입력
  /geodata3/ginseng15/compound/jja/{t2m,q2m,tcc,e,sst}_jja_1980-2023.nc

산출 B — JJA 월별 (year × month∈{6,7,8} × lat × lon) : monthly std anomaly
  /geodata3/ginseng15/compound/jja/{t2m,q2m,tcc,e,sst}_jja_monthly_1980-2023.nc

Note: 산출 B는 handoff Task 2 의 표면적 scope 는 아니나, Stage C/D 에서
      월별 std anomaly 가 필요하다는 caveat (handoff 작업 4 참조) 를 수용.
      원 monthly 파일을 두 번 읽는 I/O 중복을 피하기 위해 함께 생성.

실행 : python compound/prepro/era5_jja_prep.py
       python compound/prepro/era5_jja_prep.py --var tcc       # 단일 변수
       python compound/prepro/era5_jja_prep.py --var t2m,q2m   # subset
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import xarray as xr

YEAR_START, YEAR_END = 1980, 2023
OUT_DIR = '/geodata3/ginseng15/compound/jja'

SRC = {
    't2m': '/geodata3/ERA5/monthly/t2m',
    'q2m': '/geodata3/ginseng15/compound/monthly/2m_specific_humidity',
    'tcc': '/geodata3/ERA5/monthly/total_cloud_cover',
    'e':   '/geodata3/ERA5/monthly/evaporation',
    'sst': '/geodata3/ERA5/monthly/sea_surface_temperature',
    # Stage Q.1 (round 5): WPSH quick-look 4 변수
    'geopotential': '/geodata3/ERA5/monthly/geopotential',
    'mslp':         '/geodata3/ERA5/monthly/mslp',
    'uwind':        '/geodata3/ERA5/monthly/uwind',
    'vwind':        '/geodata3/ERA5/monthly/vwind',
}
# ERA5 nc file 안 var name (key 와 다른 경우만)
NC_VAR_NAME = {
    'geopotential': 'z',
    'mslp':         'msl',
    'uwind':        'u',
    'vwind':        'v',
}
# 3D pressure_level 차원을 처리할 변수 (Stage Q.1 round 5)
# Stage Q figure 에 필요한 plev 만 subset 으로 저장 (RAM/disk 절약).
# 후속 Phase A 진입 시 list 확장 가능 — 그 때 force=True 로 재산출.
PLEV_3D_VARS = {'geopotential', 'uwind', 'vwind'}
PLEV_SUBSET_PA = {
    'geopotential': [50000.0],      # 500 hPa (zg500 → WPSH ridge)
    'uwind':        [85000.0],      # 850 hPa (low-level zonal wind)
    'vwind':        [85000.0],      # 850 hPa (low-level southerly)
}
UNITS = {
    't2m': 'K', 'q2m': 'kg kg-1',
    'tcc': '1', 'e': 'm of water equivalent', 'sst': 'K',
    'geopotential': 'm2 s-2', 'mslp': 'Pa',
    'uwind': 'm s-1', 'vwind': 'm s-1',
}
LONG_NAME = {
    't2m': '2m temperature (ERA5 monthly)',
    'q2m': '2m specific humidity (Bolton 1980 from d2m)',
    'tcc': 'Total cloud cover (ERA5 monthly)',
    'e':   'Evaporation (ERA5 monthly, ECMWF accumulated; negative = surface→atm)',
    'sst': 'Sea surface temperature (ERA5 monthly; land NaN)',
    'geopotential': 'Geopotential (ERA5 monthly, m2 s-2; divide by 9.80665 for zg in m)',
    'mslp':         'Mean sea level pressure (ERA5 monthly, Pa)',
    'uwind':        'Zonal wind on pressure levels (ERA5 monthly, m s-1)',
    'vwind':        'Meridional wind on pressure levels (ERA5 monthly, m s-1)',
}
DEFAULT_VARS = ('t2m', 'q2m', 'tcc', 'e', 'sst',
                'geopotential', 'mslp', 'uwind', 'vwind')


def load_var_years(var: str, years):
    paths = [os.path.join(SRC[var], f'{yr}.nc') for yr in years]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f'Missing files for {var}: {missing[:3]} ...')
    ds = xr.open_mfdataset(paths, combine='nested', concat_dim='valid_time')
    nc_var = NC_VAR_NAME.get(var, var)
    da = ds[nc_var]
    # ensure float32 output, sorted time
    da = da.sortby('valid_time')
    # rename 'pressure_level' → 'plev' for 3D variables (compound/ convention)
    if 'pressure_level' in da.dims:
        da = da.rename({'pressure_level': 'plev'})
    # ERA5 의 plev 단위가 hPa 인 경우 → Pa 로 변환 (RAMIP 와 동일 convention)
    if 'plev' in da.dims:
        plev_vals = da['plev'].values
        if np.nanmax(plev_vals) < 2000:    # < 2000 → hPa 단위로 추정
            da = da.assign_coords(plev=('plev', plev_vals * 100.0,
                                        {'units': 'Pa', 'long_name': 'Pressure level'}))
    # 3D 변수는 PLEV_SUBSET_PA 의 plev 만 subset 보존
    if var in PLEV_SUBSET_PA:
        target_pa = PLEV_SUBSET_PA[var]
        da = da.sel(plev=target_pa, method='nearest')
        # 길이 1 인 plev 도 dim 보존
        if 'plev' not in da.dims and 'plev' in da.coords:
            da = da.expand_dims('plev')
    return da


def jja_aggregate(da: xr.DataArray):
    """Return (da_jja_monthly, da_jja_annual).

    da: (valid_time, [plev,] lat, lon) monthly since YEAR_START-01 to YEAR_END-12.
        plev 차원은 3D 변수 (geopotential/uwind/vwind, PLEV_SUBSET_PA 적용 후) 만 존재.
    da_jja_monthly: (year, month(6,7,8), [plev,] lat, lon) — missing JJA filled NaN.
    da_jja_annual : (year, [plev,] lat, lon) — mean of 3 months; NaN if any missing.
    """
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
    has_plev = 'plev' in da.dims
    plev = da['plev'].values if has_plev else None

    spatial_shape = da.shape[1:]                       # (lat, lon) or (plev, lat, lon)
    shape_monthly = (nyr, 3) + spatial_shape
    arr_monthly = np.full(shape_monthly, np.nan, dtype=np.float32)
    shape_annual = (nyr,) + spatial_shape
    arr_annual = np.full(shape_annual, np.nan, dtype=np.float32)

    values = da_j.values  # JJA slabs only (subset 후 RAM-fit)
    for iy, yr in enumerate(unique_years):
        sel = yrs_j == yr
        if sel.sum() != 3:
            continue
        sub = values[sel]  # (3, [plev,] lat, lon)
        mo_sub = mns_j[sel]
        # reorder to [6,7,8]
        order = np.argsort(mo_sub)
        sub = sub[order]
        mo_sub = mo_sub[order]
        assert np.array_equal(mo_sub, [6, 7, 8])
        arr_monthly[iy] = sub
        arr_annual[iy] = np.mean(sub, axis=0)

    if has_plev:
        m_dims = ('year', 'month', 'plev', 'latitude', 'longitude')
        a_dims = ('year', 'plev', 'latitude', 'longitude')
        m_coords = {
            'year': unique_years,
            'month': np.array([6, 7, 8], dtype=np.int32),
            'plev': plev,
            'latitude': lat,
            'longitude': lon,
        }
        a_coords = {'year': unique_years, 'plev': plev,
                    'latitude': lat, 'longitude': lon}
    else:
        m_dims = ('year', 'month', 'latitude', 'longitude')
        a_dims = ('year', 'latitude', 'longitude')
        m_coords = {
            'year': unique_years,
            'month': np.array([6, 7, 8], dtype=np.int32),
            'latitude': lat,
            'longitude': lon,
        }
        a_coords = {'year': unique_years, 'latitude': lat, 'longitude': lon}

    da_monthly = xr.DataArray(arr_monthly, dims=m_dims, coords=m_coords,
                              name=da.name, attrs=da.attrs)
    da_annual = xr.DataArray(arr_annual, dims=a_dims, coords=a_coords,
                             name=da.name, attrs=da.attrs)
    return da_monthly, da_annual


def process_var(var: str):
    print(f'\n=== {var} ===')
    sys.stdout.flush()
    years = list(range(YEAR_START, YEAR_END + 1))
    t0 = time.time()
    da = load_var_years(var, years)
    da_monthly, da_annual = jja_aggregate(da)
    da.close() if hasattr(da, 'close') else None

    # da.name 을 본 컨벤션 key 로 통일 (예: 'msl' → 'mslp', 'z' → 'geopotential')
    da_monthly = da_monthly.rename(var)
    da_annual = da_annual.rename(var)

    extra_attrs = {}
    if var in PLEV_SUBSET_PA:
        extra_attrs['plev_subset_Pa'] = ','.join(f'{int(p)}' for p in PLEV_SUBSET_PA[var])
        extra_attrs['plev_subset_note'] = ('Stage Q.1 subset (round 5 fast-track). '
                                           'Phase A 진입 시 force=True 로 다른 levels 재산출 가능.')
    da_annual.attrs.update({
        'long_name': f'{LONG_NAME[var]} — JJA annual mean',
        'units': UNITS[var],
        'temporal_aggregation': 'JJA (Jun+Jul+Aug) arithmetic mean per calendar year',
        **extra_attrs,
    })
    da_monthly.attrs.update({
        'long_name': f'{LONG_NAME[var]} — JJA monthly',
        'units': UNITS[var],
        'temporal_aggregation': 'monthly, JJA only (month in {6,7,8})',
        **extra_attrs,
    })

    out_annual = os.path.join(OUT_DIR, f'{var}_jja_{YEAR_START}-{YEAR_END}.nc')
    out_monthly = os.path.join(OUT_DIR, f'{var}_jja_monthly_{YEAR_START}-{YEAR_END}.nc')
    enc = {var: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    da_annual.to_dataset().to_netcdf(out_annual, encoding=enc)
    da_monthly.to_dataset().to_netcdf(out_monthly, encoding=enc)

    # finite-year count: 마지막 spatial dim 들 reduce
    n_spatial = da_annual.ndim - 1
    finite_axes = tuple(range(1, da_annual.ndim))
    n_ok = int(np.isfinite(da_annual.values).any(axis=finite_axes).sum())
    print(
        f'  annual  → {out_annual} shape={da_annual.shape} years_with_data={n_ok}/{len(da_annual.year)}'
    )
    print(f'  monthly → {out_monthly} shape={da_monthly.shape}')
    print(f'  elapsed: {time.time() - t0:.1f} s')
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--var', default=None,
                    help=('comma-separated subset of variables to process '
                          f'(default: {",".join(DEFAULT_VARS)}). '
                          'choices: t2m,q2m,tcc,e,sst'))
    ap.add_argument('--force', action='store_true',
                    help='overwrite existing JJA nc')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'[era5_jja_prep] output dir: {OUT_DIR}')

    if args.var:
        target = [v.strip() for v in args.var.split(',') if v.strip()]
    else:
        target = list(DEFAULT_VARS)
    bad = [v for v in target if v not in SRC]
    if bad:
        raise SystemExit(f'unknown var(s): {bad}; choices = {list(SRC)}')

    for v in target:
        out_a = os.path.join(OUT_DIR, f'{v}_jja_{YEAR_START}-{YEAR_END}.nc')
        out_m = os.path.join(OUT_DIR, f'{v}_jja_monthly_{YEAR_START}-{YEAR_END}.nc')
        if (not args.force) and os.path.exists(out_a) and os.path.exists(out_m):
            print(f'\n=== {v}: SKIP (already exists)')
            continue
        process_var(v)


if __name__ == '__main__':
    main()
