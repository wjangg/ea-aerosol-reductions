"""
step_C_anomaly_sigma.py
=======================
Stage C — ERA5 JJA t2m·q2m 격자별 climatology, σ, standardized anomaly.

baseline: 1980–2023 전체 (Wu 2021 호환).

두 스케일로 산출:
  (i)  annual JJA mean  (year × lat × lon)
  (ii) JJA monthly       (year × month ∈ {6,7,8} × lat × lon)
       — Stage D compound month flag 산정에 직접 사용.
       climatology·σ 는 월별 따로 계산 (Jun/Jul/Aug 각각).

옵션:
  --detrend    : 선형 trend 제거 후 anomaly 계산 (robustness 용, default off).

산출 경로 (기본 — detrend off):
  /geodata3/ginseng15/compound/jja/climatology_{var}_jja.nc        (lat × lon)
  /geodata3/ginseng15/compound/jja/sigma_{var}_jja.nc              (lat × lon)
  /geodata3/ginseng15/compound/jja/anom_std_{var}_jja.nc           (year × lat × lon)
  /geodata3/ginseng15/compound/jja/climatology_{var}_jja_monthly.nc   (month × lat × lon)
  /geodata3/ginseng15/compound/jja/sigma_{var}_jja_monthly.nc         (month × lat × lon)
  /geodata3/ginseng15/compound/jja/anom_std_{var}_jja_monthly.nc      (year × month × lat × lon)

detrend on 시 접미사 `_detrend` 부여.

실행 : python compound/analysis/step_C_anomaly_sigma.py
        python compound/analysis/step_C_anomaly_sigma.py --detrend
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import xarray as xr

IN_DIR = '/geodata3/ginseng15/compound/jja'
OUT_DIR = IN_DIR
VARS_DEFAULT = ('t2m', 'q2m')


def load(var: str, monthly: bool) -> xr.DataArray:
    suffix = '_monthly' if monthly else ''
    path = os.path.join(IN_DIR, f'{var}_jja{suffix}_1980-2023.nc')
    ds = xr.open_dataset(path)
    return ds[var].load()


def detrend_linear(da: xr.DataArray, time_dim: str = 'year') -> xr.DataArray:
    """Remove linear trend along `time_dim` for each grid cell, preserving mean."""
    yrs = da[time_dim].astype('float64').values
    yrs_c = yrs - yrs.mean()
    # Reduce-then-polyfit via einsum style for speed
    # polyfit degree 1 via least squares: slope = cov(y,t)/var(t)
    var_t = (yrs_c ** 2).sum()
    # move time axis to front
    ax = da.dims.index(time_dim)
    v = np.moveaxis(da.values, ax, 0)
    v_mean = np.nanmean(v, axis=0)
    v_anom = v - v_mean
    # slope_k = sum(v_anom * yrs_c) / var_t
    slope = np.tensordot(yrs_c, v_anom, axes=1) / var_t  # shape = v.shape[1:]
    # construct linear trend per time step, preserving mean
    trend = np.einsum('t,...->t...', yrs_c, slope)
    detrended = v - trend
    detrended = np.moveaxis(detrended, 0, ax)
    out = da.copy(data=detrended.astype(da.dtype))
    return out


def compute_anom(da: xr.DataArray, monthly: bool, detrend: bool):
    """Return (climatology, sigma, anom_std) DataArrays.

    Annual: climatology reduces over 'year' → (lat, lon); sigma likewise.
    Monthly: climatology reduces over 'year' → (month, lat, lon); sigma likewise.
    anom_std = (da - clim) / sigma
    """
    if detrend:
        da = detrend_linear(da, 'year')

    clim = da.mean('year')
    sigma = da.std('year', ddof=1)
    anom_std = (da - clim) / sigma
    # fill infinities (sigma=0) → NaN
    anom_std = anom_std.where(np.isfinite(anom_std))
    return clim, sigma, anom_std


def save(da: xr.DataArray, path: str, var_name: str, long_name: str, units: str | None = None):
    d = da.rename(var_name).to_dataset()
    if units is not None:
        d[var_name].attrs['units'] = units
    d[var_name].attrs['long_name'] = long_name
    enc = {var_name: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    d.to_netcdf(path, encoding=enc)


def process(var: str, detrend: bool):
    print(f'\n=== Stage C :: {var} (detrend={detrend}) ===')
    suffix = '_detrend' if detrend else ''

    # -------- annual --------
    da_ann = load(var, monthly=False)
    units = da_ann.attrs.get('units')
    t0 = time.time()
    clim_ann, sig_ann, anom_ann = compute_anom(da_ann, monthly=False, detrend=detrend)
    save(clim_ann, os.path.join(OUT_DIR, f'climatology_{var}_jja{suffix}.nc'),
         var_name=var, long_name=f'Climatology ({var}) JJA 1980-2023 mean', units=units)
    save(sig_ann, os.path.join(OUT_DIR, f'sigma_{var}_jja{suffix}.nc'),
         var_name=var, long_name=f'σ ({var}) JJA 1980-2023 std (ddof=1)', units=units)
    save(anom_ann, os.path.join(OUT_DIR, f'anom_std_{var}_jja{suffix}.nc'),
         var_name=var, long_name=f'Standardized anomaly ({var}) JJA', units='std')
    print(f'  annual  elapsed {time.time() - t0:.1f}s  '
          f'clim={clim_ann.shape} sig={sig_ann.shape} anom={anom_ann.shape}')

    # -------- monthly --------
    da_mon = load(var, monthly=True)
    t0 = time.time()
    clim_mon, sig_mon, anom_mon = compute_anom(da_mon, monthly=True, detrend=detrend)
    save(clim_mon, os.path.join(OUT_DIR, f'climatology_{var}_jja{suffix}_monthly.nc'),
         var_name=var, long_name=f'Climatology ({var}) per-month (Jun/Jul/Aug) 1980-2023', units=units)
    save(sig_mon, os.path.join(OUT_DIR, f'sigma_{var}_jja{suffix}_monthly.nc'),
         var_name=var, long_name=f'σ ({var}) per-month (Jun/Jul/Aug) 1980-2023', units=units)
    save(anom_mon, os.path.join(OUT_DIR, f'anom_std_{var}_jja{suffix}_monthly.nc'),
         var_name=var, long_name=f'Standardized anomaly ({var}) monthly JJA', units='std')
    print(f'  monthly elapsed {time.time() - t0:.1f}s  '
          f'clim={clim_mon.shape} sig={sig_mon.shape} anom={anom_mon.shape}')

    # Diagnostics: |anom_std| > 3 fraction on annual anomaly (sanity)
    a_ann = anom_ann.values
    finite = np.isfinite(a_ann)
    frac3 = float(np.sum(np.abs(a_ann[finite]) > 3) / max(finite.sum(), 1))
    print(f'  sanity: annual |anom_std|>3 fraction = {frac3:.5f} '
          f'(Gaussian expect ~0.0027)')
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detrend', action='store_true',
                    help='Linear detrend along year before anomaly/σ (default off)')
    ap.add_argument('--vars', nargs='+', default=list(VARS_DEFAULT),
                    help=f'Variables to process (default: {VARS_DEFAULT})')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    for v in args.vars:
        process(v, detrend=args.detrend)


if __name__ == '__main__':
    main()
