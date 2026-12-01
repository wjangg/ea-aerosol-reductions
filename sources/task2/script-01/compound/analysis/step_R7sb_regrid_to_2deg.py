"""
step_R7sb_regrid_to_2deg.py
===========================
RAMIP Sanity Check Step 2 — **conservative** regrid native β → 2° common grid.

handoff §2.3:
  - target = 2° common grid
  - method = conservative regrid (xesmf method='conservative', periodic=True)
  - 적용 시점: MMM 산출 단계만. per-model native 는 invertibility 위해 보존.
  - bilinear 절대 X.

handoff §2.7 cache 정책:
  - per-model β raw native, per-member β raw native, σ_model native = source of truth (R7sa)
  - 본 스크립트가 이 셋을 모두 2° 로 conservative regrid → R7sc 의 MMM 산출 + paired
    t-test + σ̄_MMM 환산 의 입력.

Target grid: 180 lon × 90 lat, 2° resolution
  lat_centers = [-89, -87, ..., 89]   (90 points)
  lon_centers = [1, 3, ..., 359]      (180 points)

Input (`/geodata3/ginseng15/compound/ramip/jja/`):
  <model>_<var>_beta_forced_w<window>_native_raw.nc          (R7sa A2)
  <model>_<var>_beta_member_forced_w<window>_native_raw.nc   (R7sa A2)
  <model>_<var>_clim_sigma_native.nc                         (R7sa σ_model)

Output (`/geodata3/ginseng15/compound/ramip/regrid_2deg/`):
  <model>_<var>_beta_forced_w<window>_2deg_raw.nc
  <model>_<var>_beta_member_forced_w<window>_2deg_raw.nc
  <model>_<var>_clim_sigma_2deg.nc

CLI:
  conda activate p3.11_cpu
  python step_R7sb_regrid_to_2deg.py
  python step_R7sb_regrid_to_2deg.py --pattern '*_native_raw.nc'
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np
import xarray as xr

warnings.filterwarnings('ignore', category=UserWarning, module='xesmf')

import xesmf as xe                                                        # noqa: E402

IN_DIR  = '/geodata3/ginseng15/compound/ramip/jja'

# Grid presets: 'Ndeg' → (output_dir, dst_lat, dst_lon)
GRID_PRESETS = {
    '1deg': ('/geodata3/ginseng15/compound/ramip/regrid_1deg',
             np.arange(-89.5, 90, 1.0),     # 180 cells, edges -90..90
             np.arange(0.5, 360, 1.0)),     # 360 cells, edges 0..360
    '2deg': ('/geodata3/ginseng15/compound/ramip/regrid_2deg',
             np.arange(-89, 90, 2.0),       # 90 cells
             np.arange(1, 360, 2.0)),       # 180 cells
}


# -----------------------------------------------------------------------------
def make_target_ds(dst_lat, dst_lon) -> xr.Dataset:
    """Target dataset with 1D lat/lon centers (xesmf conservative auto-bounds)."""
    return xr.Dataset(
        coords={
            'lat': (['lat'], dst_lat,
                    {'units': 'degrees_north', 'standard_name': 'latitude'}),
            'lon': (['lon'], dst_lon,
                    {'units': 'degrees_east', 'standard_name': 'longitude'}),
        }
    )


def regrid_one(ds_in: xr.Dataset, target: xr.Dataset) -> xr.Dataset:
    """Conservative regrid all data variables in ds_in to target grid.

    Non-spatial dims (e.g. 'member', 'month') 는 xesmf broadcasting 으로 자동 보존.
    """
    rg = xe.Regridder(ds_in, target, method='conservative',
                      periodic=True, ignore_degenerate=True)
    out = rg(ds_in, keep_attrs=True)
    if hasattr(rg, 'destroy'):
        rg.destroy()
    return out


def derive_out_name(in_fn: str, grid: str) -> str:
    """Replace _native[_raw].nc suffix with _<grid>[_raw].nc.

    Examples
    --------
    foo_beta_forced_wYYYY-YYYY_native_raw.nc        → foo_beta_forced_wYYYY-YYYY_2deg_raw.nc
    foo_beta_member_forced_wYYYY-YYYY_native_raw.nc → foo_beta_member_forced_wYYYY-YYYY_2deg_raw.nc
    foo_clim_sigma_native.nc                        → foo_clim_sigma_2deg.nc
    foo_beta_forced_wYYYY-YYYY_native.nc            → foo_beta_forced_wYYYY-YYYY_2deg.nc (legacy A1)
    """
    if in_fn.endswith('_native_raw.nc'):
        return in_fn[:-len('_native_raw.nc')] + f'_{grid}_raw.nc'
    if in_fn.endswith('_native.nc'):
        return in_fn[:-len('_native.nc')] + f'_{grid}.nc'
    raise ValueError(f'unsupported filename suffix: {in_fn}')


def process_file(in_path: str, target: xr.Dataset, out_dir: str, grid: str):
    fn = os.path.basename(in_path)
    try:
        out_fn = derive_out_name(fn, grid)
    except ValueError as e:
        print(f'[skip] {fn}: {e}')
        return
    out_path = os.path.join(out_dir, out_fn)
    if os.path.exists(out_path):
        print(f'[skip] {fn} → already regridded ({os.path.basename(out_path)})')
        return
    print(f'  regrid {fn}')
    ds_in = xr.open_dataset(in_path)
    try:
        ds_out = regrid_one(ds_in, target)
    except Exception as e:
        print(f'    ! {type(e).__name__}: {e}')
        ds_in.close()
        return
    src_attrs = dict(ds_in.attrs)
    ds_in.close()

    enc = {v: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}
           for v in ds_out.data_vars}
    nlat, nlon = target.sizes['lat'], target.sizes['lon']
    ds_out.attrs.update(src_attrs)
    ds_out.attrs['regridded_to'] = (f'{grid} common ({nlon} lon × {nlat} lat, '
                                    f'xesmf conservative, periodic=True)')
    ds_out.attrs['regrid_method'] = 'conservative'
    ds_out.to_netcdf(out_path, encoding=enc)
    print(f'    → {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default='2deg', choices=list(GRID_PRESETS),
                    help='Target grid preset (default 2deg)')
    ap.add_argument('--pattern', action='append',
                    help=('glob pattern under input dir (multiple allowed). '
                          'Default = A2 raw + member + clim_sigma'))
    args = ap.parse_args()

    out_dir, dst_lat, dst_lon = GRID_PRESETS[args.grid]
    os.makedirs(out_dir, exist_ok=True)
    target = make_target_ds(dst_lat, dst_lon)

    patterns = args.pattern or [
        '*_beta_forced_w*_native_raw.nc',
        '*_beta_member_forced_w*_native_raw.nc',
        '*_clim_sigma_native.nc',
    ]

    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(os.path.join(IN_DIR, pat))))
    files = sorted(set(files))
    print(f'\n[R7sb] regrid {len(files)} files → {args.grid} common '
          f'({dst_lon.size} lon × {dst_lat.size} lat, conservative)')
    print(f'  in  = {IN_DIR}')
    print(f'  out = {out_dir}')
    print(f'  patterns = {patterns}\n')

    t0 = time.time()
    for f in files:
        process_file(f, target, out_dir, args.grid)
    print(f'\n[R7sb] elapsed {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
