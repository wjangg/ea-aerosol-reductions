"""
build_ensmean_ensemble.py
=========================
RAMIP raw monthly nc → per-model **ensmean.nc + ensemble.nc** (전처리 단계).

handoff (2026-04-29 settled) §2.6, §2.7 + brainstorming 결정 #3:
  - ensmean.nc / ensemble.nc 가 source of truth (✅ 캐시).
  - forced response, β_m, MMM β 등 derived 는 ❌ on-the-fly.
  - 두 파일 모두 native grid 유지, raw 단위.

본 스크립트가 처리:
  1. 각 (model × var × exp) 의 모든 멤버 nc load (find_member_files).
  2. 2015-01..2049-12 slice + JJA(6,7,8) 추출 → (year=35, month=3, lat, lon).
  3. 멤버 grid 일관성 검증 (shape + value tol).
  4. ensmean = mean across members (year, month, lat, lon).
  5. ensemble = stack across members (member, year, month, lat, lon).
  6. 두 nc 파일 저장.

후속 분석 (R7sa, R7e, transient plot, Tier 2 등) 의 공통 source of truth.

Output (`/geodata3/ginseng15/compound/ramip/cache_jja/<model>/`)
---------------------------------------------------------------
  ssp370_ensmean_<var>_jja.nc           (year, month, lat, lon)
  ssp370-eas126aer_ensmean_<var>_jja.nc
  ssp370_ensemble_<var>_jja.nc          (member, year, month, lat, lon)
  ssp370-eas126aer_ensemble_<var>_jja.nc

CLI
---
  conda activate p3.11_cpu
  python prepro/ramip/build_ensmean_ensemble.py                    # 7 model × 4 var × 2 exp
  python prepro/ramip/build_ensmean_ensemble.py --model UKESM1-0-LL
  python prepro/ramip/build_ensmean_ensemble.py --var hus19
  python prepro/ramip/build_ensmean_ensemble.py --exp ssp370
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import xarray as xr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import config as ramip_cfg                                                # noqa: E402

OUT_ROOT = '/geodata3/ginseng15/compound/ramip/cache_jja'

# Tier 1 sanity check 변수 (handoff §3 작업 1·4 완료, 2026-04-30):
#   - q2m_derived 별도 prepro (compute_q2m_for_ramip.py)
#   - pr 추가 (Samset Fig 5 wettening 정합)
TIER1_VARS = ('tas', 'hurs', 'od550aer', 'hus19', 'pr')

# Tier 2 변수 (config.py TIER_VARS[2], handoff §3.3 작업 6, 2026-05-03 round 4 신설):
#   2D APmon (8): psl, hfls, hfss, rsds, rsdscs, clt, evspsbl, ts
#   3D APmon plev19 (5): ta, ua19, va19, wap, zg
TIER2_VARS = ('psl', 'hfls', 'hfss', 'rsds', 'rsdscs', 'clt', 'evspsbl', 'ts',
              'ta', 'ua19', 'va19', 'wap', 'zg')

# Default sweep set (Tier 1 + Tier 2 union)
SAN_VARS = TIER1_VARS + TIER2_VARS

# 9 model — Tier 1 모두 가용. MIROC6 의 Tier 2 다운로드는 미완 (handoff §3.3.0.1)
# → Tier 2 sweep 시 MIROC6 제외 (8 모델 set).
SAN_MODELS = (
    'UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
    'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
    'MIROC6', 'EC-Earth3-AerChem',
)
TIER2_MODELS = (
    'UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
    'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
    'EC-Earth3-AerChem',
)
SAN_EXPS = ('ssp370', 'ssp370-eas126aer')

# 3D 변수 → 추출할 단일 pressure level (Pa). hus19 의 925 hPa = 92500 Pa.
# Tier 2 의 ta/ua19/va19/wap/zg 는 plev19 모든 levels 보존 (PLEV_3D_KEEP).
PLEV_SELECT_PA = {'hus19': 92500.0}
PLEV_3D_KEEP = {'ta', 'ua19', 'va19', 'wap', 'zg'}

YEAR_BASE_START, YEAR_BASE_END = 2015, 2049
JJA_MONTHS = (6, 7, 8)
TIME_SLICE = slice(f'{YEAR_BASE_START}-01', f'{YEAR_BASE_END}-12')


# -----------------------------------------------------------------------------
def find_member_files(model: str, exp: str, member: str, var: str) -> List[str]:
    """Walk local mirror to find .nc files for given (model, exp, mem, var).

    Picks first available grid + latest version (matches download_all logic).
    """
    inst = ramip_cfg.institute_of(model)
    table = ramip_cfg.VAR_TABLE[var]
    base = f'{ramip_cfg.RAMIP_ROOT_LOCAL}/{inst}/{model}/{exp}/{member}/{table}/{var}'
    if not os.path.isdir(base):
        return []
    grids = sorted([g for g in os.listdir(base)
                    if os.path.isdir(os.path.join(base, g))])
    if not grids:
        return []
    grid = grids[0]
    vers = sorted([v for v in os.listdir(os.path.join(base, grid))
                   if v.startswith('v')])
    if not vers:
        return []
    ver = vers[-1]
    files = sorted(glob.glob(os.path.join(base, grid, ver, '*.nc')))
    return files


def load_member_jja(files: List[str], var: str):
    """Concat hist+ssp chunks → slice 2015-01..2049-12 → JJA monthly.

    Returns
    -------
    arr  : (year=35, month=3, [plev,] lat, lon) float32 (raw 단위)
            plev 차원은 Tier 2 의 3D 변수 (ta/ua19/va19/wap/zg) 에서만 보존.
    lat, lon : 1D coord arrays
    plev : 1D Pa coord (3D 변수만, 그 외 None)
    """
    ds = xr.open_mfdataset(files, combine='nested', concat_dim='time',
                           join='exact', data_vars='minimal',
                           coords='minimal', compat='override')
    da = ds[var].sel(time=TIME_SLICE)

    if var in PLEV_SELECT_PA:
        target_pa = PLEV_SELECT_PA[var]
        if 'plev' not in da.dims:
            raise ValueError(f'{var}: no plev dim found (dims={da.dims})')
        da = da.sel(plev=target_pa, method='nearest')
        da_plev = float(da['plev'].values) if 'plev' in da.coords else target_pa
        if abs(da_plev - target_pa) > 1.0:
            raise ValueError(f'{var}: plev nearest match {da_plev} Pa is not '
                             f'≈ {target_pa} Pa target')
    elif var in PLEV_3D_KEEP:
        if 'plev' not in da.dims:
            raise ValueError(f'{var}: expected plev dim for 3D var (dims={da.dims})')
        # plev 차원 그대로 보존, sortby plev 내림차순 (1000 → 1 hPa 표준)
        da = da.sortby('plev', ascending=False)

    da = da.load()
    ds.close()

    months = da.time.dt.month.values
    years  = da.time.dt.year.values
    arr = da.values.astype(np.float32)            # (n_time, [plev,] lat, lon)
    lat = da.lat.values.copy()
    lon = da.lon.values.copy()
    plev = da.plev.values.copy() if 'plev' in da.coords else None
    del da

    n_y = YEAR_BASE_END - YEAR_BASE_START + 1
    spatial_shape = arr.shape[1:]                  # (lat, lon) or (plev, lat, lon)
    out = np.full((n_y, 3) + spatial_shape, np.nan, dtype=np.float32)
    for iy, yr in enumerate(range(YEAR_BASE_START, YEAR_BASE_END + 1)):
        for im, mo in enumerate(JJA_MONTHS):
            sel = (years == yr) & (months == mo)
            n = int(sel.sum())
            if n == 1:
                out[iy, im] = arr[sel][0]
            elif n > 1:
                out[iy, im] = arr[sel].mean(axis=0)
    return out, lat, lon, plev


# -----------------------------------------------------------------------------
def build_for_unit(model: str, exp: str, var: str, force: bool = False) -> bool:
    print(f'\n=== {model:18s} / {exp:18s} / {var}  (build ensmean+ensemble) ===')
    out_dir = os.path.join(OUT_ROOT, model)
    os.makedirs(out_dir, exist_ok=True)
    out_em = os.path.join(out_dir, f'{exp}_ensmean_{var}_jja.nc')
    out_es = os.path.join(out_dir, f'{exp}_ensemble_{var}_jja.nc')

    if os.path.exists(out_em) and os.path.exists(out_es) and not force:
        print(f'  [skip] both ensmean + ensemble already exist')
        return True

    mems = ramip_cfg.members_of(model, exp)
    arr_list: List[np.ndarray] = []
    used_mems: List[str] = []
    lat_ref: Optional[np.ndarray] = None
    lon_ref: Optional[np.ndarray] = None
    plev_ref: Optional[np.ndarray] = None

    for mem in mems:
        files = find_member_files(model, exp, mem, var)
        if not files:
            print(f'  [skip] {mem}: no files')
            continue
        try:
            arr, lat, lon, plev = load_member_jja(files, var)
        except Exception as e:
            print(f'  [err]  {mem}: {type(e).__name__}: {e}')
            continue
        if lat_ref is None:
            lat_ref, lon_ref, plev_ref = lat, lon, plev
        elif lat.shape != lat_ref.shape or lon.shape != lon_ref.shape:
            print(f'  [skip] {mem}: grid SHAPE mismatch lat {lat.shape} vs {lat_ref.shape}')
            continue
        elif not (np.allclose(lat, lat_ref, rtol=1e-5, atol=1e-5)
                  and np.allclose(lon, lon_ref, rtol=1e-5, atol=1e-5)):
            print(f'  [skip] {mem}: grid VALUE mismatch (>1e-5 tol)')
            continue
        elif plev_ref is not None and plev is not None and (
                plev.shape != plev_ref.shape
                or not np.allclose(plev, plev_ref, rtol=1e-5, atol=1e-5)):
            print(f'  [skip] {mem}: plev mismatch')
            continue
        arr_list.append(arr)
        used_mems.append(mem)
    print(f'  {exp}: {len(used_mems)}/{len(mems)} mem loaded')

    if not arr_list:
        print(f'  ! {model}/{exp}/{var}: no member loaded — abort')
        return False

    ensemble = np.stack(arr_list, axis=0)               # (n_mem, year, month, [plev,] lat, lon)
    ensmean  = ensemble.mean(axis=0).astype(np.float32) # (year, month, [plev,] lat, lon)

    years_coord  = np.arange(YEAR_BASE_START, YEAR_BASE_END + 1, dtype=np.int32)
    months_coord = np.array(JJA_MONTHS, dtype=np.int32)
    member_idx   = np.arange(len(used_mems), dtype=np.int32)

    # raw unit attrs (Tier 1 + Tier 2 13 변수)
    raw_units = {
        'tas': 'K', 'hurs': '%', 'huss': 'kg kg-1', 'od550aer': '1',
        'hus19': 'kg kg-1', 'ps': 'Pa', 'pr': 'kg m-2 s-1',
        # Tier 2 2D
        'psl': 'Pa', 'hfls': 'W m-2', 'hfss': 'W m-2',
        'rsds': 'W m-2', 'rsdscs': 'W m-2', 'clt': '%',
        'evspsbl': 'kg m-2 s-1', 'ts': 'K',
        # Tier 2 3D plev19
        'ta': 'K', 'ua19': 'm s-1', 'va19': 'm s-1',
        'wap': 'Pa s-1', 'zg': 'm',
    }
    base_attrs = dict(
        model=model, experiment=exp, variable=var,
        baseline_window=f'{YEAR_BASE_START}-{YEAR_BASE_END}',
        season='JJA (6,7,8)',
        n_members=int(len(used_mems)),
        members=','.join(used_mems),
        units=raw_units.get(var, '?'),
        path='A2 raw (no σ-standardize)',
        created_by='prepro/ramip/build_ensmean_ensemble.py',
    )
    if var in PLEV_SELECT_PA:
        base_attrs['plev_Pa'] = float(PLEV_SELECT_PA[var])
        base_attrs['plev_label'] = 'q925' if var == 'hus19' else f'plev{int(PLEV_SELECT_PA[var]/100)}'
    elif var in PLEV_3D_KEEP:
        base_attrs['plev_Pa_levels'] = ','.join(f'{int(p)}' for p in plev_ref)
        base_attrs['plev_count'] = int(plev_ref.size)
        base_attrs['plev_order'] = 'descending (1000 → 1 hPa)'

    # 동적 dim/coord — plev 차원은 3D 변수만 보존
    if plev_ref is not None:
        em_dims = ('year', 'month', 'plev', 'lat', 'lon')
        es_dims = ('member', 'year', 'month', 'plev', 'lat', 'lon')
        em_coords = {'year': years_coord, 'month': months_coord,
                     'plev': plev_ref, 'lat': lat_ref, 'lon': lon_ref}
        es_coords = {'member': member_idx, 'year': years_coord,
                     'month': months_coord, 'plev': plev_ref,
                     'lat': lat_ref, 'lon': lon_ref}
    else:
        em_dims = ('year', 'month', 'lat', 'lon')
        es_dims = ('member', 'year', 'month', 'lat', 'lon')
        em_coords = {'year': years_coord, 'month': months_coord,
                     'lat': lat_ref, 'lon': lon_ref}
        es_coords = {'member': member_idx, 'year': years_coord,
                     'month': months_coord,
                     'lat': lat_ref, 'lon': lon_ref}

    # save ensmean
    enc_em = {var: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    xr.Dataset(
        {var: (em_dims, ensmean)},
        coords=em_coords,
        attrs=base_attrs,
    ).to_netcdf(out_em, encoding=enc_em)
    print(f'  → {out_em}  shape={ensmean.shape}')

    # save ensemble (member 차원 보존)
    enc_es = {var: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    xr.Dataset(
        {var: (es_dims, ensemble.astype(np.float32))},
        coords=es_coords,
        attrs=base_attrs,
    ).to_netcdf(out_es, encoding=enc_es)
    print(f'  → {out_es}  shape={ensemble.shape}')
    return True


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(SAN_MODELS),
                    help='Single model')
    ap.add_argument('--var', choices=list(SAN_VARS),
                    help='Single variable')
    ap.add_argument('--exp', choices=list(SAN_EXPS),
                    help='Single exp; default = both ssp370 + ssp370-eas126aer')
    ap.add_argument('--tier', type=int, choices=[1, 2], default=None,
                    help='Restrict var × model set to Tier 1 (9 모델) 또는 '
                         'Tier 2 (8 모델, MIROC6 제외). 미지정 시 var 모두 + 9 모델.')
    ap.add_argument('--force', action='store_true',
                    help='Overwrite existing ensmean/ensemble nc')
    args = ap.parse_args()

    if args.tier == 1:
        default_vars = list(TIER1_VARS); default_models = list(SAN_MODELS)
    elif args.tier == 2:
        default_vars = list(TIER2_VARS); default_models = list(TIER2_MODELS)
    else:
        default_vars = list(SAN_VARS); default_models = list(SAN_MODELS)

    target_models = [args.model] if args.model else default_models
    target_vars   = [args.var]   if args.var   else default_vars
    target_exps   = [args.exp]   if args.exp   else list(SAN_EXPS)

    os.makedirs(OUT_ROOT, exist_ok=True)
    t0 = time.time()
    n_ok = 0; n_fail = 0
    for model in target_models:
        for exp in target_exps:
            for var in target_vars:
                ok = build_for_unit(model, exp, var, force=args.force)
                if ok: n_ok += 1
                else:  n_fail += 1
    print(f'\n[build_ensmean_ensemble] elapsed {(time.time() - t0) / 60:.1f} min  '
          f'ok={n_ok}  fail={n_fail}  out_root={OUT_ROOT}')


if __name__ == '__main__':
    main()
