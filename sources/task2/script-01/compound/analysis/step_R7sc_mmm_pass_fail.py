"""
step_R7sc_mmm_pass_fail.py
==========================
RAMIP Sanity Check Step 3 — **A2 path**: per-model raw β_m → MMM raw β,
inter-model std, paired t-test (member-pooled), σ̄_MMM 환산.

handoff (2026-04-29 settled) 핵심:
  - A2 path: 모든 정량 raw 단위로 끝까지. σ̄_MMM 환산은 csv 에 별도 column 으로만.
  - inter-model std = std across models of model-mean β_m.
  - paired t-test on member-pooled set per grid (Samset 정합):
      pool β_member = concat all (model × member) per-member forced β
      H0: mean(pool) = 0   →   t = mean / (std/√n),  p<0.05 hatching.
  - σ̄_MMM = mean across models of σ_model.
  - EA-mean 정량: per-model native grid (cos-lat weighted, land-only) → 9 모델 scalar
    → MMM(scalar). regrid artifact 무관 (handoff §2.4).
  - csv schema 확장: per-model + MMM + σ̄_MMM 환산 column + inter-model std + sign_vs_MMM.

Inputs
------
  /geodata3/ginseng15/compound/ramip/regrid_2deg/
      <model>_<var>_beta_forced_w<window>_2deg_raw.nc           (R7sb)
      <model>_<var>_beta_member_forced_w<window>_2deg_raw.nc    (R7sb)
      <model>_<var>_clim_sigma_2deg.nc                          (R7sb)
  /geodata3/ginseng15/compound/ramip/jja/
      <model>_<var>_beta_forced_w<window>_native_raw.nc          (R7sa, EA-mean)
      <model>_<var>_clim_sigma_native.nc                         (R7sa, σ_model native)

  /metdata3/ginseng15/ERA5.landseamask.nc                        (lsm 0.25°)

Outputs
-------
  /geodata3/ginseng15/compound/ramip/mmm/
      MMM_<var>_beta_forced_w<window>_2deg_raw.nc               (raw MMM β)
      MMM_<var>_inter_model_std_w<window>_2deg.nc               (raw)
      MMM_<var>_pvalue_member_w<window>_2deg.nc                 (paired t-test p)
      MMM_<var>_sigma_bar_2deg.nc                               (σ̄_MMM, raw)
  compound/analysis/cache/
      step_R7_sanity_pass_fail_2deg_w<window>_raw.csv

CLI
---
  conda activate p3.11_cpu
  python step_R7sc_mmm_pass_fail.py
  python step_R7sc_mmm_pass_fail.py --window 2035-2049
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

warnings.filterwarnings('ignore', category=UserWarning, module='xesmf')

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)

REGRID_DIR  = '/geodata3/ginseng15/compound/ramip/regrid_2deg'
NATIVE_DIR  = '/geodata3/ginseng15/compound/ramip/jja'
MMM_DIR     = '/geodata3/ginseng15/compound/ramip/mmm'
CACHE_DIR   = os.path.join(_COMPOUND, 'analysis', 'cache')
ERA5_LSM_F  = '/metdata3/ginseng15/ERA5.landseamask.nc'

TIER1_VARS = ('tas', 'hurs', 'od550aer', 'hus19', 'q2m_derived', 'pr')
TIER2_VARS = ('psl', 'hfls', 'hfss', 'rsds', 'rsdscs', 'clt', 'evspsbl', 'ts',
              'ta', 'ua19', 'va19', 'wap', 'zg')
SAN_VARS = TIER1_VARS + TIER2_VARS

# 9 model (Tier 1 sweep). Tier 2 sweep 시 MIROC6 제외 (handoff §3.3.0.1).
SAN_MODELS = ('UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
              'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
              'MIROC6', 'EC-Earth3-AerChem')
TIER2_MODELS = ('UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
                'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
                'EC-Earth3-AerChem')

# 3D 변수: plev 차원 보존, csv 에 plev 별 row.
PLEV_3D_VARS = {'ta', 'ua19', 'va19', 'wap', 'zg'}

EA_LAT = (20, 53)
EA_LON = (95, 133)

# Pass/fail rule (handoff §3 작업 1 검증 체크) — Tier 1 만 hard rule.
# Tier 2 는 region-agnostic broad sweep 이므로 부호 검증 없음 (NA).
# q2m_derived: ERA5 q2m parallel (Bolton-derived from tas+hurs).
# pr: Samset Fig 5 wettening response.
RULES: Dict[str, str] = {
    'tas': '>0', 'hurs': '>0', 'od550aer': '<0',
    'hus19': '>0', 'q2m_derived': '>0', 'pr': '>0',
}


# -----------------------------------------------------------------------------
def coslat_area_mean(arr: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                     lat_range=EA_LAT, lon_range=EA_LON,
                     mask: Optional[np.ndarray] = None) -> float:
    """cos-lat weighted area mean over (lat, lon) box, NaN-safe.

    arr : 2D (lat, lon) only — 3D 변수는 호출자가 plev 별 slice 후 호출.
    mask : (lat, lon) — True = include cell.
    """
    lat_m = (lat >= lat_range[0]) & (lat <= lat_range[1])
    lon_m = (lon >= lon_range[0]) & (lon <= lon_range[1])
    sub = arr[lat_m, :][:, lon_m]
    if sub.size == 0:
        return float('nan')
    w = np.cos(np.deg2rad(lat[lat_m]))[:, None]
    w = np.broadcast_to(w, sub.shape).copy()
    if mask is not None:
        sub_mask = mask[lat_m, :][:, lon_m]
        w = w * sub_mask
    finite = np.isfinite(sub) & (w > 0)
    if not finite.any():
        return float('nan')
    sub_clean = np.where(finite, sub, 0.0)
    return float((sub_clean * w).sum() / np.where(finite, w, 0).sum())


def coslat_area_mean_per_plev(arr: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                              lat_range=EA_LAT, lon_range=EA_LON,
                              mask: Optional[np.ndarray] = None) -> np.ndarray:
    """3D arr (plev, lat, lon) 의 plev 별 EA-mean. 결과 shape (n_plev,)."""
    n_plev = arr.shape[0]
    out = np.full(n_plev, np.nan, dtype=np.float64)
    for ip in range(n_plev):
        out[ip] = coslat_area_mean(arr[ip], lat, lon, lat_range, lon_range, mask)
    return out


def regrid_lsm(dst_lat: np.ndarray, dst_lon: np.ndarray,
               method: str = 'conservative') -> np.ndarray:
    """ERA5 lsm 0.25° → target grid via xesmf. Return boolean (>0.5)."""
    import xesmf as xe
    ds = xr.open_dataset(ERA5_LSM_F)
    lsm = ds['lsm'].squeeze().rename({'latitude': 'lat', 'longitude': 'lon'})
    if lsm['lat'][0] > lsm['lat'][-1]:
        lsm = lsm.sortby('lat')
    target = xr.Dataset({'lat': (['lat'], dst_lat),
                         'lon': (['lon'], dst_lon)})
    rg = xe.Regridder(lsm.to_dataset(name='lsm'), target,
                      method=method, periodic=True, ignore_degenerate=True)
    out = rg(lsm)
    ds.close()
    return out.values > 0.5


# -----------------------------------------------------------------------------
def load_2deg_beta(model: str, var: str, window: str) -> Optional[xr.DataArray]:
    p = os.path.join(REGRID_DIR,
                     f'{model}_{var}_beta_forced_w{window}_2deg_raw.nc')
    if not os.path.exists(p):
        return None
    ds = xr.open_dataset(p)
    da = ds['beta'].load()
    ds.close()
    return da


def load_2deg_beta_member(model: str, var: str, window: str) -> Optional[xr.DataArray]:
    p = os.path.join(REGRID_DIR,
                     f'{model}_{var}_beta_member_forced_w{window}_2deg_raw.nc')
    if not os.path.exists(p):
        return None
    ds = xr.open_dataset(p)
    da = ds['beta_member'].load()
    ds.close()
    return da


def load_2deg_sigma(model: str, var: str) -> Optional[xr.DataArray]:
    """σ_model on 2° common grid. JJA 평균 (3 month mean) → (lat, lon)."""
    p = os.path.join(REGRID_DIR, f'{model}_{var}_clim_sigma_2deg.nc')
    if not os.path.exists(p):
        return None
    ds = xr.open_dataset(p)
    da = ds['sigma_bar'].load()        # (month, lat, lon)
    ds.close()
    return da.mean('month')             # (lat, lon)  JJA σ_model


def load_native_beta_eamean(model: str, var: str, window: str):
    """Per-model EA-box land-only mean from native β_raw + native σ_model.

    Returns
    -------
    plev_hPa : Optional[np.ndarray]  (3D 변수 시 plev levels in hPa, 그 외 None)
    beta_ea : float or np.ndarray (raw unit / yr)
        2D 변수 → scalar, 3D 변수 → (n_plev,) array.
    sigma_ea : float or np.ndarray (raw unit) — σ̄_MMM 산출 입력
    """
    p_b = os.path.join(NATIVE_DIR, f'{model}_{var}_beta_forced_w{window}_native_raw.nc')
    p_s = os.path.join(NATIVE_DIR, f'{model}_{var}_clim_sigma_native.nc')
    if not (os.path.exists(p_b) and os.path.exists(p_s)):
        return None, float('nan'), float('nan')

    ds_b = xr.open_dataset(p_b)
    beta = ds_b['beta'].values             # (lat, lon) or (plev, lat, lon)
    lat  = ds_b['lat'].values
    lon  = ds_b['lon'].values
    has_plev = ('plev' in ds_b.dims) and (var in PLEV_3D_VARS)
    plev_pa = ds_b['plev'].values if has_plev else None
    ds_b.close()

    ds_s = xr.open_dataset(p_s)
    sigma = ds_s['sigma_bar'].mean('month').values    # (lat, lon) or (plev, lat, lon)
    ds_s.close()

    # ERA5 lsm conservative regrid → native grid (model-specific)
    try:
        lsm_native = regrid_lsm(lat, lon, method='conservative')
    except Exception as e:
        print(f'    [warn] lsm regrid fail for {model}: {e} → no land mask')
        lsm_native = np.ones((lat.size, lon.size), dtype=bool)

    if has_plev:
        beta_ea  = coslat_area_mean_per_plev(beta, lat, lon, mask=lsm_native)
        sigma_ea = coslat_area_mean_per_plev(sigma, lat, lon, mask=lsm_native)
        plev_hPa = (plev_pa / 100.0).astype(np.float64)
        return plev_hPa, beta_ea, sigma_ea
    beta_ea  = coslat_area_mean(beta, lat, lon, mask=lsm_native)
    sigma_ea = coslat_area_mean(sigma, lat, lon, mask=lsm_native)
    return None, beta_ea, sigma_ea


# -----------------------------------------------------------------------------
def _emit_eamean_rows(rows: list, var: str, window: str,
                      used_models: List[str],
                      pm_native_plev: Optional[np.ndarray],
                      pm_native_betas: List,
                      pm_native_sigmas: List,
                      n_pool: int) -> None:
    """Per-model + MMM EA-mean csv rows. 3D var 시 plev 별 row 분할.

    pm_native_betas : list (per-model). 2D var → list of float; 3D → list of (n_plev,).
    pm_native_sigmas : same shape as betas.
    """
    n_models = len(used_models)
    is_3d = pm_native_plev is not None
    n_plev = int(pm_native_plev.size) if is_3d else 1

    for ip in range(n_plev):
        per_rows: List[dict] = []
        plev_hPa = float(pm_native_plev[ip]) if is_3d else float('nan')
        for mi, model in enumerate(used_models):
            b = float(pm_native_betas[mi][ip]) if is_3d else float(pm_native_betas[mi])
            s = float(pm_native_sigmas[mi][ip]) if is_3d else float(pm_native_sigmas[mi])
            per_rows.append(dict(
                level='per-model', var=var, plev_hPa=plev_hPa, model=model,
                window=window,
                beta_raw_native_eamean=b,
                sigma_model_native_eamean=s,
            ))

        pm_betas_arr  = np.array([r['beta_raw_native_eamean'] for r in per_rows], dtype=np.float64)
        pm_sigmas_arr = np.array([r['sigma_model_native_eamean'] for r in per_rows], dtype=np.float64)
        mmm_beta_ea = float(np.nanmean(pm_betas_arr))
        inter_std_raw = float(np.nanstd(pm_betas_arr, ddof=1)) if n_models > 1 else float('nan')
        sigma_mmm_ea = float(np.nanmean(pm_sigmas_arr))
        sign_mmm = np.sign(mmm_beta_ea) if mmm_beta_ea != 0 else 0.0

        for r in per_rows:
            bb = r['beta_raw_native_eamean']
            ss = r['sigma_model_native_eamean']
            r['beta_std_sigma_mmm']   = bb / sigma_mmm_ea if sigma_mmm_ea and np.isfinite(sigma_mmm_ea) else float('nan')
            r['beta_std_sigma_model'] = bb / ss if ss and np.isfinite(ss) else float('nan')
            r['sign_vs_MMM'] = int(np.sign(bb) == sign_mmm) if np.isfinite(bb) else 0
            rows.append(r)

        mmm_b_std_mmm = mmm_beta_ea / sigma_mmm_ea if sigma_mmm_ea and np.isfinite(sigma_mmm_ea) else float('nan')
        inter_std_std = inter_std_raw / sigma_mmm_ea if sigma_mmm_ea and np.isfinite(sigma_mmm_ea) else float('nan')
        sign_agree = int(sum(r['sign_vs_MMM'] for r in per_rows))
        rows.append(dict(
            level='MMM', var=var, plev_hPa=plev_hPa, model='MMM', window=window,
            beta_raw_native_eamean=mmm_beta_ea,
            sigma_model_native_eamean=sigma_mmm_ea,
            beta_std_sigma_mmm=mmm_b_std_mmm,
            beta_std_sigma_model=mmm_b_std_mmm,
            inter_model_std_raw=inter_std_raw,
            inter_model_std_sigma_mmm=inter_std_std,
            sign_agreement=f'{sign_agree}/{n_models}',
            n_models=n_models, n_pool_members=n_pool,
        ))
        plev_str = f' @ {plev_hPa:.0f} hPa' if is_3d else ''
        print(f'  *** {var}{plev_str}: MMM EA-mean (native, scalar mean of {n_models}): '
              f'β_raw = {mmm_beta_ea:+.5e}/yr  '
              f'β/σ̄_MMM = {mmm_b_std_mmm:+.5f}/yr  '
              f'inter_std_raw = {inter_std_raw:+.5e}/yr  sign = {sign_agree}/{n_models}')


def process_var(var: str, window: str, rows: list,
                lsm_2deg: np.ndarray, models: List[str]) -> bool:
    is_3d = var in PLEV_3D_VARS
    print(f'\n=== A2 MMM {var}{" (3D plev19)" if is_3d else ""} (w{window}) ===')

    # collect per-model 2° + native EA-mean
    beta_2d_stack = []        # list of (lat, lon) or (plev, lat, lon)
    bm_2d_stack   = []        # list of (member, lat, lon) or (member, plev, lat, lon)
    sigma_2d_stack = []
    used_models   = []
    pm_native_betas: list = []
    pm_native_sigmas: list = []
    pm_native_plev: Optional[np.ndarray] = None
    lat_ref = lon_ref = plev_ref = None

    for model in models:
        beta_2d = load_2deg_beta(model, var, window)
        bm_2d   = load_2deg_beta_member(model, var, window)
        sigma_2d = load_2deg_sigma(model, var)
        if beta_2d is None or bm_2d is None or sigma_2d is None:
            print(f'  [miss] {model}: 2° cache missing — skip')
            continue
        if lat_ref is None:
            lat_ref = beta_2d['lat'].values
            lon_ref = beta_2d['lon'].values
            plev_ref = beta_2d['plev'].values if (is_3d and 'plev' in beta_2d.dims) else None

        beta_2d_stack.append(beta_2d.values)
        bm_2d_stack.append(bm_2d.values)
        sigma_2d_stack.append(sigma_2d.values)

        plev_hPa, beta_ea_native, sigma_ea_native = load_native_beta_eamean(
            model, var, window)
        if pm_native_plev is None and plev_hPa is not None:
            pm_native_plev = plev_hPa
        pm_native_betas.append(beta_ea_native)
        pm_native_sigmas.append(sigma_ea_native)

        used_models.append(model)
        if is_3d:
            print(f'  {model:18s}: 3D loaded, n_member = {bm_2d.shape[0]}, '
                  f'plev = {beta_2d.shape[0] if "plev" in beta_2d.dims else "?"}')
        else:
            print(f'  {model:18s}: native EA-mean β = {beta_ea_native:+.5e}/yr, '
                  f'σ_model = {sigma_ea_native:+.5e}, n_member = {bm_2d.shape[0]}')

    if not beta_2d_stack:
        print(f'  ! no models for {var}'); return False

    n_models = len(used_models)
    beta_arr  = np.stack(beta_2d_stack, axis=0)
    sigma_arr = np.stack(sigma_2d_stack, axis=0)

    mmm_beta = np.nanmean(beta_arr, axis=0)
    inter_model_std = np.nanstd(beta_arr, axis=0, ddof=1) if n_models > 1 \
                      else np.zeros_like(mmm_beta)
    sigma_mmm = np.nanmean(sigma_arr, axis=0)

    # paired t-test on member-pooled set
    pooled = np.concatenate([bm.astype(np.float64) for bm in bm_2d_stack], axis=0)
    n_pool = pooled.shape[0]
    mean_p = np.nanmean(pooled, axis=0)
    std_p  = np.nanstd(pooled, axis=0, ddof=1) if n_pool > 1 else np.full_like(mean_p, np.nan)
    se_p   = std_p / np.sqrt(n_pool)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_stat = np.where(se_p > 0, mean_p / se_p, 0.0)
    pvalue_pool = (2 * stats.t.sf(np.abs(t_stat), df=max(n_pool - 1, 1))).astype(np.float32)

    # save MMM β + inter_model_std + pvalue + σ̄_MMM
    os.makedirs(MMM_DIR, exist_ok=True)
    base_attrs = dict(
        var=var, window=window, n_models=n_models, n_pool_members=n_pool,
        models=','.join(used_models),
        path='A2_raw',
        sigma_method=('σ̄_MMM = mean across models of σ_model. σ_model = '
                      'mean across ssp370 members of per-member raw monthly std.'),
        ttest_method=('paired t-test on member-pooled β_member (N_pool members), '
                      'H0: mean=0 per grid, df=N-1.'),
    )
    if is_3d and plev_ref is not None:
        spatial_dims = ('plev', 'lat', 'lon')
        spatial_coords = {'plev': plev_ref, 'lat': lat_ref, 'lon': lon_ref}
    else:
        spatial_dims = ('lat', 'lon')
        spatial_coords = {'lat': lat_ref, 'lon': lon_ref}

    out_b = os.path.join(MMM_DIR, f'MMM_{var}_beta_forced_w{window}_2deg_raw.nc')
    xr.Dataset(
        {'beta_mmm': (spatial_dims, mmm_beta.astype(np.float32))},
        coords=spatial_coords,
        attrs=dict(base_attrs, units='raw / year'),
    ).to_netcdf(out_b, encoding={'beta_mmm': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
    print(f'  → {out_b}')

    out_s = os.path.join(MMM_DIR, f'MMM_{var}_inter_model_std_w{window}_2deg.nc')
    xr.Dataset(
        {'inter_model_std': (spatial_dims, inter_model_std.astype(np.float32))},
        coords=spatial_coords,
        attrs=dict(base_attrs, units='raw / year',
                   method='std across n_models of model-mean β_m'),
    ).to_netcdf(out_s, encoding={'inter_model_std': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
    print(f'  → {out_s}')

    out_p = os.path.join(MMM_DIR, f'MMM_{var}_pvalue_member_w{window}_2deg.nc')
    xr.Dataset(
        {'pvalue_member': (spatial_dims, pvalue_pool)},
        coords=spatial_coords,
        attrs=dict(base_attrs, units='1'),
    ).to_netcdf(out_p, encoding={'pvalue_member': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
    print(f'  → {out_p}')

    out_sb = os.path.join(MMM_DIR, f'MMM_{var}_sigma_bar_2deg.nc')
    xr.Dataset(
        {'sigma_bar_mmm': (spatial_dims, sigma_mmm.astype(np.float32))},
        coords=spatial_coords,
        attrs=dict(base_attrs, units='raw'),
    ).to_netcdf(out_sb, encoding={'sigma_bar_mmm': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
    print(f'  → {out_sb}')

    # csv rows (per-model + MMM, 3D 시 plev 별 row 분할)
    _emit_eamean_rows(rows, var, window, used_models,
                      pm_native_plev, pm_native_betas, pm_native_sigmas, n_pool)
    return True


def evaluate_pass_fail(rows: list) -> Dict[str, dict]:
    df = pd.DataFrame(rows)
    mmm = df[df['level'] == 'MMM'].set_index('var')
    out = {}
    for var, rule in RULES.items():
        if var not in mmm.index:
            out[var] = {'value': None, 'rule': rule, 'verdict': 'NO_DATA'}
            continue
        v = float(mmm.loc[var, 'beta_raw_native_eamean'])
        if rule == '>0':
            verdict = 'PASS' if v > 0 else 'FAIL'
        elif rule == '<0':
            verdict = 'PASS' if v < 0 else 'FAIL'
        else:
            verdict = 'UNKNOWN'
        out[var] = {'value': v, 'rule': rule, 'verdict': verdict}
    return out


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', default='2035-2049',
                    help='Trend window "YYYY-YYYY" (default 2035-2049)')
    ap.add_argument('--tier', type=int, choices=[1, 2], default=None,
                    help='Restrict var × model set: Tier 1 (9 모델 × Tier 1 변수) '
                         '또는 Tier 2 (8 모델 × Tier 2 변수, MIROC6 제외).')
    ap.add_argument('--var', choices=list(SAN_VARS),
                    help='Single variable (override tier/sweep)')
    args = ap.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(MMM_DIR, exist_ok=True)

    if args.tier == 1:
        target_vars = list(TIER1_VARS); target_models = list(SAN_MODELS)
        csv_suffix = '_raw'
    elif args.tier == 2:
        target_vars = list(TIER2_VARS); target_models = list(TIER2_MODELS)
        csv_suffix = '_tier2_raw'
    else:
        target_vars = list(SAN_VARS); target_models = list(SAN_MODELS)
        csv_suffix = '_raw'

    if args.var:
        target_vars = [args.var]
        # var 단일 선택 시 tier 추정으로 모델 set 정함
        if args.var in TIER2_VARS and args.tier != 1:
            target_models = list(TIER2_MODELS)

    # ERA5 lsm on 2° (sanity cross-check + σ̄_MMM EA-mean)
    dst_lat = np.arange(-89, 90, 2.0)
    dst_lon = np.arange(1, 360, 2.0)
    print('regrid ERA5 lsm → 2° (conservative) ...')
    lsm_2deg = regrid_lsm(dst_lat, dst_lon, method='conservative')
    print(f'  lsm_2deg shape = {lsm_2deg.shape}, land frac = {lsm_2deg.mean():.3f}')
    print(f'targets: {len(target_vars)} vars × {len(target_models)} models')

    rows: list = []
    t0 = time.time()
    for var in target_vars:
        process_var(var, args.window, rows, lsm_2deg, target_models)

    df = pd.DataFrame(rows)
    csv_p = os.path.join(CACHE_DIR,
                         f'step_R7_sanity_pass_fail_2deg_w{args.window}{csv_suffix}.csv')
    df.to_csv(csv_p, index=False)
    print(f'\nsaved → {csv_p}')

    # Pass/fail (Tier 1 RULES 한정)
    print('\n=== A2 Sanity verdict (Tier 1 rules only) ===')
    pf = evaluate_pass_fail(rows)
    print(f'  {"var":12s} {"MMM EA β_raw":>16s}  rule    verdict')
    for var, r in pf.items():
        v_str = f'{r["value"]:+.4e}/yr' if r['value'] is not None else '---'
        print(f'  {var:12s} {v_str:>16s}  {r["rule"]:5s}   {r["verdict"]}')

    n_pass = sum(1 for v in pf.values() if v['verdict'] == 'PASS')
    print(f'\nTier 1 rules pass: {n_pass}/{len(pf)}')
    print(f'\n[R7sc A2] elapsed {(time.time() - t0):.1f}s')


if __name__ == '__main__':
    main()
