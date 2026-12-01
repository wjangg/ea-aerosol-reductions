"""
step_R7sa_per_model_forced_beta.py
==================================
RAMIP Sanity Check Step 2 — per-model native-grid forced β (**A2 path, raw 단위**).

handoff (2026-04-29 settled) §2.1, §2.5:
  - σ-standardize 단계 제거. β 는 raw 단위로 끝까지 (K/yr, %/yr, kg/kg/yr, 1/yr).
  - σ̄ 환산은 figure/summary 단계 (R7sd) 에서만 적용.

handoff §2.6, §2.7 + brainstorming 결정 #3 (전처리 분리):
  - 본 스크립트의 입력은 **prepro/ramip/build_ensmean_ensemble.py** 가 미리 만든
    ensmean.nc / ensemble.nc (native, raw 단위, JJA).
  - raw RAMIP nc 직접 read 안 함. 모든 멤버 stack / JJA 추출 / member 검증은
    build_ensmean_ensemble.py 가 처리 완료.

흐름
----
  1. ensmean.nc(ssp), ensmean.nc(eas), ensemble.nc(ssp), ensemble.nc(eas) load.
  2. forced_ts = ensmean(eas) − ensmean(ssp)              (raw 단위, on-the-fly)
  3. β_forced = OLS trend on window (default 2035-2049)
                → (lat, lon) raw unit / yr
  4. **per-member forced β** (paired t-test 입력, handoff §2.5):
     forced_member(m) = TS(eas, m) − ens-mean(ssp)         (ensemble.nc 에서)
     β_member(m)      = OLS(forced_member m) on window
     → (n_eas, lat, lon) raw unit / yr
  5. σ_model: per-member raw monthly std (35yr) of ssp ensemble → ens-mean
     → (3, lat, lon) raw unit. σ̄_MMM 산출 입력 (R7sc).

Output (`/geodata3/ginseng15/compound/ramip/jja/`)
--------------------------------------------------
  <model>_<var>_beta_forced_w<window>_native_raw.nc          beta(lat, lon), pvalue(lat, lon)
  <model>_<var>_beta_member_forced_w<window>_native_raw.nc   beta_member(member, lat, lon)
  <model>_<var>_clim_sigma_native.nc                         sigma_bar(month, lat, lon)

CLI
---
  conda activate p3.11_cpu
  python step_R7sa_per_model_forced_beta.py                      # 7 model × 4 var = 28 unit
  python step_R7sa_per_model_forced_beta.py --model UKESM1-0-LL
  python step_R7sa_per_model_forced_beta.py --var hus19
  python step_R7sa_per_model_forced_beta.py --window 2035-2049
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Tuple

import numpy as np
import xarray as xr
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMPOUND = os.path.dirname(_HERE)

# Cache root (build_ensmean_ensemble 출력)
CACHE_JJA_ROOT = '/geodata3/ginseng15/compound/ramip/cache_jja'
OUT_DIR        = '/geodata3/ginseng15/compound/ramip/jja'

# Tier 1 sanity 변수 — q2m_derived 추가 (handoff §3 작업 1, ERA5 q2m 정합).
# hus19 (q@925) SI robustness, pr 추가 (Samset Fig 5 wettening 정합).
TIER1_VARS = ('tas', 'hurs', 'od550aer', 'hus19', 'q2m_derived', 'pr')

# Tier 2 변수 (handoff §3.3 작업 6, 2026-05-03 round 4):
#   2D APmon (8): psl, hfls, hfss, rsds, rsdscs, clt, evspsbl, ts
#   3D APmon plev19 (5): ta, ua19, va19, wap, zg — plev 차원 보존, OLS β/grid/plev
TIER2_VARS = ('psl', 'hfls', 'hfss', 'rsds', 'rsdscs', 'clt', 'evspsbl', 'ts',
              'ta', 'ua19', 'va19', 'wap', 'zg')

SAN_VARS = TIER1_VARS + TIER2_VARS

# 9 model (Tier 1) — MIROC6 Tier 2 미다운로드 (handoff §3.3.0.1) → Tier 2 sweep 시
# 8 모델 set (TIER2_MODELS).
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

# raw unit per variable (forced β 단위 = unit/yr)
RAW_UNITS = {
    'tas':          'K',
    'hurs':         '%',
    'od550aer':     '1',
    'hus19':        'kg kg-1',
    'q2m_derived':  'kg kg-1',
    'pr':           'kg m-2 s-1',
    # Tier 2 2D
    'psl':          'Pa',
    'hfls':         'W m-2',
    'hfss':         'W m-2',
    'rsds':         'W m-2',
    'rsdscs':       'W m-2',
    'clt':          '%',
    'evspsbl':      'kg m-2 s-1',
    'ts':           'K',
    # Tier 2 3D plev19
    'ta':           'K',
    'ua19':         'm s-1',
    'va19':         'm s-1',
    'wap':          'Pa s-1',
    'zg':           'm',
}

# 3D 변수: plev 차원 보존, OLS β / per-member β 산출 시 plev 별로 broadcasting
PLEV_3D_VARS = {'ta', 'ua19', 'va19', 'wap', 'zg'}

# build_ensmean_ensemble 와 일관 — 변경 X
YEAR_BASE_START, YEAR_BASE_END = 2015, 2049
DEFAULT_WINDOW = '2035-2049'
JJA_MONTHS = (6, 7, 8)


# -----------------------------------------------------------------------------
def cache_path(model: str, exp: str, kind: str, var: str) -> str:
    """build_ensmean_ensemble.py 출력 경로."""
    return os.path.join(CACHE_JJA_ROOT, model,
                        f'{exp}_{kind}_{var}_jja.nc')


def beta_ols_window(forced_ts: np.ndarray, w_start: int,
                    w_end: int) -> Tuple[np.ndarray, np.ndarray]:
    """OLS β over [w_start..w_end] inclusive (JJA monthly samples) per grid.

    Parameters
    ----------
    forced_ts : (year=35, month=3, [plev,] lat, lon) raw unit, year corresponds to
                YEAR_BASE_START..YEAR_BASE_END. plev dim 은 3D 변수 (ta/ua19/va19/
                wap/zg) 시에만 존재.

    Returns
    -------
    beta, pvalue : ([plev,] lat, lon) raw unit / yr
    """
    yrs = np.arange(YEAR_BASE_START, YEAR_BASE_END + 1)
    sel = (yrs >= w_start) & (yrs <= w_end)
    sub = forced_ts[sel]                                   # (n_w, 3, [plev,] lat, lon)

    n_y = sub.shape[0]; n_m = sub.shape[1]
    spatial_shape = sub.shape[2:]                          # (lat, lon) or (plev, lat, lon)
    t = np.empty(n_y * n_m, dtype=np.float64)
    for iy in range(n_y):
        for im, mo in enumerate(JJA_MONTHS):
            t[iy * n_m + im] = (w_start + iy) + (mo - 6) / 12.0
    flat = sub.reshape(n_y * n_m, *spatial_shape).astype(np.float64)

    n = len(t)
    dt = t - t.mean()
    S_tt = (dt ** 2).sum()
    # broadcasting: dt 를 spatial_shape 길이만큼 마지막에 None 추가
    dt_b = dt.reshape((-1,) + (1,) * len(spatial_shape))
    y_bar = flat.mean(axis=0)
    dY = flat - y_bar
    beta = (dt_b * dY).sum(axis=0) / S_tt
    yhat = y_bar + beta * dt_b
    resid = flat - yhat
    ssr = (resid ** 2).sum(axis=0)
    df = n - 2
    sigma2 = ssr / df
    se = np.sqrt(sigma2 / S_tt)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_stat = np.where(se > 0, beta / se, 0.0)
    pvalue = 2 * stats.t.sf(np.abs(t_stat), df=df)
    return beta.astype(np.float32), pvalue.astype(np.float32)


def beta_per_member(forced_ts_member: np.ndarray, w_start: int,
                    w_end: int) -> np.ndarray:
    """Per-member OLS β over window.

    Parameters
    ----------
    forced_ts_member : (n_member, year=35, month=3, [plev,] lat, lon)

    Returns
    -------
    beta_m : (n_member, [plev,] lat, lon) raw unit / yr
    """
    n_mem = forced_ts_member.shape[0]
    # 첫 멤버로 spatial shape 확정
    beta_first, _ = beta_ols_window(forced_ts_member[0], w_start, w_end)
    out = np.empty((n_mem,) + beta_first.shape, dtype=np.float32)
    out[0] = beta_first
    for im in range(1, n_mem):
        beta_im, _ = beta_ols_window(forced_ts_member[im], w_start, w_end)
        out[im] = beta_im
    return out


# -----------------------------------------------------------------------------
def process_model_var(model: str, var: str, window: str) -> bool:
    print(f'\n=== {model:18s} / {var}  (window {window}, A2 raw) ===')
    out_b   = os.path.join(OUT_DIR, f'{model}_{var}_beta_forced_w{window}_native_raw.nc')
    out_bm  = os.path.join(OUT_DIR, f'{model}_{var}_beta_member_forced_w{window}_native_raw.nc')
    out_c   = os.path.join(OUT_DIR, f'{model}_{var}_clim_sigma_native.nc')
    if os.path.exists(out_b) and os.path.exists(out_bm):
        print(f'  [skip] {os.path.basename(out_b)} + member 이미 존재')
        return True
    w_start, w_end = (int(x) for x in window.split('-'))

    # locate cache (build_ensmean_ensemble 출력)
    p_em_ssp = cache_path(model, 'ssp370',           'ensmean',  var)
    p_em_eas = cache_path(model, 'ssp370-eas126aer', 'ensmean',  var)
    p_es_ssp = cache_path(model, 'ssp370',           'ensemble', var)
    p_es_eas = cache_path(model, 'ssp370-eas126aer', 'ensemble', var)

    missing = [p for p in [p_em_ssp, p_em_eas, p_es_ssp, p_es_eas]
               if not os.path.exists(p)]
    if missing:
        print(f'  ! missing cache:')
        for m in missing:
            print(f'    {m}')
        print(f'  → run prepro/ramip/build_ensmean_ensemble.py first')
        return False

    # load ensmean (year, month, [plev,] lat, lon)
    ds_em_ssp = xr.open_dataset(p_em_ssp); ens_ssp = ds_em_ssp[var].values
    lat_ref = ds_em_ssp['lat'].values
    lon_ref = ds_em_ssp['lon'].values
    has_plev = ('plev' in ds_em_ssp.dims) and (var in PLEV_3D_VARS)
    plev_ref = ds_em_ssp['plev'].values if has_plev else None
    n_ssp_em = int(ds_em_ssp.attrs.get('n_members', 0))
    ds_em_ssp.close()

    ds_em_eas = xr.open_dataset(p_em_eas); ens_eas = ds_em_eas[var].values
    n_eas_em = int(ds_em_eas.attrs.get('n_members', 0))
    ds_em_eas.close()

    # load ensemble (member, year, month, [plev,] lat, lon)
    ds_es_ssp = xr.open_dataset(p_es_ssp); arr_ssp = ds_es_ssp[var].values
    n_ssp = int(ds_es_ssp.sizes['member'])
    ds_es_ssp.close()

    ds_es_eas = xr.open_dataset(p_es_eas); arr_eas = ds_es_eas[var].values
    n_eas = int(ds_es_eas.sizes['member'])
    ds_es_eas.close()

    print(f'  cache loaded: ensmean shape {ens_ssp.shape}, '
          f'ensemble shape ssp{arr_ssp.shape} eas{arr_eas.shape}')
    print(f'  n_members ssp/eas = {n_ssp}/{n_eas} '
          f'(ensmean attrs: {n_ssp_em}/{n_eas_em})')
    if has_plev:
        print(f'  plev levels = {plev_ref.size} (Pa: {plev_ref[0]:.0f} → {plev_ref[-1]:.0f})')

    # σ_model: ssp 멤버별 raw monthly std (35yr) → ens-mean
    # ssp shape (n_ssp, year, month, [plev,] lat, lon) → std along year → (n_ssp, 3, [plev,] lat, lon)
    sigma_mem = np.std(arr_ssp, axis=1, ddof=1)
    sigma_bar = sigma_mem.mean(axis=0)                     # (3, [plev,] lat, lon)
    sigma_bar = np.where(sigma_bar > 0, sigma_bar, np.nan).astype(np.float32)

    # forced response (raw 단위) — A2 path
    forced_ts = ens_eas - ens_ssp                          # (35, 3, [plev,] lat, lon)
    beta, pval = beta_ols_window(forced_ts, w_start, w_end)

    # per-member forced β (paired t-test 입력)
    # forced_member(m) = TS(eas, m) − ens-mean(ssp). EC-Earth3 pair-mismatch 호환.
    forced_ts_member = arr_eas - ens_ssp[None, ...]        # (n_eas, 35, 3, [plev,] lat, lon)
    beta_member = beta_per_member(forced_ts_member, w_start, w_end)

    raw_unit = RAW_UNITS.get(var, '?')
    base_attrs = dict(
        model=model, variable=var,
        trend_window=window,
        method=(f'A2 raw forced β = OLS trend of (ens(eas)-ens(ssp)) on {window} '
                f'JJA monthly (15yr × 3mo = 45 sample). σ-standardize OFF.'),
        baseline_window=f'{YEAR_BASE_START}-{YEAR_BASE_END}',
        n_ssp=n_ssp, n_eas=n_eas,
        units=f'{raw_unit} / year',
        path='A2',
        cache_root=CACHE_JJA_ROOT,
        created_by='step_R7sa_per_model_forced_beta.py',
    )

    os.makedirs(OUT_DIR, exist_ok=True)

    # 동적 dim/coord — plev 차원은 3D 변수만 보존
    if has_plev:
        b_dims  = ('plev', 'lat', 'lon')
        bm_dims = ('member', 'plev', 'lat', 'lon')
        c_dims  = ('month', 'plev', 'lat', 'lon')
        b_coords  = {'plev': plev_ref, 'lat': lat_ref, 'lon': lon_ref}
        bm_coords = {'member': np.arange(beta_member.shape[0], dtype=np.int32),
                     'plev': plev_ref, 'lat': lat_ref, 'lon': lon_ref}
        c_coords  = {'month': list(JJA_MONTHS), 'plev': plev_ref,
                     'lat': lat_ref, 'lon': lon_ref}
    else:
        b_dims  = ('lat', 'lon')
        bm_dims = ('member', 'lat', 'lon')
        c_dims  = ('month', 'lat', 'lon')
        b_coords  = {'lat': lat_ref, 'lon': lon_ref}
        bm_coords = {'member': np.arange(beta_member.shape[0], dtype=np.int32),
                     'lat': lat_ref, 'lon': lon_ref}
        c_coords  = {'month': list(JJA_MONTHS), 'lat': lat_ref, 'lon': lon_ref}

    enc_b = {'beta': {'zlib': True, 'complevel': 4, 'dtype': 'float32'},
             'pvalue': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    xr.Dataset(
        {'beta':   (b_dims, beta),
         'pvalue': (b_dims, pval)},
        coords=b_coords,
        attrs=base_attrs,
    ).to_netcdf(out_b, encoding=enc_b)
    print(f'  → {out_b}')

    enc_bm = {'beta_member': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    bm_attrs = dict(base_attrs,
                    method=(f'per-member raw forced β = OLS trend of '
                            f'(TS(eas, m) − ens-mean(ssp)) on {window} JJA monthly. '
                            f'paired t-test (R7sc) 입력.'),
                    baseline='ens-mean(ssp370) of n_ssp members')
    xr.Dataset(
        {'beta_member': (bm_dims, beta_member)},
        coords=bm_coords,
        attrs=bm_attrs,
    ).to_netcdf(out_bm, encoding=enc_bm)
    print(f'  → {out_bm}')

    if not os.path.exists(out_c):
        ds_c = xr.Dataset(
            {'sigma_bar': (c_dims, sigma_bar)},
            coords=c_coords,
            attrs=dict(base_attrs, units=raw_unit,
                       method=('σ_model = mean across ssp370 members of per-member '
                               f'raw monthly std (no detrend) over '
                               f'{YEAR_BASE_START}-{YEAR_BASE_END}.')),
        )
        enc_c = {'sigma_bar': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
        ds_c.to_netcdf(out_c, encoding=enc_c)
        print(f'  → {out_c}')
    else:
        print(f'  [skip clim_sigma] {os.path.basename(out_c)} 이미 존재')

    print(f'  shape lat={lat_ref.size} lon={lon_ref.size}'
          f'{f" plev={plev_ref.size}" if has_plev else ""}, '
          f'β finite frac = {np.isfinite(beta).mean()*100:.1f}%, '
          f'β_global mean = {np.nanmean(beta):+.5e} {raw_unit}/yr, '
          f'β_member shape = {beta_member.shape}')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(SAN_MODELS),
                    help='Single model')
    ap.add_argument('--var', choices=list(SAN_VARS),
                    help='Single variable')
    ap.add_argument('--tier', type=int, choices=[1, 2], default=None,
                    help='Restrict var × model set: Tier 1 (9 모델 × Tier 1 변수) '
                         '또는 Tier 2 (8 모델 × Tier 2 변수, MIROC6 제외).')
    ap.add_argument('--window', default=DEFAULT_WINDOW,
                    help='Trend OLS window "YYYY-YYYY" (default 2035-2049)')
    args = ap.parse_args()

    if args.tier == 1:
        default_vars = list(TIER1_VARS); default_models = list(SAN_MODELS)
    elif args.tier == 2:
        default_vars = list(TIER2_VARS); default_models = list(TIER2_MODELS)
    else:
        default_vars = list(SAN_VARS); default_models = list(SAN_MODELS)

    target_models = [args.model] if args.model else default_models
    target_vars   = [args.var]   if args.var   else default_vars

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    n_ok = 0; n_fail = 0
    for model in target_models:
        for var in target_vars:
            ok = process_model_var(model, var, args.window)
            if ok: n_ok += 1
            else:  n_fail += 1
    print(f'\n[R7sa] elapsed {(time.time() - t0) / 60:.1f} min  '
          f'ok={n_ok}  fail={n_fail}  window={args.window}  path=A2_raw')


if __name__ == '__main__':
    main()
