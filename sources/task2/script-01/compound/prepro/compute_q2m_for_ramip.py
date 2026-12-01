"""
compute_q2m_for_ramip.py
========================
RAMIP monthly tas + hurs (JJA cache) → q2m_derived (Bolton 1980, p=1013.25 hPa fixed).

handoff §3 작업 1 / `plan/checklist_ramip_q2m_derived.md` 명세:
  - 목적: ERA5 R58b (q2m, Bolton-derived) 와 RAMIP MMM 간 vertical level mismatch 해소.
  - 동일 공식, 동일 표면압 가정으로 ERA5 와 perfect parallel.

공식 (ERA5 의 compute_2m_q_from_d2m.py 와 mathematically equivalent path):
    T_C = tas - 273.15                                          # K → °C
    e_sat = 6.112 * exp(17.67 * T_C / (T_C + 243.5))            # sat. vapor pressure (hPa)
    e   = (hurs / 100) * e_sat                                  # actual vapor pressure (hPa)
    p   = 1013.25 hPa (표면압 근사, ERA5 와 동일 처리)
    q2m_derived = 0.622 * e / (p - 0.378 * e)                   # kg/kg

ERA5 path: e = e_sat(d2m)        (이미 actual vapor pressure)
RAMIP path: e = (hurs/100) * e_sat(tas)
두 path 모두 같은 actual vapor pressure → 같은 q2m, 입력 가용성 차이만.

입력
----
/geodata3/ginseng15/compound/ramip/cache_jja/<model>/<exp>_<kind>_{tas,hurs}_jja.nc
  exp ∈ {ssp370, ssp370-eas126aer},  kind ∈ {ensmean, ensemble}
  tas: K, hurs: %, dims = (year, month, lat, lon) for ensmean,
                          (member, year, month, lat, lon) for ensemble.

출력
----
/geodata3/ginseng15/compound/ramip/cache_jja/<model>/<exp>_<kind>_q2m_derived_jja.nc
  q2m_derived: kg/kg, 동일 dims/coords.

- skip-if-exists (재실행 안전)
- vectorized numpy, 차원 broadcasting 자동
- 멤버 차원 보존
- attrs 에 method 명시: 'Bolton 1980, p=1013.25 hPa fixed (ERA5 parallel)'

CLI
---
  conda activate p3.11_cpu
  python compute_q2m_for_ramip.py
  python compute_q2m_for_ramip.py --model UKESM1-0-LL
  python compute_q2m_for_ramip.py --exp ssp370 --kind ensmean
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np
import xarray as xr

CACHE_JJA_ROOT = '/geodata3/ginseng15/compound/ramip/cache_jja'

# 9 model — Tier 1 다운로드 완료
MODELS = (
    'UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM',
    'MRI-ESM2-0', 'GISS-E2-1-G', 'CNRM-ESM2-1',
    'MIROC6', 'EC-Earth3-AerChem',
)

EXPS = ('ssp370', 'ssp370-eas126aer')
KINDS = ('ensmean', 'ensemble')

P_SFC_HPA = 1013.25   # ERA5 와 동일 표면압 가정
TARGET_VAR = 'q2m_derived'


def cache_path(model: str, exp: str, kind: str, var: str) -> str:
    return os.path.join(CACHE_JJA_ROOT, model, f'{exp}_{kind}_{var}_jja.nc')


def bolton_q2m(tas_k: np.ndarray, hurs_pct: np.ndarray,
               p_hpa: float = P_SFC_HPA) -> np.ndarray:
    """tas (K) + hurs (%) → q2m (kg/kg), Bolton 1980 + p fixed."""
    t_c = tas_k - 273.15
    e_sat = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))           # hPa
    e = (hurs_pct / 100.0) * e_sat                                # hPa
    return 0.622 * e / (p_hpa - 0.378 * e)


def derive_one(model: str, exp: str, kind: str) -> str:
    """Compute q2m_derived for one (model, exp, kind) and write nc.

    Returns status string for log.
    """
    out_p = cache_path(model, exp, kind, TARGET_VAR)
    if os.path.exists(out_p):
        return f'SKIP   {os.path.basename(out_p)} (exists)'

    t_p = cache_path(model, exp, kind, 'tas')
    h_p = cache_path(model, exp, kind, 'hurs')
    if not (os.path.exists(t_p) and os.path.exists(h_p)):
        return f'MISS   {model}/{exp}/{kind}: tas or hurs cache missing'

    ds_t = xr.open_dataset(t_p)
    ds_h = xr.open_dataset(h_p)

    if 'tas' not in ds_t.data_vars or 'hurs' not in ds_h.data_vars:
        ds_t.close(); ds_h.close()
        return f'BAD    {model}/{exp}/{kind}: var name mismatch'

    if ds_t['tas'].shape != ds_h['hurs'].shape:
        ds_t.close(); ds_h.close()
        return f'BAD    {model}/{exp}/{kind}: shape mismatch ' \
               f'tas {ds_t["tas"].shape} vs hurs {ds_h["hurs"].shape}'

    # coord check (same dims, same lat/lon)
    for d in ('lat', 'lon'):
        if not np.allclose(ds_t[d].values, ds_h[d].values):
            ds_t.close(); ds_h.close()
            return f'BAD    {model}/{exp}/{kind}: coord {d} mismatch'

    tas_v = ds_t['tas'].values.astype(np.float64)
    hurs_v = ds_h['hurs'].values.astype(np.float64)

    q_v = bolton_q2m(tas_v, hurs_v, P_SFC_HPA).astype(np.float32)

    # build output DataArray with same dims/coords/attrs as tas
    src = ds_t['tas']
    base_attrs = dict(ds_t.attrs)
    base_attrs.pop('variable', None)

    q_da = xr.DataArray(
        q_v, dims=src.dims,
        coords={d: src[d] for d in src.dims},
        name=TARGET_VAR,
        attrs={
            'long_name': '2m specific humidity (Bolton 1980 from tas + hurs)',
            'units': 'kg kg-1',
            'method': 'Bolton 1980, p=1013.25 hPa fixed (ERA5 parallel)',
            'formula': (
                'q = 0.622 * e / (1013.25 - 0.378 * e); '
                'e = (hurs/100) * 6.112 * exp(17.67 * T_C / (T_C + 243.5)); '
                'T_C = tas - 273.15'
            ),
            'reference': 'Bolton 1980, MWR, 108, 1046-1053',
            'source_tas': t_p,
            'source_hurs': h_p,
        },
    )

    ds_out = q_da.to_dataset()
    ds_out.attrs.update(base_attrs)
    ds_out.attrs.update({
        'variable': TARGET_VAR,
        'derived_from': 'tas + hurs (Bolton 1980, p=1013.25 hPa fixed)',
        'created_by': 'compound/prepro/compute_q2m_for_ramip.py',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'units': 'kg kg-1',
    })

    enc = {TARGET_VAR: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    ds_out.to_netcdf(out_p, encoding=enc)

    finite = np.isfinite(q_v)
    qmin = float(np.nanmin(q_v)); qmax = float(np.nanmax(q_v))
    qmean = float(np.nanmean(q_v))
    msg = (f'OK     {os.path.basename(out_p)}  '
           f'shape={q_v.shape}  '
           f'q min={qmin:.5e} max={qmax:.5e} mean={qmean:.5e} kg/kg  '
           f'finite_frac={finite.mean()*100:.1f}%')

    ds_t.close(); ds_h.close()
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(MODELS),
                    help='Single model; default = all 9 models')
    ap.add_argument('--exp', choices=list(EXPS),
                    help='Single experiment; default = both ssp370 and eas126aer')
    ap.add_argument('--kind', choices=list(KINDS),
                    help='Single kind (ensmean / ensemble); default = both')
    args = ap.parse_args()

    target_models = [args.model] if args.model else list(MODELS)
    target_exps = [args.exp] if args.exp else list(EXPS)
    target_kinds = [args.kind] if args.kind else list(KINDS)

    print(f'[q2m_derived] models={target_models}')
    print(f'              exps={target_exps}  kinds={target_kinds}')
    print(f'              p_sfc={P_SFC_HPA} hPa (Bolton 1980)')
    print(f'              cache_root={CACHE_JJA_ROOT}\n')

    t0 = time.time()
    n_ok = n_skip = n_miss = n_fail = 0
    for model in target_models:
        for exp in target_exps:
            for kind in target_kinds:
                try:
                    msg = derive_one(model, exp, kind)
                except Exception as e:  # noqa: BLE001
                    msg = f'FAIL   {model}/{exp}/{kind}: {e!r}'
                    n_fail += 1
                else:
                    head = msg[:6].strip()
                    if   head == 'OK':   n_ok += 1
                    elif head == 'SKIP': n_skip += 1
                    elif head == 'MISS': n_miss += 1
                    else:                n_fail += 1
                print(msg)
                sys.stdout.flush()

    print(f'\n[q2m_derived] elapsed {(time.time() - t0):.1f}s  '
          f'ok={n_ok}  skip={n_skip}  miss={n_miss}  fail={n_fail}  '
          f'(target {len(target_models)*len(target_exps)*len(target_kinds)} unit)')


if __name__ == '__main__':
    main()
