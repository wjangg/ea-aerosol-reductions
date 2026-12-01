#!/usr/bin/env python
"""compute_q2m_for_ramip_ps.py — RAMIP q2m 재계산, p = ps(APmon, 같은 달·격자·멤버) (2026-09-04)

원본 compound/prepro/compute_q2m_for_ramip.py 는 p = 1013.25 hPa 고정. 여기서는
    q2m_ps = 0.622 e / (ps_hPa − 0.378 e),  e = (hurs/100)·6.112·exp(17.67 T_C/(T_C+243.5))
멤버 집합·순서 = cache_jja ensemble tas/hurs 의 attrs['members'] 그대로(9모델 × 2실험 × 10멤버).
ps 는 prepro/ramip/build_ensmean_ensemble.find_member_files/load_member_jja 로 같은 규칙
(첫 grid·최신 version, 2015–2049 JJA)으로 읽고, 격자 일치를 검사한다.

출력 (원 캐시와 같은 구조, 원 캐시는 건드리지 않음)
  /geodata3/ginseng15/part1_compound/ramip_q2m_ps/<model>/<exp>_ensemble_q2m_ps_jja.nc  (member,year,month,lat,lon)
  /geodata3/ginseng15/part1_compound/ramip_q2m_ps/<model>/<exp>_ensmean_q2m_ps_jja.nc   (year,month,lat,lon)
  /geodata3/ginseng15/part1_compound/ramip_q2m_ps/<model>/<exp>_ensmean_ps_jja.nc       (게이트용 ps 앙상블 평균, Pa)
실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python compute_q2m_for_ramip_ps.py [--model M]
"""
from __future__ import annotations
import argparse, os, sys, time
sys.dont_write_bytecode = True
import numpy as np
import xarray as xr

COMPOUND = '/home/ginseng15/task2/script-01/compound'
sys.path.insert(0, f'{COMPOUND}/prepro/ramip'); sys.path.insert(0, f'{COMPOUND}/prepro')
import build_ensmean_ensemble as be            # noqa: E402  find_member_files, load_member_jja
from compute_q2m_for_ramip import MODELS, EXPS, CACHE_JJA_ROOT, bolton_q2m   # noqa: E402

OUT_ROOT = '/geodata3/ginseng15/part1_compound/ramip_q2m_ps'
VAR = 'q2m_ps'


def out_path(model, exp, kind, var=VAR):
    return f'{OUT_ROOT}/{model}/{exp}_{kind}_{var}_jja.nc'


def derive_one(model, exp):
    o_es, o_em = out_path(model, exp, 'ensemble'), out_path(model, exp, 'ensmean')
    o_ps = out_path(model, exp, 'ensmean', 'ps')
    if all(os.path.exists(p) for p in (o_es, o_em, o_ps)):
        return f'SKIP {model}/{exp} (exists)'
    ds_t = xr.open_dataset(f'{CACHE_JJA_ROOT}/{model}/{exp}_ensemble_tas_jja.nc')
    ds_h = xr.open_dataset(f'{CACHE_JJA_ROOT}/{model}/{exp}_ensemble_hurs_jja.nc')
    mems = ds_t.attrs['members'].split(',')
    assert mems == ds_h.attrs['members'].split(','), 'tas/hurs member mismatch'
    lat, lon = ds_t['lat'].values, ds_t['lon'].values
    tas = ds_t['tas'].values.astype(np.float64); hurs = ds_h['hurs'].values.astype(np.float64)
    assert tas.shape == hurs.shape

    ps_list = []
    for mem in mems:
        files = be.find_member_files(model, exp, mem, 'ps')
        if not files:
            raise FileNotFoundError(f'{model}/{exp}/{mem}: ps missing')
        arr, plat, plon, _ = be.load_member_jja(files, 'ps')
        assert arr.shape == tas.shape[1:], f'{mem}: ps shape {arr.shape} vs tas {tas.shape[1:]}'
        assert np.allclose(plat, lat, atol=1e-5) and np.allclose(plon, lon, atol=1e-5), f'{mem}: ps grid mismatch'
        ps_list.append(arr)
        print(f'    {mem}: ps ok, finite {np.isfinite(arr).mean()*100:.1f}%', flush=True)
    ps = np.stack(ps_list, 0).astype(np.float64)                # Pa, (member,year,month,lat,lon)
    q = bolton_q2m(tas, hurs, ps / 100.0).astype(np.float32)

    attrs = dict(ds_t.attrs); attrs.update(variable=VAR, units='kg kg-1',
        derived_from='tas + hurs + ps (Bolton 1980, p = ps same month/grid/member)',
        formula='q = 0.622 e/(ps_hPa - 0.378 e); e = (hurs/100) 6.112 exp(17.67 T_C/(T_C+243.5)); T_C = tas - 273.15',
        created_by='wrapup/subtasks/q2m_sp_ramip/compute_q2m_for_ramip_ps.py',
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    es_dims = ds_t['tas'].dims; em_dims = es_dims[1:]
    coords = {d: ds_t[d] for d in es_dims}
    enc = lambda v: {v: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
    os.makedirs(os.path.dirname(o_es), exist_ok=True)
    xr.Dataset({VAR: (es_dims, q)}, coords=coords, attrs=attrs).to_netcdf(o_es, encoding=enc(VAR))
    xr.Dataset({VAR: (em_dims, q.mean(0))}, coords={d: ds_t[d] for d in em_dims}, attrs=attrs).to_netcdf(o_em, encoding=enc(VAR))
    a_ps = dict(attrs, variable='ps', units='Pa', derived_from='APmon ps ensemble mean (same members)')
    xr.Dataset({'ps': (em_dims, ps.mean(0).astype(np.float32))}, coords={d: ds_t[d] for d in em_dims}, attrs=a_ps).to_netcdf(o_ps, encoding=enc('ps'))
    ds_t.close(); ds_h.close()
    return (f'OK   {model}/{exp} n={len(mems)} shape={q.shape} q mean={np.nanmean(q):.4e} '
            f'ps mean={ps.mean()/100:.1f} hPa')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', choices=MODELS)
    a = ap.parse_args()
    t0 = time.time()
    for md in ([a.model] if a.model else MODELS):
        for exp in EXPS:
            print(f'=== {md} / {exp} ===', flush=True)
            try:
                print(derive_one(md, exp), flush=True)
            except Exception as e:      # noqa: BLE001
                print(f'FAIL {md}/{exp}: {e!r}', flush=True)
    print(f'elapsed {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
