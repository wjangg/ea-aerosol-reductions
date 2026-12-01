#!/usr/bin/env python
"""
build_dsst_tos.py — RAMIP ΔSST를 tos(OPmon) 기준으로 재산출 (2026-08-21)
=============================================================================
build_dsst.py(ts 기반)와 동일 컨벤션, 차이만 명시:
  - 변수 ts(APmon) → tos(OPmon, 해양 원 격자, °C)
  - 모델 9 → 8 (CESM2는 RAMIP 해양 출력 없음)
  - 2D 곡선격자(UKESM·CanESM·NorESM·MRI·CNRM·EC-Earth): 1° bin 평균 → seafill(1°)
    1D 정규격자(GISS 2°, MIROC6): seafill(native) → bilinear 1° (기존 경로)
  - ★MIROC6은 OPmon 좌표결함 보정 필수: 남북 뒤집기 + 경도 180° roll
    (ANALYSIS/ocean/MIROC6_OPMON_GRID_FIX.md, 4중 검증 완료)
  - 산출물 별도 저장(기존 ts 산출물 불변):
      /geodata3/ginseng15/dsst/cache_native_tos/<model>_<exp>.npz
      /geodata3/ginseng15/dsst/dsst_product_tos.npz
      ANALYSIS/dsst/dsst_metrics_tos.csv
검증(콘솔):
  - 모델별 native 박스 평균 ↔ check_ts_vs_tos.py(2026-08-21) 수치 일치
  - 1° 박스 평균 ↔ native 정합
  - MMM 1° 지도 vs ts 기반 dsst_product.npz 패턴 상관

실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python build_dsst_tos.py
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dsst as bd                      # 검증된 공통 함수 재사용

ROOT = bd.ROOT
OUT_DIR = bd.OUT_DIR
CACHE = os.path.join(OUT_DIR, 'cache_native_tos')
CSV_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dsst_metrics_tos.csv')
PRODUCT = os.path.join(OUT_DIR, 'dsst_product_tos.npz')

MODELS = {k: v for k, v in bd.MODELS.items() if k != 'CESM2'}   # 8모델
EXPS = bd.EXPS
Y0, Y1 = bd.Y0, bd.Y1
NYR = bd.NYR

# check_ts_vs_tos.py (2026-08-21) native 박스 평균 — 교차검증 기준값
CHECK_ANN = {'UKESM1-0-LL': 0.092, 'CanESM5-1': 0.091, 'NorESM2-LM': 0.274,
             'MRI-ESM2-0': 0.319, 'GISS-E2-1-G': 0.120, 'CNRM-ESM2-1': 0.214,
             'MIROC6': 0.295, 'EC-Earth3-AerChem': 0.441}


def fix_miroc6(a: np.ndarray) -> np.ndarray:
    """MIROC6 OPmon 좌표결함 보정 (남북 뒤집기 + 경도 180° roll)."""
    return np.roll(a[..., ::-1, :], 180, axis=-1)


def member_dirs(model: str, exp: str) -> list[str]:
    inst = MODELS[model]
    return sorted(glob.glob(f'{ROOT}/{inst}/{model}/{exp}/*/OPmon/tos'))


def files_of(mdir: str):
    out = []
    for f in sorted(glob.glob(f'{mdir}/*/*/*.nc')):
        if os.path.getsize(f) == 0:
            continue
        m = bd.FN_RE.search(os.path.basename(f))
        if not m:
            continue
        s, e = m.group(1), m.group(2)
        out.append(((int(s[:4]) - 2015) * 12 + int(s[4:]) - 1,
                    (int(e[:4]) - 2015) * 12 + int(e[4:]) - 1, f))
    return out


def read_coords(f: str):
    with nc.Dataset(f) as d:
        for la, lo in (('latitude', 'longitude'), ('lat', 'lon')):
            if la in d.variables and lo in d.variables:
                return (np.asarray(d[la][:], float),
                        np.asarray(d[lo][:], float))
    raise KeyError(f'{f}: 좌표 변수 없음')


def member_clim(mdir: str, model: str) -> np.ndarray | None:
    """2035–2049 월별 clim (12, j, i). 육지 NaN 유지. 창 미충족 → None."""
    w0 = (Y0 - 2015) * 12
    w1 = (Y1 - 2015) * 12 + 11
    acc = None
    cnt = np.zeros(12, dtype=int)
    for i0, i1, f in files_of(mdir):
        a, b = max(i0, w0), min(i1, w1)
        if a > b:
            continue
        try:
            with nc.Dataset(f) as d:
                v = np.ma.filled(d['tos'][a - i0: b - i0 + 1], np.nan)
                v = np.asarray(v, dtype=np.float64)
        except OSError:
            return None
        if model == 'MIROC6':
            v = fix_miroc6(v)
        if acc is None:
            acc = np.zeros((12,) + v.shape[1:], dtype=np.float64)
        for k in range(v.shape[0]):
            mo = (a + k) % 12
            acc[mo] += v[k]
            cnt[mo] += 1
    if acc is None or not (cnt == NYR).all():
        return None
    return acc / NYR                       # 육지 = NaN (합산으로 전파)


def ensmean_clim(model: str, exp: str):
    os.makedirs(CACHE, exist_ok=True)
    cpath = os.path.join(CACHE, f'{model}_{exp}.npz')
    if os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=True)
        return z['clim'], list(z['members']), z['lat2'], z['lon2']
    dirs = member_dirs(model, exp)
    clims, members = [], []
    lat = lon = None
    for mdir in dirs:
        mem = mdir.split('/')[-3]
        c = member_clim(mdir, model)
        if c is None:
            print(f'    {model} {exp} {mem} SKIP (불완전)', flush=True)
            continue
        clims.append(c)
        members.append(mem)
        if lat is None:
            for _, _, f in files_of(mdir):
                lat, lon = read_coords(f)
                break
    assert len(clims) >= 6, f'{model}/{exp}: 가용 멤버 {len(clims)}개 (<6)'
    clim = np.nanmean(clims, axis=0)
    if lat.ndim == 1:                      # 1D → 2D
        lat2, lon2 = np.meshgrid(lat, lon, indexing='ij')
    else:
        lat2, lon2 = lat, lon
    lon2 = lon2 % 360.0
    np.savez_compressed(cpath, clim=clim.astype(np.float32),
                        members=np.array(members), lat2=lat2, lon2=lon2)
    return clim.astype(np.float32), members, lat2, lon2


def native_box_mean(d: np.ndarray, lat2: np.ndarray, lon2: np.ndarray,
                    box: dict) -> float:
    m = ((lat2 >= box['la0']) & (lat2 <= box['la1'])
         & (lon2 >= box['lo0']) & (lon2 <= box['lo1']))
    w = np.cos(np.deg2rad(lat2)) * m
    ok = np.isfinite(d)
    return float(np.nansum(d * w) / np.sum(w * ok))


def to_1deg(d: np.ndarray, lat2: np.ndarray, lon2: np.ndarray,
            is_1d: bool, lat1d=None, lon1d=None) -> np.ndarray:
    """(nt,j,i) → 1°(nt,180,360). NaN=자료 없는 칸(추후 seafill)."""
    if is_1d:                              # 정규격자: seafill(native) → bilinear
        d_fill = bd.seafill(d.copy())
        return bd.regrid(d_fill, lat1d, lon1d, bd.LAT1, bd.LON1)
    iy = np.clip(np.floor(lat2 + 90.0).astype(int), 0, 179)
    ix = np.clip(np.floor(lon2).astype(int), 0, 359)
    out = np.full((d.shape[0], 180, 360), np.nan)
    for m in range(d.shape[0]):
        num = np.zeros((180, 360))
        den = np.zeros((180, 360))
        ok = np.isfinite(d[m])
        np.add.at(num, (iy[ok], ix[ok]), d[m][ok])
        np.add.at(den, (iy[ok], ix[ok]), 1.0)
        out[m] = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return bd.seafill(out)                 # 빈칸·육지 채움 (ts 파이프라인의 seafill 등가)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    ref_ocean = bd.load_ref_ocean()
    omask1 = bd.ocean_mask_for(bd.LAT1, bd.LON1, ref_ocean)
    stack1, names, rows = [], [], []

    for model in MODELS:
        print(f'[{model}]', flush=True)
        clim_e, mem_e, lat2, lon2 = ensmean_clim(model, 'ssp370-eas126aer')
        clim_s, mem_s, _, _ = ensmean_clim(model, 'ssp370')
        d_native = clim_e.astype(np.float64) - clim_s.astype(np.float64)

        ea_native = native_box_mean(d_native.mean(0), lat2, lon2,
                                    bd.BOXES['ea_seas'])
        chk = CHECK_ANN[model]
        print(f'  EA seas Δ(ann, native) = {ea_native:+.4f} K  '
              f'[check_ts_vs_tos {chk:+.3f} → diff {ea_native-chk:+.4f}]', flush=True)

        is_1d = (lat2[:, 0] == lat2[:, 1]).all() and (lon2[0] == lon2[1]).all()
        d1 = to_1deg(d_native, lat2, lon2, is_1d,
                     lat1d=lat2[:, 0] if is_1d else None,
                     lon1d=lon2[0] if is_1d else None)
        stack1.append(d1.astype(np.float32))
        names.append(model)
        a = np.where(omask1[None], d1, np.nan)
        rows.append(dict(
            model=model, n_mem_eas=len(mem_e), n_mem_ssp=len(mem_s),
            ea_seas_ann_native=round(ea_native, 4),
            ea_seas_ann=round(bd.box_mean(a.mean(0), bd.LAT1, bd.LON1,
                                          bd.BOXES['ea_seas'], omask1), 4),
            ea_seas_jja=round(bd.box_mean(a[5:8].mean(0), bd.LAT1, bd.LON1,
                                          bd.BOXES['ea_seas'], omask1), 4),
            nw_pacific_ann=round(bd.box_mean(a.mean(0), bd.LAT1, bd.LON1,
                                             bd.BOXES['nw_pacific'], omask1), 4),
            global_ocean_ann=round(bd.box_mean(a.mean(0), bd.LAT1, bd.LON1,
                                               bd.BOXES['global_ocean'], omask1), 4)))
        print(f"  1° 박스: ann={rows[-1]['ea_seas_ann']:+.4f} "
              f"jja={rows[-1]['ea_seas_jja']:+.4f}", flush=True)

    stack1 = np.array(stack1)                          # (8, 12, 180, 360)
    mmm = stack1.mean(axis=0).astype(np.float64)
    ann = stack1.mean(axis=1)
    agree = np.sum(np.sign(ann) == np.sign(ann.mean(0))[None], axis=0).astype(np.int8)

    am = np.where(omask1[None], mmm, np.nan)

    # GRIMs Gaussian 최종장 (build_dsst.py와 동일 규칙)
    with nc.Dataset(bd.MESM) as d:
        glat = np.asarray(d['lat'][:], float)
        glon = np.asarray(d['lon'][:], float)
        gsst = np.ma.filled(d['sst'][:], np.nan)
        gice = np.asarray(d['ice'][:], float)
    dg = bd.regrid(mmm, bd.LAT1, bd.LON1, glat, glon)
    gocean = np.isfinite(gsst)
    dg_raw = np.where(gocean, dg, np.nan)
    dg_app = dg_raw.copy()
    dg_app[gice > 0.0] = 0.0
    ice_free = np.isfinite(dg_app) & (gice == 0.0)
    with np.errstate(invalid='ignore'):
        dg_app = np.where(ice_free, np.maximum(dg_app, bd.FREEZE_C - gsst), dg_app)
    n_ice = int(np.sum((gice > 0) & np.isfinite(dg_raw) & (np.abs(dg_raw) > 0)))
    n_floor = int(np.sum(np.isfinite(dg_app) & (gice == 0)
                         & (dg_app > dg_raw + 1e-9)))
    assert not np.isnan(dg_app[gocean]).any(), 'Gaussian 해양점에 NaN'
    print(f'[apply preview] ice-rule 격자·월 수={n_ice}, floor 발동={n_floor}', flush=True)

    rows.append(dict(model='MMM', n_mem_eas=sum(r_['n_mem_eas'] for r_ in rows),
                     n_mem_ssp=sum(r_['n_mem_ssp'] for r_ in rows),
                     ea_seas_ann_native=np.nan,
                     ea_seas_ann=round(bd.box_mean(am.mean(0), bd.LAT1, bd.LON1, bd.BOXES['ea_seas'], omask1), 4),
                     ea_seas_jja=round(bd.box_mean(am[5:8].mean(0), bd.LAT1, bd.LON1, bd.BOXES['ea_seas'], omask1), 4),
                     nw_pacific_ann=round(bd.box_mean(am.mean(0), bd.LAT1, bd.LON1, bd.BOXES['nw_pacific'], omask1), 4),
                     global_ocean_ann=round(bd.box_mean(am.mean(0), bd.LAT1, bd.LON1, bd.BOXES['global_ocean'], omask1), 4)))

    with open(CSV_OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        PRODUCT,
        mmm_1deg=mmm.astype(np.float32), models_1deg=stack1,
        agree_annual=agree, ocean_1deg=omask1, lat1=bd.LAT1, lon1=bd.LON1,
        dsst_gauss=dg_raw.astype(np.float32),
        dsst_gauss_applied=dg_app.astype(np.float32),
        glat=glat, glon=glon, gice=gice.astype(np.float32),
        model_names=np.array(names), window=np.array([Y0, Y1]))
    print(f'\nsaved: {PRODUCT} + {CSV_OUT}', flush=True)
    for row in rows:
        print(' ', row, flush=True)


if __name__ == '__main__':
    main()
