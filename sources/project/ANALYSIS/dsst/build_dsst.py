#!/usr/bin/env python
"""
build_dsst.py — RAMIP cleanup-forced ΔSST 산출 (2026-08-10)
=============================================================================
설계: ANALYSIS/dsst/plan/2026-08-10-dsst-anomaly-design.md §4

  모델별:  ensmean_ts(ssp370-eas126aer) − ensmean_ts(ssp370)   [APmon 월별]
        →  2035–2049 창 평균 → 월별 12장 Δ(native)
        →  해양 마스크(OISST 0.25° block-average) → sea-over-land fill
        →  1° 공통격자 → MMM(9모델) + 부호일치
        →  GRIMs Gaussian(94×192) 보간 + 적용 미리보기(ice>0 → Δ=0, 결빙점 floor)

검증:
  - 멤버 수 10 확인 (모델×실험)
  - JJA 교차검증: 창평균 JJA Δ(native) vs 기존 cache_jja ensmean ts (독립 산출물)

산출:
  /geodata3/ginseng15/dsst/cache_native/<model>_<exp>.npz   (모델·실험별 clim 캐시)
  /geodata3/ginseng15/dsst/dsst_product.npz                 (1° MMM + Gaussian 최종장)
  ANALYSIS/dsst/dsst_metrics.csv                            (박스 평균 수치)

실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python build_dsst.py
"""
from __future__ import annotations

import csv
import glob
import os
import re
import warnings

import numpy as np
import netCDF4 as nc
from scipy.interpolate import RegularGridInterpolator

# ── 상수 ────────────────────────────────────────────────────────────────────
ROOT = '/geodata1/RAMIP'
CACHE_JJA = '/geodata3/ginseng15/compound/ramip/cache_jja'
OUT_DIR = '/geodata3/ginseng15/dsst'
MESM = '/home/ginseng15/initial_condition/MESM/mesm.ctrl.2015.monthly3d.nc'
OISST_REF = '/home/ginseng15/initial_condition/OISST/oisst-avhrr-v02r01.19810901.nc'
CSV_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dsst_metrics.csv')

MODELS = {  # model -> institute  (extract_ramip_stagem.py 9모델과 동일)
    'UKESM1-0-LL': 'MOHC', 'CESM2': 'NCAR', 'CanESM5-1': 'CCCma',
    'NorESM2-LM': 'NCC', 'MRI-ESM2-0': 'MRI', 'GISS-E2-1-G': 'NASA-GISS',
    'CNRM-ESM2-1': 'CNRM-CERFACS', 'MIROC6': 'MIROC',
    'EC-Earth3-AerChem': 'EC-Earth-Consortium',
}
EXPS = ('ssp370', 'ssp370-eas126aer')
Y0, Y1 = 2035, 2049                       # forced window (기존 trend 분석과 동일)
NYR = Y1 - Y0 + 1
FREEZE_C = -1.8                           # 결빙점 floor [°C]

# 박스 (분석용; EA box = nc_ea 시리즈와 동일)
BOXES = {
    'ea_seas':  dict(lo0=95.0, lo1=133.0, la0=20.0, la1=53.0),
    'nw_pacific': dict(lo0=120.0, lo1=180.0, la0=20.0, la1=50.0),
    'nh_ocean': dict(lo0=0.0, lo1=360.0, la0=0.0, la1=90.0),
    'global_ocean': dict(lo0=0.0, lo1=360.0, la0=-90.0, la1=90.0),
}

LAT1 = np.arange(-89.5, 90.0, 1.0)        # 1° 공통격자
LON1 = np.arange(0.5, 360.0, 1.0)

FN_RE = re.compile(r'_(\d{6})-(\d{6})\.nc$')


# ── 파일 인덱싱: 파일명 YYYYMM 기반 → calendar 차이 완전 우회 ────────────────
def member_dirs(model: str, exp: str) -> list[str]:
    inst = MODELS[model]
    dirs = sorted(glob.glob(f'{ROOT}/{inst}/{model}/{exp}/*/APmon/ts'))
    return dirs


def files_of(mdir: str) -> list[tuple[int, int, str]]:
    """[(start_idx, end_idx, path)] — idx = (year-2015)*12 + (month-1)."""
    out = []
    for f in sorted(glob.glob(f'{mdir}/*/*/*.nc')):
        if os.path.getsize(f) == 0:        # 0-byte 다운로드 실패분 (BROKEN_FILES.md)
            continue
        m = FN_RE.search(os.path.basename(f))
        if not m:
            continue
        s, e = m.group(1), m.group(2)
        i0 = (int(s[:4]) - 2015) * 12 + int(s[4:]) - 1
        i1 = (int(e[:4]) - 2015) * 12 + int(e[4:]) - 1
        out.append((i0, i1, f))
    return out


def member_clim(mdir: str) -> np.ndarray | None:
    """한 멤버의 2035–2049 월별 climatology (12, nlat, nlon). 창 미충족 → None."""
    w0 = (Y0 - 2015) * 12                  # 240
    w1 = (Y1 - 2015) * 12 + 11             # 419
    acc = None
    cnt = np.zeros(12, dtype=int)
    for i0, i1, f in files_of(mdir):
        a, b = max(i0, w0), min(i1, w1)    # 이 파일이 담당하는 전역 인덱스 구간
        if a > b:
            continue
        try:
            with nc.Dataset(f) as d:
                ts = d['ts'][a - i0: b - i0 + 1]
                assert not np.ma.getmaskarray(ts).any(), f'{f}: ts에 결측 존재'
                ts = np.asarray(ts, dtype=np.float64)
        except OSError:
            return None                    # 손상 파일(부분 다운로드) → 멤버 제외
        if acc is None:
            acc = np.zeros((12,) + ts.shape[1:], dtype=np.float64)
        for k in range(ts.shape[0]):
            mo = (a + k) % 12
            acc[mo] += ts[k]
            cnt[mo] += 1
    if acc is None or not (cnt == NYR).all():
        return None                        # 창을 못 채우는 멤버는 제외
    return acc / NYR


def ensmean_clim(model: str, exp: str) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """캐시 우선. (clim(12,ny,nx), members, lat, lon)"""
    cdir = os.path.join(OUT_DIR, 'cache_native')
    os.makedirs(cdir, exist_ok=True)
    cpath = os.path.join(cdir, f'{model}_{exp}.npz')
    if os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=True)
        return z['clim'], list(z['members']), z['lat'], z['lon']
    dirs = member_dirs(model, exp)
    assert len(dirs) == 10, f'{model}/{exp}: 멤버 {len(dirs)}개 (기대 10)'
    clims, members = [], []
    for mdir in dirs:
        mem = mdir.split('/')[-3]
        c = member_clim(mdir)
        if c is None:
            print(f'    {model} {exp} {mem} SKIP (0-byte/불완전 파일)', flush=True)
            continue
        clims.append(c)
        members.append(mem)
        print(f'    {model} {exp} {mem} done', flush=True)
    assert len(clims) >= 6, f'{model}/{exp}: 가용 멤버 {len(clims)}개 (<6)'
    clim = np.mean(clims, axis=0)
    lat = lon = None
    for mdir in dirs:                      # 열리는 첫 파일에서 격자 획득
        for _, _, f in files_of(mdir):
            try:
                with nc.Dataset(f) as d:
                    lat = np.asarray(d['lat'][:], float)
                    lon = np.asarray(d['lon'][:], float)
                break
            except OSError:
                continue
        if lat is not None:
            break
    assert lat is not None, f'{model}/{exp}: 격자를 읽을 파일이 없음'
    np.savez_compressed(cpath, clim=clim.astype(np.float32),
                        members=np.array(members), lat=lat, lon=lon)
    return clim, members, lat, lon


# ── 해양 마스크: OISST 0.25° → 모델 격자 block-average ───────────────────────
def load_ref_ocean() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with nc.Dataset(OISST_REF) as d:
        s = d['sst'][0, 0]
        ocean = (~np.ma.getmaskarray(s)).astype(np.float64)
        return ocean, np.asarray(d['lat'][:], float), np.asarray(d['lon'][:], float)


def edges_of(c: np.ndarray) -> np.ndarray:
    e = np.empty(len(c) + 1)
    e[1:-1] = 0.5 * (c[:-1] + c[1:])
    e[0] = c[0] - (c[1] - c[0]) / 2
    e[-1] = c[-1] + (c[-1] - c[-2]) / 2
    return e


def ocean_mask_for(lat: np.ndarray, lon: np.ndarray,
                   ref: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """모델 격자 각 칸의 ocean fraction ≥ 0.5 → True."""
    rocean, rlat, rlon = ref
    ie_lat = np.clip(np.searchsorted(edges_of(lat), rlat) - 1, 0, len(lat) - 1)
    ie_lon = np.clip(np.searchsorted(edges_of(lon), rlon % 360.0) - 1, 0, len(lon) - 1)
    num = np.zeros((len(lat), len(lon)))
    den = np.zeros((len(lat), len(lon)))
    LI, LJ = np.meshgrid(ie_lat, ie_lon, indexing='ij')
    np.add.at(num, (LI.ravel(), LJ.ravel()), rocean.ravel())
    np.add.at(den, (LI.ravel(), LJ.ravel()), 1.0)
    frac = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    return frac >= 0.5


# ── sea-over-land fill (AMIP bc 방식의 간이판) ───────────────────────────────
def seafill(a: np.ndarray, niter: int = 2000) -> np.ndarray:
    """(12,ny,nx), NaN=육지. 이웃 평균 반복 확산으로 채움 (lon wrap, lat pad)."""
    f = a.copy()
    for _ in range(niter):
        hole = np.isnan(f)
        if not hole.any():
            break
        up = np.full_like(f, np.nan); up[:, :-1] = f[:, 1:]
        dn = np.full_like(f, np.nan); dn[:, 1:] = f[:, :-1]
        le = np.roll(f, 1, axis=-1)
        ri = np.roll(f, -1, axis=-1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            nb = np.nanmean(np.stack([up, dn, le, ri]), axis=0)
        f = np.where(hole & np.isfinite(nb), nb, f)
    assert not np.isnan(f).any(), 'seafill 미수렴'
    return f


# ── 보간 (bilinear, lon wrap, lat 범위 밖 clip) ──────────────────────────────
def regrid(a: np.ndarray, lat: np.ndarray, lon: np.ndarray,
           tlat: np.ndarray, tlon: np.ndarray) -> np.ndarray:
    if lat[0] > lat[-1]:
        lat, a = lat[::-1], a[:, ::-1]
    lon = lon % 360.0
    order = np.argsort(lon)
    lon, a = lon[order], a[..., order]
    lon_p = np.concatenate([lon, [lon[0] + 360.0]])
    a_p = np.concatenate([a, a[..., :1]], axis=-1)
    TY, TX = np.meshgrid(np.clip(tlat, lat[0], lat[-1]), tlon % 360.0, indexing='ij')
    TX = np.where(TX < lon_p[0], TX + 360.0, TX)
    out = np.empty((a.shape[0], len(tlat), len(tlon)))
    for m in range(a.shape[0]):
        it = RegularGridInterpolator((lat, lon_p), a_p[m],
                                     bounds_error=False, fill_value=None)
        out[m] = it(np.stack([TY, TX], axis=-1))
    return out


# ── 박스 평균 (면적 가중, 해양만) ────────────────────────────────────────────
def box_mean(a: np.ndarray, lat: np.ndarray, lon: np.ndarray,
             box: dict, ocean: np.ndarray | None = None) -> float:
    LA, LO = np.meshgrid(lat, lon % 360.0, indexing='ij')
    m = ((LA >= box['la0']) & (LA <= box['la1'])
         & (LO >= box['lo0']) & (LO <= box['lo1']))
    if ocean is not None:
        m &= ocean
    w = np.cos(np.deg2rad(LA)) * m
    return float(np.nansum(a * w) / np.sum(w * np.isfinite(a)))


# ── JJA 교차검증 vs cache_jja ────────────────────────────────────────────────
def crosscheck_jja(model: str, dnative: np.ndarray) -> tuple[float, float]:
    """내 창평균 JJA Δ vs 기존 cache_jja ensmean ts 창평균 Δ. (r, max|diff|)"""
    ca = {}
    for exp in EXPS:
        p = f'{CACHE_JJA}/{model}/{exp}_ensmean_ts_jja.nc'
        with nc.Dataset(p) as d:
            v = np.asarray(d['ts'][:], np.float64)     # (year, month, lat, lon)
        ca[exp] = v[Y0 - 2015: Y1 - 2015 + 1].mean(axis=(0, 1))
    ref = ca['ssp370-eas126aer'] - ca['ssp370']
    mine = dnative[5:8].mean(axis=0)                   # 월 인덱스 5,6,7 = JJA
    ok = np.isfinite(ref) & np.isfinite(mine)
    r = float(np.corrcoef(ref[ok], mine[ok])[0, 1])
    return r, float(np.nanmax(np.abs(ref - mine)))


# ── 메인 ────────────────────────────────────────────────────────────────────
def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    ref_ocean = load_ref_ocean()
    stack1, names, rows = [], [], []

    for model in MODELS:
        print(f'[{model}]', flush=True)
        clim_e, mem_e, lat, lon = ensmean_clim(model, 'ssp370-eas126aer')
        clim_s, mem_s, _, _ = ensmean_clim(model, 'ssp370')
        d_native = clim_e.astype(np.float64) - clim_s.astype(np.float64)

        r, mx = crosscheck_jja(model, d_native)
        print(f'  JJA crosscheck: r={r:.6f} max|diff|={mx:.4f} K', flush=True)

        omask = ocean_mask_for(lat, lon, ref_ocean)
        d_ocean = np.where(omask[None], d_native, np.nan)
        ea_native = box_mean(d_ocean.mean(0), lat, lon, BOXES['ea_seas'])
        d_fill = seafill(d_ocean)
        d1 = regrid(d_fill, lat, lon, LAT1, LON1)
        stack1.append(d1.astype(np.float32))
        names.append(model)
        rows.append(dict(model=model, n_mem_eas=len(mem_e), n_mem_ssp=len(mem_s),
                         jja_check_r=round(r, 5), jja_check_maxdiff=round(mx, 4),
                         ea_seas_ann_native=round(ea_native, 4)))
        print(f'  EA seas Δ(ann, native-ocean) = {ea_native:+.3f} K', flush=True)

    stack1 = np.array(stack1)                          # (9, 12, 180, 360)
    mmm = stack1.mean(axis=0).astype(np.float64)       # (12, 180, 360)
    ann = stack1.mean(axis=1)                          # (9, 180, 360)
    agree = np.sum(np.sign(ann) == np.sign(ann.mean(0))[None], axis=0).astype(np.int8)

    # 1° 해양 마스크(진단·박스평균용)
    omask1 = ocean_mask_for(LAT1, LON1, ref_ocean)

    # GRIMs Gaussian 격자 최종장
    with nc.Dataset(MESM) as d:
        glat, glon = np.asarray(d['lat'][:], float), np.asarray(d['lon'][:], float)
        gsst = np.ma.filled(d['sst'][:], np.nan)       # (12,94,192) °C, NaN=육지
        gice = np.asarray(d['ice'][:], float)
    dg = regrid(mmm, LAT1, LON1, glat, glon)           # (12,94,192)
    gocean = np.isfinite(gsst)
    dg_raw = np.where(gocean, dg, np.nan)
    dg_app = dg_raw.copy()
    dg_app[gice > 0.0] = 0.0                           # ice 정합 규칙
    # 결빙점 floor는 ice-free 해역에만 (ice 격자는 Δ=0 유지 — 원 SST가 결빙점
    # 이하라도 건드리지 않는다)
    ice_free = np.isfinite(dg_app) & (gice == 0.0)
    with np.errstate(invalid='ignore'):
        dg_app = np.where(ice_free, np.maximum(dg_app, FREEZE_C - gsst), dg_app)
    n_ice = int(np.sum((gice > 0) & np.isfinite(dg_raw) & (np.abs(dg_raw) > 0)))
    n_floor = int(np.sum(np.isfinite(dg_app) & (gice == 0)
                         & (dg_app > dg_raw + 1e-9)))
    print(f'\n[apply preview] ice-rule 격자·월 수={n_ice}, floor 발동={n_floor}', flush=True)

    # 수치 정리
    for nm, d1 in zip(names, stack1):
        row = next(x for x in rows if x['model'] == nm)
        a = np.where(omask1[None], d1, np.nan)
        row['ea_seas_ann'] = round(box_mean(a.mean(0), LAT1, LON1, BOXES['ea_seas'], omask1), 4)
        row['ea_seas_jja'] = round(box_mean(a[5:8].mean(0), LAT1, LON1, BOXES['ea_seas'], omask1), 4)
        row['nw_pacific_ann'] = round(box_mean(a.mean(0), LAT1, LON1, BOXES['nw_pacific'], omask1), 4)
        row['global_ocean_ann'] = round(box_mean(a.mean(0), LAT1, LON1, BOXES['global_ocean'], omask1), 4)
    am = np.where(omask1[None], mmm, np.nan)
    rows.append(dict(model='MMM', n_mem_eas=sum(r['n_mem_eas'] for r in rows),
                     n_mem_ssp=sum(r['n_mem_ssp'] for r in rows), jja_check_r=np.nan,
                     jja_check_maxdiff=np.nan, ea_seas_ann_native=np.nan,
                     ea_seas_ann=round(box_mean(am.mean(0), LAT1, LON1, BOXES['ea_seas'], omask1), 4),
                     ea_seas_jja=round(box_mean(am[5:8].mean(0), LAT1, LON1, BOXES['ea_seas'], omask1), 4),
                     nw_pacific_ann=round(box_mean(am.mean(0), LAT1, LON1, BOXES['nw_pacific'], omask1), 4),
                     global_ocean_ann=round(box_mean(am.mean(0), LAT1, LON1, BOXES['global_ocean'], omask1), 4)))

    with open(CSV_OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()))
        w.writeheader()
        w.writerows(rows)

    np.savez_compressed(
        os.path.join(OUT_DIR, 'dsst_product.npz'),
        mmm_1deg=mmm.astype(np.float32), models_1deg=stack1,
        agree_annual=agree, ocean_1deg=omask1, lat1=LAT1, lon1=LON1,
        dsst_gauss=dg_raw.astype(np.float32), dsst_gauss_applied=dg_app.astype(np.float32),
        glat=glat, glon=glon, gice=gice.astype(np.float32),
        model_names=np.array(names), window=np.array([Y0, Y1]))
    print(f'\nsaved: {OUT_DIR}/dsst_product.npz + {CSV_OUT}', flush=True)
    for row in rows:
        print(' ', row, flush=True)


if __name__ == '__main__':
    main()
