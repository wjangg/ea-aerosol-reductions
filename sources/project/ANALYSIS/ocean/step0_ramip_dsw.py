#!/usr/bin/env python
"""
step0_ramip_dsw.py — Step 0 게이트: RAMIP EA 연해 해면 ΔSW (2026-08-20)
=============================================================================
목적: eas126aer−ssp370 (2035–2049)에서 EA 연해(해양 격자)의 지표 하향 단파
      Δrsds(all-sky)·Δrsdscs(clear-sky)를 9모델로 산출 — "감축이 바다 표면에
      열을 넣는가"의 사전 관문. 통과 시 λ 추정용 Δhfls·Δhfss도 함께 저장.

판정 규칙(사전 등록):
  - PASS: EA seas Δrsds(ann) 9모델 평균 유의(+) & 부호 일치 ≥ 7/9
  - 참고: Δhfds(잔차)는 별도 — 여기서 판정하지 않음
  - clear-sky/all-sky 비 = 직접효과 몫 vs 구름 몫 분해(해석용, 판정 아님)

방법: build_dsst.py와 동일 컨벤션 (파일명 YYYYMM 인덱싱, OISST 해양 마스크
      ocean fraction ≥0.5, 면적 가중 박스 평균, 창 2035–2049, ea_seas 박스).

산출:
  /geodata3/ginseng15/ocean/step0_cache/<model>_<exp>_<var>.npz
  ANALYSIS/ocean/step0_dsw_metrics.csv
  콘솔 요약 (모델별 + 9모델 통계)

실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python step0_ramip_dsw.py
"""
from __future__ import annotations

import csv
import glob
import os
import re

import numpy as np
import netCDF4 as nc

ROOT = '/geodata1/RAMIP'
OUT_DIR = '/geodata3/ginseng15/ocean/step0_cache'
OISST_REF = '/home/ginseng15/initial_condition/OISST/oisst-avhrr-v02r01.19810901.nc'
CSV_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'step0_dsw_metrics.csv')

MODELS = {
    'UKESM1-0-LL': 'MOHC', 'CESM2': 'NCAR', 'CanESM5-1': 'CCCma',
    'NorESM2-LM': 'NCC', 'MRI-ESM2-0': 'MRI', 'GISS-E2-1-G': 'NASA-GISS',
    'CNRM-ESM2-1': 'CNRM-CERFACS', 'MIROC6': 'MIROC',
    'EC-Earth3-AerChem': 'EC-Earth-Consortium',
}
EXPS = ('ssp370', 'ssp370-eas126aer')
VARS = ('rsds', 'rsdscs', 'hfls', 'hfss')
Y0, Y1 = 2035, 2049
NYR = Y1 - Y0 + 1
BOX = dict(lo0=95.0, lo1=133.0, la0=20.0, la1=53.0)   # ea_seas (build_dsst.py와 동일)

FN_RE = re.compile(r'_(\d{6})-(\d{6})\.nc$')


def member_dirs(model: str, exp: str, var: str) -> list[str]:
    inst = MODELS[model]
    return sorted(glob.glob(f'{ROOT}/{inst}/{model}/{exp}/*/APmon/{var}'))


def files_of(mdir: str) -> list[tuple[int, int, str]]:
    out = []
    for f in sorted(glob.glob(f'{mdir}/*/*/*.nc')):
        if os.path.getsize(f) == 0:
            continue
        m = FN_RE.search(os.path.basename(f))
        if not m:
            continue
        s, e = m.group(1), m.group(2)
        i0 = (int(s[:4]) - 2015) * 12 + int(s[4:]) - 1
        i1 = (int(e[:4]) - 2015) * 12 + int(e[4:]) - 1
        out.append((i0, i1, f))
    return out


def member_clim(mdir: str, var: str) -> np.ndarray | None:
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
                v = d[var][a - i0: b - i0 + 1]
                if np.ma.getmaskarray(v).any():
                    return None
                v = np.asarray(v, dtype=np.float64)
        except OSError:
            return None
        if acc is None:
            acc = np.zeros((12,) + v.shape[1:], dtype=np.float64)
        for k in range(v.shape[0]):
            mo = (a + k) % 12
            acc[mo] += v[k]
            cnt[mo] += 1
    if acc is None or not (cnt == NYR).all():
        return None
    return acc / NYR


def ensmean_clim(model: str, exp: str, var: str):
    os.makedirs(OUT_DIR, exist_ok=True)
    cpath = os.path.join(OUT_DIR, f'{model}_{exp}_{var}.npz')
    if os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=True)
        return z['clim'], int(z['n_mem']), z['lat'], z['lon']
    dirs = member_dirs(model, exp, var)
    clims = []
    lat = lon = None
    for mdir in dirs:
        c = member_clim(mdir, var)
        if c is None:
            print(f'    {model} {exp} {var} {mdir.split("/")[-3]} SKIP', flush=True)
            continue
        clims.append(c)
        if lat is None:
            for _, _, f in files_of(mdir):
                try:
                    with nc.Dataset(f) as d:
                        lat = np.asarray(d['lat'][:], float)
                        lon = np.asarray(d['lon'][:], float)
                    break
                except OSError:
                    continue
    assert clims, f'{model}/{exp}/{var}: 가용 멤버 0'
    clim = np.mean(clims, axis=0).astype(np.float32)
    np.savez_compressed(cpath, clim=clim, n_mem=len(clims), lat=lat, lon=lon)
    return clim, len(clims), lat, lon


def load_ref_ocean():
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


def ocean_mask_for(lat, lon, ref):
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


def box_mean(a, lat, lon, box, ocean=None) -> float:
    LA, LO = np.meshgrid(lat, lon % 360.0, indexing='ij')
    m = ((LA >= box['la0']) & (LA <= box['la1'])
         & (LO >= box['lo0']) & (LO <= box['lo1']))
    if ocean is not None:
        m &= ocean
    w = np.cos(np.deg2rad(LA)) * m
    return float(np.nansum(a * w) / np.sum(w * np.isfinite(a)))


def main() -> None:
    ref = load_ref_ocean()
    rows = []
    series = {v: [] for v in VARS}          # 모델별 EA seas Δ(ann)
    mon_rsds = []                            # 월별 Δrsds (정류 분석용)

    for model in MODELS:
        print(f'[{model}]', flush=True)
        row = dict(model=model)
        omask = None
        for var in VARS:
            try:
                ce, ne, lat, lon = ensmean_clim(model, 'ssp370-eas126aer', var)
                cs, ns, _, _ = ensmean_clim(model, 'ssp370', var)
            except AssertionError as e:
                print(f'  {var}: {e}', flush=True)
                row[f'{var}_ann'] = np.nan
                row[f'{var}_nmem'] = 0
                series[var].append(np.nan)
                continue
            if omask is None:
                omask = ocean_mask_for(lat, lon, ref)
            d = ce.astype(np.float64) - cs.astype(np.float64)      # (12,ny,nx)
            d_o = np.where(omask[None], d, np.nan)
            ann = box_mean(d_o.mean(0), lat, lon, BOX)
            jja = box_mean(d_o[5:8].mean(0), lat, lon, BOX)
            row[f'{var}_ann'] = round(ann, 4)
            row[f'{var}_jja'] = round(jja, 4)
            row[f'{var}_nmem'] = min(ne, ns)
            series[var].append(ann)
            if var == 'rsds':
                mon_rsds.append([box_mean(d_o[m], lat, lon, BOX) for m in range(12)])
            print(f'  Δ{var}(EA seas): ann={ann:+.3f} jja={jja:+.3f} W/m2 '
                  f'(mem {ne}/{ns})', flush=True)
        rows.append(row)

    # 9모델 통계
    print('\n===== Step 0 판정 =====', flush=True)
    stat_row = dict(model='STATS')
    for var in VARS:
        s = np.array(series[var], dtype=float)
        ok = np.isfinite(s)
        n = int(ok.sum())
        mean = float(np.nanmean(s))
        std = float(np.nanstd(s, ddof=1))
        t = mean / (std / np.sqrt(n)) if n > 1 else np.nan
        agree = int(np.sum(np.sign(s[ok]) == np.sign(mean)))
        stat_row[f'{var}_ann'] = round(mean, 4)
        stat_row[f'{var}_t'] = round(t, 2)
        stat_row[f'{var}_agree'] = f'{agree}/{n}'
        print(f'  Δ{var}: mean={mean:+.3f} W/m2  t={t:+.2f}  부호일치 {agree}/{n}',
              flush=True)
    rows.append(stat_row)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'model', k))
    with open(CSV_OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(OUT_DIR, 'step0_summary.npz'),
                        models=np.array(list(MODELS)),
                        **{f'ea_{v}_ann': np.array(series[v]) for v in VARS},
                        mon_rsds=np.array(mon_rsds))
    print(f'\nsaved: {CSV_OUT} + {OUT_DIR}/step0_summary.npz', flush=True)


if __name__ == '__main__':
    main()
