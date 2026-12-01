#!/usr/bin/env python
"""
extract_ramip_stagem.py — E4 (Stage M, 2026-08-01)
===================================================
RAMIP cache_jja(재빌드본) + ramip_hus(husP8 자체 cache)에서 forced 응답 산출.

  M1: IVT = ∫ q·V dp/g (1000-300 hPa, 8 plev) → 벡터·∇· forced + 멤버 paired t
  M2: zg500 절대장(ssp/eas 윈도 평균)·forced Δ + (u,v)850 forced + 멤버 t
  M3: sector(110-140E/100-130E) [v],[w],ψ 단면 forced + ssp 평년 ψ + 멤버 t

A2 path: per-model native 계산 → 2° conservative regrid → MMM (raw 단위).
멤버 pairing: nc attr 'members' 이름 기준 (eas∩ssp, 변수 간 교집합).
paired t: 멤버별 (eas−ssp) 윈도 평균 diff 를 모델 전체 pool → ttest_1samp vs 0.

출력 (/geodata3/ginseng15/part1_compound/ramip_stagem/):
  cache_m1_ramip.npz / cache_m2_ramip.npz / cache_m3_ramip.npz

실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python extract_ramip_stagem.py
      [--models M1,M2,...] (기본 9모델; cache 없는 모델은 자동 skip)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import netCDF4 as nc
import xarray as xr
import xesmf as xe
from scipy import stats
from scipy.integrate import cumulative_trapezoid

CACHE_JJA = '/geodata3/ginseng15/compound/ramip/cache_jja'
HUS_ROOT = '/geodata3/ginseng15/part1_compound/ramip_hus'
OUT_DIR = '/geodata3/ginseng15/part1_compound/ramip_stagem'

MODELS = ('UKESM1-0-LL', 'CESM2', 'CanESM5-1', 'NorESM2-LM', 'MRI-ESM2-0',
          'GISS-E2-1-G', 'CNRM-ESM2-1', 'MIROC6', 'EC-Earth3-AerChem')
EXPS = ('ssp370', 'ssp370-eas126aer')
IW = slice(20, 35)                      # year idx 2035-2049 (2015 시작)
G = 9.80665
A_EARTH = 6.371e6
SECTORS = {'s110_140': (110.0, 140.0), 's100_130': (100.0, 130.0)}
LAT_SEC = np.arange(-15.0, 60.01, 1.0)  # M3 공통 위도
NP_SEC = 12                             # plev19 상위 12층 = 1000..100 hPa

# 2° 공통 격자 (지도 도메인)
LAT2 = np.arange(-14.0, 60.01, 2.0)
LON2 = np.arange(60.0, 200.01, 2.0)


# ---------------------------------------------------------------------------
def edges_from_centers(c):
    c = np.asarray(c, float)
    e = np.empty(len(c) + 1)
    e[1:-1] = 0.5 * (c[:-1] + c[1:])
    e[0] = c[0] - (c[1] - c[0]) / 2
    e[-1] = c[-1] + (c[-1] - c[-2]) / 2
    return e


_REGRIDDERS = {}


def regrid2(field, lat, lon):
    """conservative regrid → (LAT2, LON2). field (..., lat, lon)."""
    key = (len(lat), len(lon), float(lat[0]), float(lon[0]))
    if key not in _REGRIDDERS:
        src = xr.Dataset({'lat': ('lat', np.asarray(lat, float)),
                          'lon': ('lon', np.asarray(lon, float)),
                          'lat_b': ('lat_b', np.clip(edges_from_centers(lat), -90, 90)),
                          'lon_b': ('lon_b', edges_from_centers(lon))})
        dst = xr.Dataset({'lat': ('lat', LAT2), 'lon': ('lon', LON2),
                          'lat_b': ('lat_b', np.clip(edges_from_centers(LAT2), -90, 90)),
                          'lon_b': ('lon_b', edges_from_centers(LON2))})
        _REGRIDDERS[key] = xe.Regridder(src, dst, 'conservative', periodic=False)
    da = xr.DataArray(field, dims=('lat', 'lon'),
                      coords={'lat': np.asarray(lat, float),
                              'lon': np.asarray(lon, float)})
    return _REGRIDDERS[key](da).values


def spherical_div(Qu, Qv, lat, lon):
    lam, phi = np.deg2rad(lon), np.deg2rad(lat)
    cphi = np.cos(phi)[:, None]
    return (np.gradient(Qu, lam, axis=-1)
            + np.gradient(Qv * cphi, phi, axis=-2)) / (A_EARTH * cphi)


def cache_path(model, exp, kind, var):
    return f'{CACHE_JJA}/{model}/{exp}_{kind}_{var}_jja.nc'


def members_of_file(path):
    """attr 'members' 파싱 — cache_jja(쉼표)·ramip_hus(공백) 모두 허용."""
    with nc.Dataset(path) as d:
        raw = getattr(d, 'members')
    return [m for m in raw.replace(',', ' ').split() if m]


def open_ok(path):
    if not os.path.exists(path):
        return False
    try:
        with nc.Dataset(path):
            return True
    except Exception:
        return False


def interp_lat(field, lat_src, lat_dst):
    """마지막에서 두 번째 축(lat) 1D 선형 보간. field (..., lat, lon)."""
    if len(lat_src) == len(lat_dst) and np.allclose(lat_src, lat_dst):
        return field
    src_ax = np.argsort(lat_src)
    out_shape = field.shape[:-2] + (len(lat_dst), field.shape[-1])
    out = np.empty(out_shape, field.dtype)
    f2 = field.reshape(-1, field.shape[-2], field.shape[-1])
    o2 = out.reshape(-1, len(lat_dst), field.shape[-1])
    ls, ld = np.asarray(lat_src)[src_ax], np.asarray(lat_dst)
    for i in range(f2.shape[0]):
        for j in range(field.shape[-1]):
            o2[i, :, j] = np.interp(ld, ls, f2[i, src_ax, j])
    return out


# ---------------------------------------------------------------------------
def model_m1(model):
    """→ dict: dQu,dQv,ddiv (2°), member window div-diffs (2°, list), q850 SI."""
    hus, uv = {}, {}
    for exp in EXPS:
        hp = f'{HUS_ROOT}/{model}/{exp}_ensmean_husP8_jja.nc'
        up, vp = cache_path(model, exp, 'ensmean', 'ua19'), \
            cache_path(model, exp, 'ensmean', 'va19')
        if not (open_ok(hp) and open_ok(up) and open_ok(vp)):
            return None
        with nc.Dataset(hp) as d:
            q = np.asarray(d['hus'][IW], np.float64)          # (15,3,8,latq,lonq)
            latq, lonq = d['lat'][:], d['lon'][:]
            plev8 = d['plev'][:]
        with nc.Dataset(up) as d:
            u = np.asarray(d['ua19'][IW, :, :8], np.float64)
            latu = d['lat'][:]
        with nc.Dataset(vp) as d:
            v = np.asarray(d['va19'][IW, :, :8], np.float64)
        u = interp_lat(u, latu, latq)
        v = interp_lat(v, latu, latq)
        qm, um, vm = [np.where(np.isfinite(x), x, 0.0) for x in (q, u, v)]
        Qu = np.trapezoid((qm * um)[..., ::-1, :, :], x=plev8[::-1], axis=-3) / G
        Qv = np.trapezoid((qm * vm)[..., ::-1, :, :], x=plev8[::-1], axis=-3) / G
        Qu, Qv = Qu.mean((0, 1)), Qv.mean((0, 1))             # 윈도·JJA 평균
        div = spherical_div(Qu, Qv, latq, lonq)
        i850 = int(np.argmin(np.abs(plev8 - 85000.0)))
        hus[exp] = dict(Qu=Qu, Qv=Qv, div=div,
                        q850=q[:, :, i850].mean((0, 1)),
                        qu850=(qm * um)[:, :, i850].mean((0, 1)),
                        qv850=(qm * vm)[:, :, i850].mean((0, 1)))
        uv[exp] = None
    e, s = hus['ssp370-eas126aer'], hus['ssp370']
    out = {}
    for k in ('Qu', 'Qv', 'div', 'q850', 'qu850', 'qv850'):
        out[f'd_{k}'] = regrid2(e[k] - s[k], latq, lonq)

    # 멤버 paired diffs (div, 2°) — hus∩ua∩va, eas∩ssp 이름 교집합
    mem_sets = []
    for exp in EXPS:
        hp = f'{HUS_ROOT}/{model}/{exp}_ensemble_husP8_jja.nc'
        up, vp = cache_path(model, exp, 'ensemble', 'ua19'), \
            cache_path(model, exp, 'ensemble', 'va19')
        if not (open_ok(hp) and open_ok(up) and open_ok(vp)):
            return dict(out=out, mdiffs=[])
        mem_sets.append(set(members_of_file(hp)) & set(members_of_file(up))
                        & set(members_of_file(vp)))
    pair = sorted(mem_sets[0] & mem_sets[1])
    mdiffs = []
    per_exp = {}
    for exp in EXPS:
        hp = f'{HUS_ROOT}/{model}/{exp}_ensemble_husP8_jja.nc'
        up = cache_path(model, exp, 'ensemble', 'ua19')
        vp = cache_path(model, exp, 'ensemble', 'va19')
        mh = members_of_file(hp)
        mu = members_of_file(up)
        mv = members_of_file(vp)
        dh, du_, dv_ = nc.Dataset(hp), nc.Dataset(up), nc.Dataset(vp)
        latu = du_['lat'][:]
        fields = {}
        for m in pair:
            q = np.asarray(dh['hus'][mh.index(m), IW], np.float64)
            u = np.asarray(du_['ua19'][mu.index(m), IW, :, :8], np.float64)
            v = np.asarray(dv_['va19'][mv.index(m), IW, :, :8], np.float64)
            u = interp_lat(u, latu, latq)
            v = interp_lat(v, latu, latq)
            qm, um, vm = [np.where(np.isfinite(x), x, 0.0) for x in (q, u, v)]
            Qu = np.trapezoid((qm * um)[..., ::-1, :, :], x=plev8[::-1], axis=-3) / G
            Qv = np.trapezoid((qm * vm)[..., ::-1, :, :], x=plev8[::-1], axis=-3) / G
            fields[m] = spherical_div(Qu.mean((0, 1)), Qv.mean((0, 1)), latq, lonq)
        for d_ in (dh, du_, dv_):
            d_.close()
        per_exp[exp] = fields
    for m in pair:
        mdiffs.append(regrid2(per_exp['ssp370-eas126aer'][m] - per_exp['ssp370'][m],
                              latq, lonq))
    return dict(out=out, mdiffs=mdiffs)


def model_m2(model):
    zp = {e: cache_path(model, e, 'ensmean', 'zg') for e in EXPS}
    up = {e: cache_path(model, e, 'ensmean', 'ua19') for e in EXPS}
    vp = {e: cache_path(model, e, 'ensmean', 'va19') for e in EXPS}
    if not all(open_ok(p) for p in list(zp.values()) + list(up.values())
               + list(vp.values())):
        return None
    res = {}
    for e in EXPS:
        with nc.Dataset(zp[e]) as d:
            plev = d['plev'][:]
            i500 = int(np.argmin(np.abs(plev - 50000.0)))
            z = np.asarray(d['zg'][IW, :, i500], np.float64).mean((0, 1))
            latz, lonz = d['lat'][:], d['lon'][:]
        with nc.Dataset(up[e]) as d:
            i850 = int(np.argmin(np.abs(d['plev'][:] - 85000.0)))
            u = np.asarray(d['ua19'][IW, :, i850], np.float64).mean((0, 1))
            latu = d['lat'][:]
        with nc.Dataset(vp[e]) as d:
            v = np.asarray(d['va19'][IW, :, i850], np.float64).mean((0, 1))
        res[e] = dict(z=regrid2(z, latz, lonz),
                      u=regrid2(interp_lat(u, latu, latz), latz, lonz),
                      v=regrid2(interp_lat(v, latu, latz), latz, lonz))
    # 멤버 zg500 diffs
    mdiffs = []
    ze = {e: cache_path(model, e, 'ensemble', 'zg') for e in EXPS}
    if all(open_ok(p) for p in ze.values()):
        mems = {e: members_of_file(ze[e]) for e in EXPS}
        pair = sorted(set(mems[EXPS[0]]) & set(mems[EXPS[1]]))
        ds_ = {e: nc.Dataset(ze[e]) for e in EXPS}
        plev = ds_[EXPS[0]]['plev'][:]
        i500 = int(np.argmin(np.abs(plev - 50000.0)))
        latz, lonz = ds_[EXPS[0]]['lat'][:], ds_[EXPS[0]]['lon'][:]
        for m in pair:
            zz = {}
            for e in EXPS:
                zz[e] = np.asarray(
                    ds_[e]['zg'][mems[e].index(m), IW, :, i500],
                    np.float64).mean((0, 1))
            mdiffs.append(regrid2(zz['ssp370-eas126aer'] - zz['ssp370'],
                                  latz, lonz))
        for d_ in ds_.values():
            d_.close()
    return dict(res=res, mdiffs=mdiffs)


def model_m3(model):
    vp = {e: cache_path(model, e, 'ensmean', 'va19') for e in EXPS}
    wp = {e: cache_path(model, e, 'ensmean', 'wap') for e in EXPS}
    if not all(open_ok(p) for p in list(vp.values()) + list(wp.values())):
        return None
    out = {}
    for sec, (lw, le) in SECTORS.items():
        prof = {}
        for e in EXPS:
            with nc.Dataset(vp[e]) as d:
                lat, lon, plev = d['lat'][:], d['lon'][:], d['plev'][:NP_SEC]
                ix = np.where((lon >= lw) & (lon <= le))[0]
                v = np.asarray(d['va19'][IW, :, :NP_SEC, :, ix[0]:ix[-1] + 1],
                               np.float64)
                vbar = np.nanmean(v, axis=-1).mean((0, 1))    # (12, lat)
                latv = lat
            with nc.Dataset(wp[e]) as d:
                latw, lonw = d['lat'][:], d['lon'][:]
                ixw = np.where((lonw >= lw) & (lonw <= le))[0]
                w = np.asarray(d['wap'][IW, :, :NP_SEC, :, ixw[0]:ixw[-1] + 1],
                               np.float64)
                wbar = np.nanmean(w, axis=-1).mean((0, 1))
            vi = np.stack([np.interp(LAT_SEC, latv[np.argsort(latv)],
                                     vbar[k, np.argsort(latv)])
                           for k in range(vbar.shape[0])])
            wi = np.stack([np.interp(LAT_SEC, latw[np.argsort(latw)],
                                     wbar[k, np.argsort(latw)])
                           for k in range(wbar.shape[0])])
            dlam = np.deg2rad(le - lw)
            p = np.asarray(plev, float)
            o = np.argsort(p)                                  # 오름차순(100→1000)
            psi_asc = cumulative_trapezoid(vi[o], x=p[o], axis=0, initial=0.0)
            psi = np.empty_like(psi_asc)
            psi[o] = psi_asc
            psi *= (A_EARTH * dlam * np.cos(np.deg2rad(LAT_SEC))[None, :] / G)
            prof[e] = dict(v=vi, w=wi, psi=psi)
        e_, s_ = prof['ssp370-eas126aer'], prof['ssp370']
        out[sec] = dict(dv=e_['v'] - s_['v'], dw=e_['w'] - s_['w'],
                        dpsi=e_['psi'] - s_['psi'], psiclim=s_['psi'],
                        plev=np.asarray(plev, float))
    # 멤버 wap diffs (110-140 main sector만)
    we = {e: cache_path(model, e, 'ensemble', 'wap') for e in EXPS}
    mdiffs = []
    if all(open_ok(p) for p in we.values()):
        mems = {e: members_of_file(we[e]) for e in EXPS}
        pair = sorted(set(mems[EXPS[0]]) & set(mems[EXPS[1]]))
        lw, le = SECTORS['s110_140']
        ds_ = {e: nc.Dataset(we[e]) for e in EXPS}
        lat = ds_[EXPS[0]]['lat'][:]
        lon = ds_[EXPS[0]]['lon'][:]
        ix = np.where((lon >= lw) & (lon <= le))[0]
        for m in pair:
            wd = {}
            for e in EXPS:
                w = np.asarray(
                    ds_[e]['wap'][mems[e].index(m), IW, :, :NP_SEC,
                                  :, ix[0]:ix[-1] + 1], np.float64)
                wd[e] = np.nanmean(w, axis=-1).mean((0, 1))
            diff = wd['ssp370-eas126aer'] - wd['ssp370']
            o = np.argsort(lat)
            mdiffs.append(np.stack([np.interp(LAT_SEC, lat[o], diff[k, o])
                                    for k in range(diff.shape[0])]))
        for d_ in ds_.values():
            d_.close()
    return dict(out=out, mdiffs=mdiffs)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', help='comma-separated subset')
    args = ap.parse_args()
    models = args.models.split(',') if args.models else list(MODELS)
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    # ---- M1 ----------------------------------------------------------------
    fields, pools, used = [], [], []
    for md in models:
        t1 = time.time()
        r = model_m1(md)
        if r is None:
            print(f'[M1] {md}: cache 미비 → skip')
            continue
        fields.append(r['out'])
        pools.extend(r['mdiffs'])
        used.append(md)
        print(f'[M1] {md}: ok ({len(r["mdiffs"])} member pairs, '
              f'{time.time()-t1:.0f}s)')
    if fields:
        mm = {k: np.nanmean([f[k] for f in fields], axis=0)
              for k in fields[0]}
        pool = np.array(pools)
        pv = stats.ttest_1samp(pool, 0.0, axis=0, nan_policy='omit').pvalue
        np.savez_compressed(
            f'{OUT_DIR}/cache_m1_ramip.npz', lat=LAT2, lon=LON2,
            ivt_dconv=-mm['d_div'] * 86400.0, ivt_dqu=mm['d_Qu'],
            ivt_dqv=mm['d_Qv'], ivt_pmask=(pv < 0.05),
            si850_dconv=mm['d_q850'] * 1000.0,
            si850_dqu=mm['d_qu850'] * 1000.0, si850_dqv=mm['d_qv850'] * 1000.0,
            si850_pmask=(pv < 0.05),
            models=np.array(used), n_member_pairs=len(pools))
        print(f'[M1] MMM n={len(used)} models, pool={len(pools)} pairs -> saved')

    # ---- M2 ----------------------------------------------------------------
    fields, pools, used = [], [], []
    for md in models:
        r = model_m2(md)
        if r is None:
            print(f'[M2] {md}: cache 미비 → skip')
            continue
        fields.append(r['res'])
        pools.extend(r['mdiffs'])
        used.append(md)
        print(f'[M2] {md}: ok ({len(r["mdiffs"])} member pairs)')
    if fields:
        zs = np.nanmean([f['ssp370']['z'] for f in fields], axis=0)
        ze = np.nanmean([f['ssp370-eas126aer']['z'] for f in fields], axis=0)
        du = np.nanmean([f['ssp370-eas126aer']['u'] - f['ssp370']['u']
                         for f in fields], axis=0)
        dv = np.nanmean([f['ssp370-eas126aer']['v'] - f['ssp370']['v']
                         for f in fields], axis=0)
        pool = np.array(pools)
        pv = stats.ttest_1samp(pool, 0.0, axis=0, nan_policy='omit').pvalue
        np.savez_compressed(
            f'{OUT_DIR}/cache_m2_ramip.npz', lat=LAT2, lon=LON2,
            zg500_ssp=zs, zg500_eas=ze, dzg500=ze - zs, du850=du, dv850=dv,
            pmask=(pv < 0.05), models=np.array(used),
            n_member_pairs=len(pools))
        print(f'[M2] MMM n={len(used)} models -> saved')

    # ---- M3 ----------------------------------------------------------------
    fields, pools, used = [], [], []
    for md in models:
        r = model_m3(md)
        if r is None:
            print(f'[M3] {md}: cache 미비 → skip')
            continue
        fields.append(r['out'])
        pools.extend(r['mdiffs'])
        used.append(md)
        print(f'[M3] {md}: ok ({len(r["mdiffs"])} member pairs)')
    if fields:
        sav = dict(plev=fields[0]['s110_140']['plev'] / 100.0)  # hPa
        for sec in SECTORS:
            for k in ('dv', 'dw', 'dpsi', 'psiclim'):
                sav[f'{k}_{sec}'] = np.nanmean([f[sec][k] for f in fields],
                                               axis=0)
            sav[f'lat_{sec}'] = LAT_SEC
        pool = np.array(pools)
        pv = stats.ttest_1samp(pool, 0.0, axis=0, nan_policy='omit').pvalue
        sav['pmask_s110_140'] = pv < 0.05
        sav['pmask_s100_130'] = np.zeros_like(pv, bool)   # SI: t-test 미산출
        sav['models'] = np.array(used)
        np.savez_compressed(f'{OUT_DIR}/cache_m3_ramip.npz', **sav)
        print(f'[M3] MMM n={len(used)} models -> saved')

    print(f'\n[extract_ramip_stagem] {(time.time()-t0)/60:.1f} min')


if __name__ == '__main__':
    main()
