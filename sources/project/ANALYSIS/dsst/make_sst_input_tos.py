#!/usr/bin/env python
"""
make_sst_input_tos.py — tos 기반 ΔSST 경계조건 파일 제작 + 전구간 검증 (2026-08-21)
=============================================================================
make_sst_input.py(v2, raw-space 가산)와 동일 로직·검증. 차이:
  - PRODUCT = dsst_product_tos.npz (tos 기반, 8모델)
  - 산출: mesm.x05nc05sst_tos.2015.monthly3d.nc   (S→N, 중간산물)
          mesm.x05nc05sst_tos.2015ns.monthly3d.nc (N→S, 모델 투입용)
  - N→S 변환은 make_ns_files.flip_copy 재사용(비트 반전 검증+황해 1월 지리검증 내장)
  - ★최종 end-to-end 검증: NS 파일 − NS base(ctrl ns) 증분이 Δ(applied)의 남북
    반전과 raw 양자화 이내 일치 + EA seas 월별 증분 = product + lat 내림차순

실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python make_sst_input_tos.py
"""
from __future__ import annotations

import os
import stat
import sys

import numpy as np
import netCDF4 as nc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_ns_files import flip_copy

SRC = '/home/ginseng15/initial_condition/MESM/mesm.ctrl.2015.monthly3d.nc'
OUT_DIR = '/home/ginseng15/initial_condition/MESM_DSST'
OUT_SN = os.path.join(OUT_DIR, 'mesm.x05nc05sst_tos.2015.monthly3d.nc')
OUT_NS = os.path.join(OUT_DIR, 'mesm.x05nc05sst_tos.2015ns.monthly3d.nc')
BASE_NS = os.path.join(OUT_DIR, 'mesm.ctrl.2015ns.monthly3d.nc')
PRODUCT = '/geodata3/ginseng15/dsst/dsst_product_tos.npz'


def make_sn() -> np.ndarray:
    z = np.load(PRODUCT)
    dga = np.asarray(z['dsst_gauss_applied'], np.float64)
    assert not os.path.exists(OUT_SN), f'{OUT_SN} 이미 존재 — 수동 확인 후 삭제'
    with nc.Dataset(SRC) as s:
        sv = s['sst']
        scale = float(sv.scale_factor)
        fill_raw = int(sv._FillValue)
        with nc.Dataset(OUT_SN, 'w', format=s.data_model) as o:
            o.setncatts({a: s.getncattr(a) for a in s.ncattrs()})
            o.history_dsst = ('sst += RAMIP MMM dSST from tos/OPmon, 8 models '
                              '(eas126aer - ssp370, 2035-2049; MIROC6 grid-fix '
                              'applied; ice-rule + freezing-floor; raw-space '
                              'round(dSST/scale); build_dsst_tos.py + '
                              'make_sst_input_tos.py, 2026-08-21). '
                              'ice unchanged from mesm.ctrl.2015.monthly3d.nc')
            for dn, d in s.dimensions.items():
                o.createDimension(dn, None if d.isunlimited() else len(d))
            for vn, v in s.variables.items():
                fv = getattr(v, '_FillValue', None)
                ov = o.createVariable(vn, v.dtype, v.dimensions, fill_value=fv)
                ov.setncatts({a: v.getncattr(a) for a in v.ncattrs()
                              if a != '_FillValue'})
                v.set_auto_maskandscale(False)
                ov.set_auto_maskandscale(False)
                raw = v[:]
                if vn == 'sst':
                    add_raw = np.where(np.isfinite(dga),
                                       np.rint(dga / scale), 0.0).astype(np.int32)
                    r32 = raw.astype(np.int32)
                    new = np.where(r32 == fill_raw, r32, r32 + add_raw)
                    assert new.min() >= -32768 and new.max() <= 32767
                    raw = new.astype(v.dtype)
                ov[:] = raw
    os.chmod(OUT_SN, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    # 검증 1 (S→N 단계, make_sst_input.py v2와 동일)
    with nc.Dataset(SRC) as s, nc.Dataset(OUT_SN) as o:
        for d, vn in ((s, 'sst'), (o, 'sst'), (s, 'ice'), (o, 'ice')):
            d[vn].set_auto_maskandscale(False)
        raw0 = s['sst'][:].astype(np.int32)
        raw1 = o['sst'][:].astype(np.int32)
        land = raw0 == -999
        inc = (raw1 - raw0) * 0.01
        ok = np.isfinite(dga) & ~land
        err = np.max(np.abs(inc[ok] - dga[ok]))
        assert err <= 0.00501, f'증분 불일치 max={err}'
        assert np.array_equal(land, raw1 == -999), '육지 fill 불일치'
        assert (inc[~ok & ~land] == 0).all(), '비적용 해양 격자 변조'
        assert np.array_equal(s['ice'][:], o['ice'][:]), 'ice 변조'
        sst1 = np.where(land, np.nan, raw1 * 0.01)
        changed = inc != 0
        assert np.nanmin(sst1[changed]) >= -1.8 - 0.00501, '결빙점 floor 위반'
        print(f'[S→N 검증] 증분 max err {err:.2e} K ≤ 0.005 ✓  육지·ice 비트동일 ✓  floor ✓',
              flush=True)
    return dga


def verify_ns(dga: np.ndarray) -> None:
    """최종 NS 파일 end-to-end 검증 (base ns 대비 증분 = Δ의 남북 반전)."""
    z = np.load(PRODUCT)
    with nc.Dataset(BASE_NS) as b, nc.Dataset(OUT_NS) as o:
        for d in (b, o):
            d['sst'].set_auto_maskandscale(False)
        lat = np.asarray(o['lat'][:], float)
        lon = np.asarray(o['lon'][:], float)
        assert lat[0] > lat[-1], 'NS 파일 lat이 내림차순(북→남)이 아님'
        r0 = b['sst'][:].astype(np.int32)
        r1 = o['sst'][:].astype(np.int32)
        land = r0 == -999
        assert np.array_equal(land, r1 == -999), 'NS 육지 fill 불일치'
        inc = (r1 - r0) * 0.01
        dga_ns = dga[:, ::-1, :]                       # Δ를 같은 규약(N→S)으로
        ok = np.isfinite(dga_ns) & ~land
        err = np.max(np.abs(inc[ok] - dga_ns[ok]))
        assert err <= 0.00501, f'NS end-to-end 증분 불일치 max={err}'
        # 지리: EA seas 월별 증분 (파일 자기 좌표 기준) vs product 1° 박스값
        LA, LO = np.meshgrid(lat, lon, indexing='ij')
        box = (LA >= 20) & (LA <= 53) & (LO >= 95) & (LO <= 133)
        w = np.cos(np.deg2rad(LA))
        print('[NS end-to-end] 월별 EA seas 증분 (파일 좌표로 직접 계산):', flush=True)
        for m in range(12):
            sel = box & ~land[m]
            v = np.sum(inc[m][sel] * w[sel]) / np.sum(w[sel])
            print(f'  month {m+1:2d}: {v:+.4f} K', flush=True)
        # 남반구 오적용 여부: 남위 20-53도 박스 증분은 ~0이어야 (EA 신호가 남에 없음)
        sbox = (LA <= -20) & (LA >= -53) & (LO >= 95) & (LO <= 133)
        sel = sbox & ~land.all(0)
        v_s = np.mean([np.sum(inc[m][sbox & ~land[m]] * w[sbox & ~land[m]])
                       / np.sum(w[sbox & ~land[m]]) for m in range(12)])
        v_n = np.mean([np.sum(inc[m][box & ~land[m]] * w[box & ~land[m]])
                       / np.sum(w[box & ~land[m]]) for m in range(12)])
        print(f'[남북 배치 확인] 북(EA박스) 평균 {v_n:+.4f} K vs 남(거울박스) {v_s:+.4f} K '
              f'— 북이 커야 정상', flush=True)
        assert v_n > 0.15 and abs(v_s) < 0.5 * v_n, '남북 배치 의심!'
        print(f'[NS end-to-end] max err {err:.2e} K ✓  lat 내림차순 ✓', flush=True)


def main() -> None:
    dga = make_sn()
    assert not os.path.exists(OUT_NS), f'{OUT_NS} 이미 존재'
    flip_copy(OUT_SN, OUT_NS, 'base+RAMIP dSST(tos, 8-model) S->N file N->S flip')
    verify_ns(dga)
    print(f'\n완료: {OUT_NS}')
    print('(잡 교체는 별도 승인 후: 기존 mesm.x05nc05sst.2015ns.monthly3d.nc를 '
          '.tsbased 이름으로 보존 → tos NS 파일을 잡 참조명으로 배치)')


if __name__ == '__main__':
    main()
