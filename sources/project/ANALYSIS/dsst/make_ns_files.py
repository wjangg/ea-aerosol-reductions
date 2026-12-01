#!/usr/bin/env python
"""
make_ns_files.py — 북→남(N→S) 정렬 SST/ICE 경계조건 파일 제작 (2026-08-10)
=============================================================================
배경: 모델의 nc 입력 경로가 가우시안 격자(kgau=1→kgds1=4)에 대해 GFS 관례
  (행 순서 북→남)를 가정하는데, 기존 mesm.ctrl.2015.monthly3d.nc는 남→북이라
  **남북 거울로 읽혀 왔음** (DSST_NOTES.md §6, 메모리 fixedsst-sst-reader-mirror-discovery).
수정: 소스 무수정 원칙 — 파일을 리더 관례(N→S)에 맞춰 재작성.
  ① mesm.ctrl.2015ns.monthly3d.nc      = 원본의 sst·ice·lat 행 반전 (재실행 6케이스 공통 base)
  ② mesm.x05nc05sst.2015ns.monthly3d.nc = 검증된 S→N Δ파일(mesm.x05nc05sst.2015.monthly3d.nc)의 행 반전
  lat 좌표도 함께 반전(내림차순) → 데이터-좌표 자기일관 + 리더 관례 일치 (어느 쪽을
  참조하든 정답).

검증(각 파일 재개봉):
  raw 비트단위로 out[m, i, :] == in[m, nlat-1-i, :], lat_out[i] == lat_in[nlat-1-i],
  자기 좌표로 조회한 황해 1월 SST가 겨울값(~285 K)인지 지리 확인.

실행: /home/ginseng15/.conda/envs/p3.11_cpu/bin/python make_ns_files.py
"""
from __future__ import annotations

import os
import stat

import numpy as np
import netCDF4 as nc

PAIRS = [
    ('/home/ginseng15/initial_condition/MESM/mesm.ctrl.2015.monthly3d.nc',
     '/home/ginseng15/initial_condition/MESM_DSST/mesm.ctrl.2015ns.monthly3d.nc',
     'base (sst+ice) N->S flip of mesm.ctrl.2015.monthly3d.nc'),
    ('/home/ginseng15/initial_condition/MESM_DSST/mesm.x05nc05sst.2015.monthly3d.nc',
     '/home/ginseng15/initial_condition/MESM_DSST/mesm.x05nc05sst.2015ns.monthly3d.nc',
     'base+RAMIP dSST (validated S->N file) N->S flip'),
]


def flip_copy(src: str, out: str, note: str) -> None:
    assert not os.path.exists(out), f'{out} 이미 존재 — 수동 확인 후 삭제'
    with nc.Dataset(src) as s, nc.Dataset(out, 'w', format=s.data_model) as o:
        o.setncatts({a: s.getncattr(a) for a in s.ncattrs()})
        o.history_ns = ('N->S row flip for GRIMs gaussian-input convention '
                        '(kgds=4 assumes north-first). ' + note +
                        ' make_ns_files.py 2026-08-10')
        for dn, d in s.dimensions.items():
            o.createDimension(dn, None if d.isunlimited() else len(d))
        for vn, v in s.variables.items():
            fv = getattr(v, '_FillValue', None)
            ov = o.createVariable(vn, v.dtype, v.dimensions, fill_value=fv)
            ov.setncatts({a: v.getncattr(a) for a in v.ncattrs() if a != '_FillValue'})
            v.set_auto_maskandscale(False)
            ov.set_auto_maskandscale(False)
            raw = v[:]
            if vn == 'lat':
                raw = raw[::-1]
            elif v.ndim == 3:                      # (time, lat, lon) — sst, ice
                raw = raw[:, ::-1, :]
            ov[:] = raw
    os.chmod(out, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    # 검증
    with nc.Dataset(src) as s, nc.Dataset(out) as o:
        for d in (s, o):
            for vn in d.variables:
                d[vn].set_auto_maskandscale(False)
        la0, la1 = s['lat'][:], o['lat'][:]
        assert np.array_equal(la1, la0[::-1]) and la1[0] > la1[-1], 'lat 반전 실패'
        for vn in ('sst', 'ice'):
            a0, a1 = s[vn][:], o[vn][:]
            assert np.array_equal(a1, a0[:, ::-1, :]), f'{vn} 반전 불일치'
        # 지리: 자기 좌표로 황해(36N,123E) 1월 — 겨울값이어야
        sc = float(o['sst'].scale_factor)
        i = int(np.argmin(np.abs(la1 - 36.0)))
        j = int(np.argmin(np.abs(o['lon'][:] - 123.0)))
        v = o['sst'][0, i, j] * sc
        assert 8.0 < v < 16.0, f'황해 1월 {v:.1f}°C — 겨울값 아님'
        print(f'OK: {os.path.basename(out)}  (황해 1월 {v:.2f}°C ✓, lat {la1[0]:.1f}→{la1[-1]:.1f})')


def main() -> None:
    os.makedirs('/home/ginseng15/initial_condition/MESM_DSST', exist_ok=True)
    for src, out, note in PAIRS:
        flip_copy(src, out, note)
    print('\n두 파일 제작·검증 완료 (원본 무변조, 소스 무수정)')


if __name__ == '__main__':
    main()
