#!/usr/bin/env python
"""annmap_cache의 NS판: tas·atm(ATMabs=rsdt−rsut−rsds+rsus) 연평균 맵 20년치.
케이스 = CTRLNS/BCX05NS/SO2X05NS/X05NS. land 마스크는 구 캐시에서 복사(시불변).
출력: annmap_cache_ns.npz (구 캐시는 불변)."""
import os
import numpy as np
from netCDF4 import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
D2 = '/data2/GRIMs_fixedSST'
C = ['CTRLNS', 'BCX05NS', 'SO2X05NS', 'X05NS']
NI, NJ = 192, 94
YEARS = range(2015, 2035)
out = f'{HERE}/annmap_cache_ns.npz'
if os.path.exists(out):
    print('exists'); raise SystemExit

land = np.load(f'{HERE}/annmap_cache.npz')['land']
res = {}
for c in C:
    tas = np.zeros((20, NJ, NI)); atm = np.zeros((20, NJ, NI))
    for iy, yr in enumerate(YEARS):
        at = np.zeros((NJ, NI)); aa = np.zeros((NJ, NI))
        for mm in range(1, 13):
            with Dataset(f'{D2}/{c}/{yr}/grims.{yr}{mm:02d}.monthly.nc') as f:
                at += np.asarray(f['tas'][0], float) / 12.0
                aa += (np.asarray(f['rsdt'][0], float) - np.asarray(f['rsut'][0], float)
                       - np.asarray(f['rsds'][0], float) + np.asarray(f['rsus'][0], float)) / 12.0
        tas[iy] = at; atm[iy] = aa
    res[f'tas_{c}'] = tas; res[f'atm_{c}'] = atm
    print(f'{c} done', flush=True)
np.savez_compressed(out, land=land, **res)
print(out, 'built')
