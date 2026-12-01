"""
config.py — RAMIP CEDA download common config
==============================================

본 모듈은 RAMIP 다운로드 스크립트들이 공유하는 모델/멤버/변수/경로 매트릭스를
정의한다. 코드가 아닌 데이터만 보유 (import 시 side-effect 없음).

CEDA archive
------------
- Path: /badc/cmip6/data/CMIP6Plus/RAMIP/<institute>/<model>/<exp>/<member>/<table>/<var>/<grid>/<version>/*.nc
- HTTPS root: https://dap.ceda.ac.uk/badc/cmip6/data/CMIP6Plus/RAMIP/
- 인증: bearer token (CEDA Token API, 3-day TTL). 토큰 파일 = ~/.ceda_token (default).

Storage
-------
- Local mirror: /geodata1/RAMIP/<institute>/<model>/<exp>/<member>/<table>/<var>/<grid>/<version>/*.nc
  (즉 CEDA root 이하 디렉토리 구조 그대로 보존)

Reference: handoff Round 7 — RAMIP CEDA 구조 정찰 결과 + APmon vs APmonLev 정밀 검증.
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple, Union

# ─────────────────────────────────────────────────────────────────────────────
# 1. 경로 / 인증
# ─────────────────────────────────────────────────────────────────────────────
RAMIP_ROOT_LOCAL = '/geodata1/RAMIP'
CEDA_BASE = 'https://dap.ceda.ac.uk/badc/cmip6/data/CMIP6Plus/RAMIP'

TOKEN_FILE_DEFAULT = os.path.expanduser('~/.ceda_token')
TOKEN_FILE = os.environ.get('CEDA_TOKEN_FILE', TOKEN_FILE_DEFAULT)

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')


# ─────────────────────────────────────────────────────────────────────────────
# 2. 모델 매트릭스 — handoff Round 7 CEDA recon 결과 (8 모델 × 10 mem)
# ─────────────────────────────────────────────────────────────────────────────
# (institute, variant_label, members)
# members: list[int] (그냥 r{n} 매핑) 또는 dict[exp -> list[int]] (실험별 r 다른 모델)
RAMIP_MODELS: Dict[str, Tuple[str, str, Union[List[int], Dict[str, List[int]]]]] = {
    'UKESM1-0-LL': (
        'MOHC', 'i1p1f2',
        [1, 2, 3, 4, 8, 9, 10, 11, 12, 16],
    ),
    'CESM2': (
        'NCAR', 'i1p1f1',
        list(range(1, 11)),
    ),
    'CanESM5-1': (
        'CCCma', 'i1p1f1',
        list(range(1, 11)),
    ),
    'EC-Earth3-AerChem': (
        'EC-Earth-Consortium', 'i1p1f1',
        {  # ssp370 r5-14, eas r1-10 (CEDA recon 결과)
            'ssp370': list(range(5, 15)),
            'ssp370-eas126aer': list(range(1, 11)),
        },
    ),
    'NorESM2-LM': (
        'NCC', 'i1p1f1',
        list(range(1, 11)),
    ),
    'MRI-ESM2-0': (
        'MRI', 'i1p1f1',
        list(range(101, 111)),
    ),
    'CNRM-ESM2-1': (
        'CNRM-CERFACS', 'i1p1f2',
        list(range(1, 11)),
    ),
    'GISS-E2-1-G': (
        'NASA-GISS', 'i1p3f1',
        list(range(1, 11)),
    ),
    'MIROC6': (
        'MIROC', 'i1p1f1',
        list(range(1, 11)),
    ),
}


def members_of(model: str, exp: str) -> List[str]:
    """Return list of full member labels (e.g. 'r1i1p1f1') for given (model, exp)."""
    inst, variant, m = RAMIP_MODELS[model]
    if isinstance(m, dict):
        nums = m[exp]
    else:
        nums = m
    return [f'r{n}{variant}' for n in nums]


def institute_of(model: str) -> str:
    return RAMIP_MODELS[model][0]


# ─────────────────────────────────────────────────────────────────────────────
# 3. 실험 set — Round 7 사용자 결정
# ─────────────────────────────────────────────────────────────────────────────
EXPS = ('ssp370', 'ssp370-eas126aer')


# ─────────────────────────────────────────────────────────────────────────────
# 4. 변수 → table 매핑 + Tier 분류
# ─────────────────────────────────────────────────────────────────────────────
VAR_TABLE: Dict[str, str] = {
    # 2D APmon
    'tas': 'APmon', 'hurs': 'APmon', 'huss': 'APmon', 'ps': 'APmon', 'pr': 'APmon',
    'psl': 'APmon', 'hfls': 'APmon', 'hfss': 'APmon',
    'rsds': 'APmon', 'rsdscs': 'APmon',
    'ts': 'APmon', 'tasmax': 'APmon', 'tasmin': 'APmon',
    'evspsbl': 'APmon', 'clt': 'APmon',
    # 3D APmon (plev19 standard CMIP6 levels)
    'ta': 'APmon', 'ua19': 'APmon', 'va19': 'APmon',
    'wap': 'APmon', 'zg': 'APmon', 'hus19': 'APmon',
    # AEmon (aerosol)
    'od550aer': 'AEmon', 'abs550aer': 'AEmon',
    'od550so4': 'AEmon', 'od550bc': 'AEmon',
    # OPmon (ocean, Tier 3 only)
    'tos': 'OPmon', 'hfds': 'OPmon', 'mlotst': 'OPmon', 'sos': 'OPmon',
}

TIER_VARS: Dict[int, List[str]] = {
    1: ['tas', 'hurs', 'ps', 'pr', 'od550aer', 'hus19'],
    2: ['psl', 'hfls', 'hfss', 'rsds', 'rsdscs', 'clt', 'evspsbl', 'ts',
        'ta', 'ua19', 'va19', 'wap', 'zg'],
    3: ['abs550aer', 'od550so4', 'od550bc', 'tos', 'hfds', 'mlotst', 'sos'],
}


# ─────────────────────────────────────────────────────────────────────────────
# 5. wget 옵션 (download_all.py 가 사용)
# ─────────────────────────────────────────────────────────────────────────────
WGET_BASE_OPTS: List[str] = [
    '-e', 'robots=off',
    '--no-check-certificate',
    '--no-parent',
    '-c',                                    # resume-safe
    '--tries=20',
    '--timeout=600',
    '--waitretry=30',
    '--read-timeout=600',
    '--retry-on-http-error=503,429,500,502,504',
    '--reject', 'index.html*',
    '-nv',                                   # less verbose, but keep error reporting
]


# ─────────────────────────────────────────────────────────────────────────────
# 6. helpers
# ─────────────────────────────────────────────────────────────────────────────
def read_token() -> str:
    """Read CEDA bearer token from TOKEN_FILE. Strip newline/whitespace."""
    if not os.path.isfile(TOKEN_FILE):
        raise FileNotFoundError(
            f'Token file {TOKEN_FILE} not found. Paste raw bearer token (no "Bearer " '
            f'prefix) into this file with `chmod 600`.'
        )
    with open(TOKEN_FILE, 'r') as f:
        tok = f.read().strip()
    if not tok:
        raise ValueError(f'{TOKEN_FILE} is empty.')
    if tok.lower().startswith('bearer '):
        tok = tok[7:]
    return tok


def remote_dir(institute: str, model: str, exp: str, member: str,
               table: str, var: str) -> str:
    """Return CEDA HTTPS directory for given (model × exp × member × var)."""
    return (f'{CEDA_BASE}/{institute}/{model}/{exp}/{member}/'
            f'{table}/{var}/')


def local_dir(institute: str, model: str, exp: str, member: str,
              table: str, var: str) -> str:
    """Local mirror dir (same hierarchy as CEDA, rooted at RAMIP_ROOT_LOCAL)."""
    return (f'{RAMIP_ROOT_LOCAL}/{institute}/{model}/{exp}/{member}/'
            f'{table}/{var}/')


def expand_units(tier: int, models=None, exps=None,
                 members_override=None) -> List[Dict]:
    """Return list of dicts, one per (model × exp × member × var) unit.

    Each unit dict: institute, model, exp, member, table, var, remote, local.
    Used by download_all.py and verify.py.
    """
    if models is None:
        models = list(RAMIP_MODELS)
    if exps is None:
        exps = list(EXPS)
    vars_ = TIER_VARS[tier]

    out = []
    for model in models:
        inst = institute_of(model)
        for exp in exps:
            mems = (members_override if members_override is not None
                    else members_of(model, exp))
            for mem in mems:
                for var in vars_:
                    table = VAR_TABLE[var]
                    out.append(dict(
                        institute=inst, model=model, exp=exp, member=mem,
                        table=table, var=var,
                        remote=remote_dir(inst, model, exp, mem, table, var),
                        local=local_dir(inst, model, exp, mem, table, var),
                    ))
    return out


if __name__ == '__main__':
    # Self-test: print summary of all tiers × matrix.
    for tier in (1, 2, 3):
        units = expand_units(tier)
        n_units = len(units)
        n_models = len({u['model'] for u in units})
        n_exps = len({u['exp'] for u in units})
        n_vars = len({u['var'] for u in units})
        print(f'Tier {tier}: {n_units} download units '
              f'({n_models} models × {n_exps} exps × ~10 mem × {n_vars} vars)')
    print(f'\nToken file: {TOKEN_FILE}')
    print(f'Local root: {RAMIP_ROOT_LOCAL}')
    print(f'CEDA base:  {CEDA_BASE}')
