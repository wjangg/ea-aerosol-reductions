#!/usr/bin/env python3
"""GRIMs T62L47 읽기 전용 검사. 결과는 홈 아래 새 폴더에만 저장합니다.

계산식 출처: ANALYSIS/extract_vmass.py, aerosol_optics_breakdown.py.
판정 한계와 수동 확인 항목은 START_HERE_KO.md를 먼저 읽어 주십시오.
"""
import argparse
import calendar
import datetime as dt
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

FACTORS = {'CTL':(1.,1.), 'BCSO2':(.7,.4), 'BCSO2_SST':(.7,.4),
           'SO2':(1.,.4), 'BC':(.7,1.), 'CO2':(1.,1.)}
EMISSIONS = {'BC':('BC-ANTH',34), 'SO2':('SO2-AN-$',26)}
SPECIES = {'BC':((34,12.),(36,12.)), 'SO2':((26,64.),), 'SO4':((27,96.),)}
SURFACE_FIELDS = ('orog','slimsk','tsk','tas','sp')
KEEP = {('IJ-AVG-$',n) for n in (26,27,34,36)} | {
    ('BXHGHT-$',2), ('DXYP',1), ('BC-ANTH',34), ('SO2-AN-$',26),
    ('DAO-FLDS',19), ('DAO-FLDS',5), ('PEDGE-$',1), ('LANDMAP',1)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def grid():
    nodes, weights = np.polynomial.legendre.leggauss(94)
    lat = np.rad2deg(np.arcsin(nodes))[::-1]
    lon = np.arange(192)*1.875
    area = np.broadcast_to(weights[::-1,None], (94,192)).copy()
    ea = ((lat[:,None]>=18.1)&(lat[:,None]<=54.9)&
          (lon[None,:]>=93.1)&(lon[None,:]<=134.9))
    return lat, lon, area, ea


def to_nc_grid(a):
    """BPCH: 남→북/-180 시작 -> netCDF: 북→남/0 시작. 마지막 두 축만 변환."""
    return np.roll(a[...,::-1,:], 96, axis=-1)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def stamp(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def numeric_summary(a, missing=()):
    a = np.asarray(a)
    mask = np.zeros(a.shape, bool)
    for value in missing:
        mask |= a == np.asarray(value, dtype=a.dtype)
    good = a[np.isfinite(a)&~mask]
    return {'missing':int(mask.sum()), 'nan':int(np.isnan(a).sum()),
            'inf':int(np.isinf(a).sum()),
            'huge_unmasked':int((np.abs(good)>1e30).sum()),
            'min':float(good.min()) if good.size else None,
            'max':float(good.max()) if good.size else None}


def read_bpch(path, year, month):
    path = Path(path); before = stamp(path); digest = hashlib.sha256()
    data = {}; variables = {}; count = 0
    expected = (dt.datetime(year,month,1)-dt.datetime(1985,1,1)).total_seconds()/3600
    with path.open('rb') as stream:
        def take(n):
            b = stream.read(n); digest.update(b); return b
        def rec(eof=False):
            marker = take(4)
            if eof and not marker:
                return None
            require(len(marker)==4, 'BPCH 레코드 표지가 잘렸습니다.')
            n = struct.unpack('>i',marker)[0]
            require(0<n<=before[2]-stream.tell()-4, 'BPCH 레코드 길이가 잘못됐습니다.')
            b = take(n)
            require(len(b)==n and take(4)==marker, 'BPCH 끝 표지 또는 자료가 손상됐습니다.')
            return b
        require(rec().startswith(b'CTM bin 02'), '지원하지 않는 BPCH 형식입니다.')
        require(len(rec())==80, 'BPCH 제목 레코드가 다릅니다.')
        while True:
            h = rec(eof=True)
            if h is None:
                break
            require(len(h)==36, 'BPCH 격자 헤더 길이가 다릅니다.')
            model, dx, dy, half, center = struct.unpack('>20s2f2i',h)
            require(model.strip().startswith(b'GRIMS') and dx==1.875 and
                    abs(dy-180/94)<1e-6 and (half,center)==(0,1), 'T62 GRIMs BPCH 격자가 아닙니다.')
            hd = rec(); require(len(hd)==168, 'BPCH 변수 헤더 길이가 다릅니다.')
            key = (hd[:40].decode().strip(), struct.unpack('>i',hd[40:44])[0])
            unit = hd[44:84].decode().strip()
            t0,t1 = struct.unpack('>2d',hd[84:100])
            ni,nj,nl,ii,jj,ll,skip = struct.unpack('>7i',hd[140:168])
            require((ni,nj,ii,jj,ll)==(192,94,1,1,1) and 1<=nl<=100,
                    'BPCH 차원 또는 시작 인덱스가 다릅니다.')
            require(t0==expected and t1-t0==calendar.monthrange(year,month)[1]*24,
                    '완성된 해당 월 BPCH가 아닙니다: '+str(key))
            raw = rec()
            require(len(raw)==ni*nj*nl*4 and skip==len(raw)+8, 'BPCH 자료 크기가 다릅니다.')
            label = '{}:{}'.format(*key)
            require(label not in variables, 'BPCH 동일 변수/월 중복입니다.')
            a = np.frombuffer(raw, '>f4').reshape(nl,nj,ni)
            variables[label] = dict(numeric_summary(a), unit=unit, levels=nl)
            if key in KEEP:
                data[key] = a.astype(float)
            count += 1
    require(count>0, 'BPCH 자료 블록이 없습니다.')
    require(stamp(path)==before, '검사 중 BPCH가 변경됐습니다. 완성 파일로 재시도하십시오.')
    return data, {'path':str(path.resolve()), 'bytes':before[2], 'sha256':digest.hexdigest(),
                  'blocks':count, 'variables':variables}


def read_grims(path, year, month):
    path = Path(path); before = stamp(path); fields = {}; info = {}
    lat, lon, _, _ = grid()
    with Dataset(path) as nc:
        nc.set_auto_mask(False)
        require(np.allclose(nc['lat'][:],lat,atol=2e-6,rtol=0) and
                np.array_equal(nc['lon'][:],lon), 'GRIMs 좌표/방향이 예상과 다릅니다.')
        time = np.asarray(nc['time'][:])
        unit = getattr(nc['time'],'units','')
        match = re.fullmatch(r'months since (\d{4})-(\d{1,2})(?:-1)?',unit)
        require(match is not None and time.size==1 and np.isfinite(time[0]) and
                float(time[0]).is_integer(), '지원하지 않는 GRIMs 시간축입니다: '+unit)
        offset = int(match[1])*12+int(match[2])-1+int(time[0])
        require(offset==year*12+month-1, 'GRIMs 내용의 월과 요청 월이 다릅니다.')
        for name,var in nc.variables.items():
            a = np.asarray(var[:]); missing = []
            for att in ('missing_value','_FillValue'):
                if hasattr(var,att):
                    missing.extend(np.atleast_1d(getattr(var,att)))
            info[name] = dict(numeric_summary(a,missing), units=getattr(var,'units',''))
            if name in SURFACE_FIELDS:
                require(a.shape==(1,94,192), 'GRIMs 지표 변수 차원이 다릅니다: '+name)
                fields[name] = a[0].astype(float)
                for value in missing:
                    fields[name][a[0]==np.asarray(value,dtype=a.dtype)] = np.nan
    fingerprint = sha256(path)
    require(stamp(path)==before, '검사 중 GRIMs 파일이 변경됐습니다.')
    return fields, {'path':str(path.resolve()),'bytes':before[2], 'sha256':fingerprint,
                    'time_units':unit, 'variables':info}


def loading(b):
    """월평균 혼합비×월평균 공기질량으로 재구성한 기둥질량 근사값 [mg/m²]."""
    area = b[('DXYP',1)][0]; air = b[('BXHGHT-$',2)]
    require(air.shape==(47,94,192) and np.isfinite(air).all() and (air>0).all(),
            '47층 공기질량에 문제가 있습니다.')
    require(np.isfinite(area).all() and (area>0).all(), '격자 면적이 잘못됐습니다.')
    loads = {}
    for name,components in SPECIES.items():
        mass = np.zeros_like(area)
        for tracer,mw in components:
            q = b[('IJ-AVG-$',tracer)]
            require(q.shape==air.shape and np.isfinite(q).all() and (q>=0).all(),
                    '농도 또는 농도 차원에 문제가 있습니다: '+name)
            mass += (q*air*(mw/28.97)).sum(0)
        loads[name] = mass/area*1e6
    return loads, area


def emission_check(actual, ctl, ea, factor):
    require(actual.shape==ctl.shape==ea.shape, '배출량 비교 차원이 다릅니다.')
    require(np.isfinite(actual).all() and np.isfinite(ctl).all() and
            (actual>=0).all() and (ctl>=0).all(), '배출 진단에 비정상 값이 있습니다.')
    expected = ctl.copy(); expected[ea] *= factor
    # REAL*4 진단 누적의 climate2 최대 상대차 약 2e-5. 입력 .bin의 exact 검증과 구분합니다.
    bad = actual!=ctl if factor==1. else ~np.isclose(actual,expected,rtol=3e-5,atol=0)
    bad[~ea] = actual[~ea]!=ctl[~ea]  # 감축 영역 밖은 허용오차 없이 불변이어야 합니다.
    nonzero = ea&(ctl>0); ratio = actual[nonzero]/ctl[nonzero]
    delta = actual-ctl
    return {'status':'FAIL' if bad.any() else 'PASS', 'expected_factor':factor,
            'inside_bad_cells':int(bad[ea].sum()), 'outside_bad_cells':int(bad[~ea].sum()),
            'outside_changed_exact':int(np.count_nonzero(delta[~ea])),
            'inside_ratio_range':[float(ratio.min()),float(ratio.max())] if ratio.size else None,
            'inside_mass_ratio':float(actual[ea].sum()/ctl[ea].sum()) if ctl[ea].sum()>0 else None}


def within(path, root):
    return path==root or root in path.parents


def new_output_dir(value, protected):
    path = Path(value).expanduser().resolve()
    home = Path.home().resolve()
    require(path!=home and within(path,home), '분석 결과는 홈 디렉토리 아래에만 저장할 수 있습니다.')
    for source in protected:
        source = Path(source).expanduser().resolve()
        require(not within(path,source) and not within(source,path), '입력 경로와 결과 경로가 겹칩니다.')
    require(path.parent.is_dir(), '결과 폴더의 부모 디렉토리를 홈 안에 먼저 만들어 주십시오.')
    path.mkdir(exist_ok=False)
    return path


def average_maps(months, selected, year):
    days = {m:calendar.monthrange(year,m)[1] for m in selected}
    names = set.intersection(*(set(months[m]['loads']) for m in selected))
    return {s:sum(months[m]['loads'][s]*days[m] for m in selected)/sum(days.values()) for s in names}


def spatial_means(a, area):
    ea = grid()[3]
    return {'global_mg_m2':float((a*area).sum()/area.sum()),
            'EA_mg_m2':float((a*area)[ea].sum()/area[ea].sum())}


def period_summary(months, ctl, requested, year):
    selected = sorted(m for m in requested if m in months and 'loads' in months[m])
    common = sorted(m for m in selected if m in ctl and 'loads' in ctl[m])
    result = {'months':selected, 'annual':selected==list(range(1,13)),
              'comparison_months':common, 'comparison_annual':common==list(range(1,13)),
              'comparison_status':'AVAILABLE' if common else 'UNAVAILABLE', 'absolute':{},'comparison':{}}
    if selected:
        area = months[selected[0]]['area']
        for m in selected:
            require(np.array_equal(months[m]['area'],area), '월별 격자 면적이 다릅니다.')
        result['absolute'] = {s:spatial_means(a,area) for s,a in average_maps(months,selected,year).items()}
    if common:
        area = months[common[0]]['area']
        for m in common:
            require(np.array_equal(area,ctl[m]['area']), 'CTL과 격자 면적이 다릅니다.')
        baseline = average_maps(ctl,common,year)
        lat,lon,_,ea = grid()
        for s,a in average_maps(months,common,year).items():
            if s not in baseline:
                continue
            b = baseline[s]; delta = a-b
            av,bv = spatial_means(a,area),spatial_means(b,area)
            j,i = np.unravel_index(delta.argmin(),delta.shape)
            result['comparison'][s] = {'case':av,'ctl':bv,
                'change_percent':{r:100*(av[r]/bv[r]-1) if bv[r]!=0 else None for r in av},
                'maximum_decrease':{'mg_m2':float(delta[j,i]),'lat':float(lat[j]),'lon':float(lon[i]),
                                    'inside_EA':bool(ea[j,i])}}
    return result


def seasonality(months):
    needed = [12,1,2,6,7,8]
    if any(m not in months or 'nc' not in months[m] or
           not all(k in months[m]['nc'] for k in ('tsk','slimsk')) for m in needed):
        return {'status':'UNAVAILABLE','reason':'DJF/JJA의 GRIMs 완성 월 자료가 부족합니다.'}
    if any(not np.isfinite(months[m]['nc'][v]).all() for m in needed for v in ('tsk','slimsk')):
        return {'status':'FAIL','reason':'계절 평균에 사용할 수온 또는 마스크에 비정상 값이 있습니다.'}
    lat,lon,weights,_ = grid()
    ocean = np.logical_and.reduce([months[m]['nc']['slimsk']==0 for m in needed])
    result = {'status':'REVIEW','note':'북·남반구 계절 방향을 수치로 확인하십시오. 자동 물리 정상 판정은 아닙니다.'}
    for name,lo,hi,x0,x1 in [('EA_ocean',20,45,120,145),('N_Pacific',25,45,150,220),('S_Pacific',-45,-25,150,220)]:
        mask = ocean&(lat[:,None]>=lo)&(lat[:,None]<=hi)&(lon[None,:]>=x0)&(lon[None,:]<=x1)
        if not mask.any():
            result[name] = {'status':'UNAVAILABLE'}; continue
        means = {m:float(((months[m]['nc']['tsk']-273.15)*weights)[mask].sum()/weights[mask].sum()) for m in needed}
        result[name] = {'cells':int(mask.sum())}
        for season,mm in [('DJF',[12,1,2]),('JJA',[6,7,8])]:
            # 요청 연도의 실제 월별 일수를 사용합니다.
            days = [months[m]['days'] for m in mm]
            result[name][season+'_C'] = float(np.dot([means[m] for m in mm],days)/sum(days))
    return result


def log_evidence(spec):
    result = {'status':'UNAVAILABLE','logs':[], 'binary':None,
              'unverified':'실제 잡의 바이너리/옵션 대응, SST 원본, 재시작 일관성은 지침에 따라 별도로 확인하십시오.'}
    expected = 419.350 if spec['kind']=='CO2' else 399.949
    for value in spec.get('logs',[]):
        path = Path(value).expanduser()
        if not path.is_file():
            result['logs'].append({'path':str(path),'status':'UNAVAILABLE'}); continue
        text = path.read_text(errors='replace')
        co2 = [float(x) for x in re.findall(r'GHGS_CMIP: CO2\s*=\s*([0-9.]+)',text)]
        root = spec.get('emission_dir')
        result['logs'].append({'path':str(path.resolve()),'co2_ppm':co2,
            'status':('PASS' if all(abs(x-expected)<1e-6 for x in co2) else 'FAIL') if co2 else 'UNAVAILABLE',
            'emission_root_present':str(Path(root).expanduser()) in text if root else None,
            'note':'로그 문구의 확인이며 실행 파일 전체의 물리 옵션 검증은 아닙니다.'})
    if spec.get('binary'):
        path = Path(spec['binary']).expanduser()
        if path.is_file():
            result['binary'] = {'path':str(path.resolve()),'sha256':sha256(path)}
    states = [x['status'] for x in result['logs']]
    if states:
        result['status'] = 'FAIL' if 'FAIL' in states else ('PASS' if all(s=='PASS' for s in states) else 'UNAVAILABLE')
    return result


def run(config, output):
    year = int(config.get('year',2015)); requested = config.get('months',list(range(1,13)))
    require(1985<=year<=2100 and requested and all(type(m) is int and 1<=m<=12 for m in requested)
            and len(set(requested))==len(requested), '연도 또는 월 목록이 잘못됐습니다.')
    requested = sorted(requested)
    ctl = dict(config.get('ctl') or {}, name='CTL',kind='CTL')
    specs = [ctl]+config['experiments']; require(len(specs)>1, '실험을 한 개 이상 지정하십시오.')
    names = set(); protected = []
    for s in specs:
        require(re.fullmatch(r'[A-Za-z0-9_-]+',s['name']) is not None and s['name'] not in names,
                '실험 이름이 중복되거나 파일명으로 사용할 수 없습니다.')
        names.add(s['name']); require(s['kind'] in FACTORS, '알 수 없는 실험 종류입니다.')
        for k in ('grims_dir','bpch_dir'):
            if s.get(k):
                path = Path(s[k]).expanduser(); require(path.is_absolute(), '입력은 절대경로로 지정하십시오.')
                require(not any(x.endswith('.incomplete') for x in path.parts), '미완성 보관 폴더는 검사 대상으로 지정하지 마십시오.')
                protected.append(path)
        protected.extend(Path(p).expanduser().parent for p in s.get('logs',[]))
        for k in ('binary','emission_dir'):
            if s.get(k):
                path = Path(s[k]).expanduser()
                protected.append(path.parent if k=='binary' else path)
                protected.append(path.resolve().parent if k=='binary' else path.resolve())
    require(any(s.get('grims_dir') or s.get('bpch_dir') for s in specs), '설정 예제의 현지 입력 경로를 먼저 채워 주십시오.')
    destination = new_output_dir(output,protected)
    report = {'year':year,'requested_months':requested,'status':'검사 수행 결과입니다. 전체 정상 판정이 아닙니다.',
              'output':str(destination),'cases':{},'findings':[], 'limitations':[
                  'loading은 월평균 혼합비×월평균 공기질량으로 재구성한 근사값입니다.',
                  'SO2는 전구기체, SO4는 tracer 27 단독 질량이며 NH4·NO3를 합치지 않습니다.',
                  '표본 기간/초기 적응/기상 변동 때문에 loading 또는 AOD에 배출 감축률을 강제하지 마십시오.']}
    store = {}; maps = {}; ea = grid()[3]
    def finding(state,case,month,item,detail):
        report['findings'].append(dict(status=state,case=case,month=month,item=item,detail=detail))
    for s in specs:
        name = s['name']; store[name] = {}; case = report['cases'][name] = {'kind':s['kind'],'months':{},'runtime':log_evidence(s)}
        for month in requested:
            print('{} {:04d}-{:02d} 검사 중'.format(name,year,month),flush=True)
            entry = store[name][month] = {'days':calendar.monthrange(year,month)[1]}
            row = case['months'][month] = {}
            for kind,filename,reader in [('grims','grims.{:04d}{:02d}.monthly.nc'.format(year,month),read_grims),
                                         ('bpch','ctm.bpch.{:04d}{:02d}0100'.format(year,month),read_bpch)]:
                folder = s.get(kind+'_dir'); path = Path(folder).expanduser()/filename if folder else None
                if path is None or not path.is_file():
                    row[kind] = {'status':'UNAVAILABLE','path':str(path) if path else None}
                    continue
                try:
                    values,info = reader(path,year,month); row[kind] = dict(info,status='READ_OK')
                    for var,stats in info['variables'].items():
                        if (stats['nan'] or stats['inf'] or stats['huge_unmasked'] or
                            (kind=='grims' and var in SURFACE_FIELDS and stats['missing'])):
                            finding('FAIL',name,month,kind+':'+var,stats)
                    if kind=='grims':
                        entry['nc'] = values
                    else:
                        values = {k:to_nc_grid(a) for k,a in values.items()}
                        entry['emissions'] = {sp:values[k].sum(0) for sp,k in EMISSIONS.items() if k in values}
                        entry['met'] = {v:values[k][0]*f for k,v,f in [
                            (('DAO-FLDS',19),'tsk',1), (('DAO-FLDS',5),'tas',1), (('PEDGE-$',1),'sp',100)] if k in values}
                        try:
                            entry['loads'],entry['area'] = loading(values)
                        except KeyError as ex:
                            finding('UNAVAILABLE',name,month,'loading','필수 진단 누락: '+str(ex))
                except (ValueError,OSError,KeyError,RuntimeError) as ex:
                    row[kind] = {'status':'FAIL','path':str(path),'reason':str(ex)}
                    finding('FAIL',name,month,kind,str(ex))
            if 'met' in entry and 'nc' in entry:
                row['chem_grims_alignment'] = {}
                for var,a in entry['met'].items():
                    if var in entry['nc']:
                        b = entry['nc'][var]
                        if np.isfinite(a).all() and np.isfinite(b).all():
                            row['chem_grims_alignment'][var] = {
                                'status':'REVIEW','rmse':float(np.sqrt(np.mean((a-b)**2))),
                                'NS_flipped_rmse':float(np.sqrt(np.mean((a[::-1]-b)**2))),
                                'lon180_shift_rmse':float(np.sqrt(np.mean((np.roll(a,96,axis=1)-b)**2)))}
                        else:
                            row['chem_grims_alignment'][var] = {'status':'FAIL','reason':'결측 또는 비정상 값으로 공간 비교가 불가능합니다.'}
            baseline = store['CTL'].get(month,{})
            if name!='CTL':
                row['emission_comparison'] = {}
                for sp,factor in zip(('BC','SO2'),FACTORS[s['kind']]):
                    a = entry.get('emissions',{}).get(sp); b = baseline.get('emissions',{}).get(sp)
                    if a is None or b is None:
                        row['emission_comparison'][sp] = {'status':'UNAVAILABLE'}
                    else:
                        try:
                            check = emission_check(a,b,ea,factor); row['emission_comparison'][sp] = check
                            if check['status']=='FAIL': finding('FAIL',name,month,'emission_'+sp,check)
                        except ValueError as ex:
                            finding('FAIL',name,month,'emission_'+sp,str(ex))
                if 'nc' in entry and 'nc' in baseline:
                    row['grims_vs_ctl'] = {}
                    for v in ('orog','slimsk'):
                        if v in entry['nc'] and v in baseline['nc']:
                            mismatch = int(np.count_nonzero(entry['nc'][v]!=baseline['nc'][v]))
                            row['grims_vs_ctl'][v] = {'status':'PASS' if mismatch==0 else 'FAIL','mismatch':mismatch}
                            if mismatch: finding('FAIL',name,month,v,row['grims_vs_ctl'][v])
                    if all(v in entry['nc'] and v in baseline['nc'] for v in ('slimsk','tsk')):
                        ocean = (entry['nc']['slimsk']==0)&(baseline['nc']['slimsk']==0)
                        diff = entry['nc']['tsk']-baseline['nc']['tsk']
                        valid = all(np.isfinite(data[v]).all() for data in (entry['nc'],baseline['nc']) for v in ('slimsk','tsk'))
                        mx = float(np.max(np.abs(diff[ocean]))) if valid and ocean.any() else None
                        state = ('FAIL' if mx is None else 'REVIEW' if s['kind']=='BCSO2_SST'
                                 else 'PASS' if mx<=1e-4 else 'FAIL')
                        row['grims_vs_ctl']['ocean_tsk'] = {'status':state,'max_abs_K':mx,
                            'note':'BCSO2_SST는 SST 변화가 의도되어 입력 SST와 별도로 대조해야 합니다.'}
                        if state=='FAIL': finding('FAIL',name,month,'ocean_tsk',row['grims_vs_ctl']['ocean_tsk'])
        case['loading'] = period_summary(store[name],store['CTL'],requested,year)
        case['seasonality'] = seasonality(store[name])
        selected = case['loading']['months']; common = case['loading']['comparison_months']
        if selected:
            for sp,a in average_maps(store[name],selected,year).items(): maps[name+'_'+sp+'_mg_m2'] = a
        if name!='CTL' and common:
            reference = average_maps(store['CTL'],common,year)
            for sp,a in average_maps(store[name],common,year).items(): maps[name+'_minus_CTL_'+sp+'_mg_m2'] = a-reference[sp]
    report['findings_note'] = 'findings가 비어 있어도 UNAVAILABLE/REVIEW와 수동 점검 항목은 남습니다.'
    with (destination/'report.json').open('x') as f: json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    with (destination/'config_used.json').open('x') as f: json.dump(config,f,ensure_ascii=False,indent=2)
    lat,lon,_,ea = grid()
    with (destination/'loading_maps.npz').open('xb') as f: np.savez_compressed(f,lat=lat,lon=lon,EA_mask=ea,**maps)
    lines = ['# GRIMs 출력 검사 결과','', '원본을 수정하지 않았습니다. PASS는 해당 검사 항목에만 적용됩니다.',
             'UNAVAILABLE=미검증, REVIEW=사람의 검토 필요. 오류가 0개여도 전체 정상 판정이 아닙니다.','',
             '단위: mg/m². 월평균장으로 재구성한 loading 근사값입니다.','',
             '| 실험 | 물질 | 비교 월 | CTL 동아시아 | 실험 동아시아 | 변화율 | CTL 전 지구 | 실험 전 지구 | 변화율 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for name,c in report['cases'].items():
        if name=='CTL': continue
        ls = c['loading']
        for sp,val in ls['comparison'].items():
            a,b,pct = val['case'],val['ctl'],val['change_percent']
            lines.append('| {} | {} | {}{} | {:.4f} | {:.4f} | {} | {:.4f} | {:.4f} | {} |'.format(
                name,sp,','.join(map(str,ls['comparison_months'])),' (연평균)' if ls['comparison_annual'] else ' (부분 기간)',
                b['EA_mg_m2'],a['EA_mg_m2'],pct['EA_mg_m2'],b['global_mg_m2'],a['global_mg_m2'],pct['global_mg_m2']))
        lines += ['', '## '+name, '', 'loading 비교 상태: '+ls['comparison_status'],
                  '계절성: '+json.dumps(c['seasonality'],ensure_ascii=False),
                  '실행 로그 확인: '+json.dumps(c['runtime'],ensure_ascii=False)]
    lines += ['', '## 발견 사항', '']
    lines += ['- '+json.dumps(x,ensure_ascii=False) for x in report['findings']] or ['- 자동 수치 검사에서 등록된 발견 사항이 없습니다. 미검증 항목은 report.json을 확인하십시오.']
    lines += ['', '## 판정 한계', '']+['- '+x for x in report['limitations']]
    with (destination/'REPORT_KO.md').open('x') as f: f.write('\n'.join(lines)+'\n')
    print('검사 결과 저장: '+str(destination),flush=True)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,help='홈에 복사하여 현지 경로를 채운 JSON 설정')
    parser.add_argument('--output',required=True,help='홈 아래 아직 존재하지 않는 결과 폴더')
    args = parser.parse_args()
    with Path(args.config).expanduser().open() as f: config = json.load(f)
    run(config,args.output)
