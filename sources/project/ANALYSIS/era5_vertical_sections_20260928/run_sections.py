#!/usr/bin/env python
"""ERA5 q-only sections. Existing analyses and raw files are read-only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from netCDF4 import Dataset, num2date
from scipy import stats
from sections import fixed_valid, band_average, common925

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent/'era5_moistening_process_20260928'
sys.path.insert(0, str(PREVIOUS))
from analysis_core import grid_slope, slope_summary, contrast_for_windows

SUBSET = HERE.parent/'era5_humidity_followup_20260910/era5_monthly_subset.nc'
RAW = Path('/geodata3/ERA5/monthly/specific-humidity')
YEARS = np.arange(1999, 2024)
LEVELS = np.array([1000,975,950,925,900,875,850,825,800,775,750,700,650,600,550,500])
CONFIG = dict(years=YEARS.tolist(), months=[6,7,8], levels_hpa=LEVELS.tolist(),
    EW=dict(lat=[25,35],lon=[100,145]), NS=dict(lat=[15,50],lon=[110,125]),
    fixed_mask='all 75 months sp>=level and finite q; no derivative stencil',
    JJA='equal monthly weighting', weight='cos(latitude)',
    mean_difference='2011-2023 minus 1999-2011; common 2011 cancels in CI', trend='2011-2023 OLS')


def floats(a):
    return np.asarray(np.ma.filled(a, np.nan), float)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(text):
    line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {text}'
    print(line, flush=True)
    with (HERE/'execution.log').open('a') as f:
        f.write(line+'\n')


def json_write(name, data):
    temporary = HERE/(name+'.partial')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(HERE/name)


def read_raw_q(path, year, lat, lon, levels=LEVELS):
    with Dataset(path) as d:
        t = d['valid_time']
        dates = num2date(t[:], t.units, getattr(t,'calendar','standard'))
        ti = [i for i,x in enumerate(dates) if x.month in (6,7,8)]
        assert [dates[i].month for i in ti] == [6,7,8] and all(dates[i].year == year for i in ti)
        assert d['q'].units == 'kg kg**-1' and d['q'].GRIB_stepType == 'avgua'
        assert d['pressure_level'].units == 'hPa'
        assert d['q'].dimensions == ('valid_time','pressure_level','latitude','longitude')
        rp = floats(d['pressure_level'][:])
        pi = [int(np.flatnonzero(rp == lev)[0]) for lev in levels]
        rlat,rlon = floats(d['latitude'][:]),floats(d['longitude'][:])
        iy = np.flatnonzero((rlat >= lat.min()) & (rlat <= lat.max()))
        ix = np.flatnonzero((rlon >= lon.min()) & (rlon <= lon.max()))
        np.testing.assert_array_equal(rlat[iy], lat); np.testing.assert_array_equal(rlon[ix], lon)
        value = floats(d['q'][ti,pi,slice(iy[0],iy[-1]+1),slice(ix[0],ix[-1]+1)])
        assert value.shape == (3,len(levels),len(lat),len(lon))
        return value


def source_manifest():
    paths = [SUBSET, PREVIOUS/'analysis_core.py'] + [RAW/f'{year}.nc' for year in YEARS]
    rows = []
    for path in paths:
        stat = path.stat()
        r = dict(path=str(path),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        if path.suffix == '.py': r['sha256'] = digest(path)
        rows.append(r)
    return rows


def signature(manifest):
    return hashlib.sha256(json.dumps(dict(config=CONFIG,sources=manifest),sort_keys=True).encode()).hexdigest()


def provenance(ds, sig):
    ds.complete = 0; ds.signature = sig
    ds.config = json.dumps(CONFIG,sort_keys=True)
    ds.code_sha256 = json.dumps({k:digest(HERE/k) for k in ('sections.py','run_sections.py')},sort_keys=True)


def coords(ds, coordinates):
    for name,values in coordinates.items():
        ds.createDimension(name,len(values)); ds.createVariable(name,'f8',(name,))[:] = values


def put(ds, name, data, dims, unit='1'):
    v = ds.createVariable(name,'f8',dims,zlib=True,complevel=2,fill_value=np.nan)
    v[:] = data; v.units = unit


def extract(sig):
    target = HERE/'annual_q.nc'
    if target.exists():
        with Dataset(target) as d:
            assert d.complete == 1 and d.signature == sig
        log('Using completed matching annual q extraction')
        return
    with Dataset(SUBSET) as old:
        assert old.complete == 1
        np.testing.assert_array_equal(old['year'][:],YEARS)
        np.testing.assert_array_equal(old['month'][:],[6,7,8])
        assert old['sp'].units == 'Pa'
        lat0,lon0 = floats(old['lat'][:]),floats(old['lon'][:])
        iy = np.flatnonzero((lat0 >= 15) & (lat0 <= 50))
        ix = np.flatnonzero((lon0 >= 100) & (lon0 <= 145))
        sy,sx = slice(iy[0],iy[-1]+1),slice(ix[0],ix[-1]+1)
        lat,lon = lat0[iy],lon0[ix]
        lsm = floats(old['lsm'][sy,sx])
        partial = HERE/'annual_q.nc.partial'
        # A partial extraction is not a result; an interrupted one is safely rebuilt.
        with Dataset(partial,'w') as out:
            provenance(out,sig)
            coords(out,dict(year=YEARS,level=LEVELS,lat=lat,lon=lon))
            qv=out.createVariable('q','f8',('year','level','lat','lon'),zlib=True,complevel=2,fill_value=np.nan)
            qv.units='g/kg'
            valid=np.ones((len(LEVELS),len(lat),len(lon)),bool)
            max_error=0.
            for yi,year in enumerate(YEARS):
                q=read_raw_q(RAW/f'{year}.nc',int(year),lat,lon)
                sp=floats(old['sp'][yi,:,sy,sx])
                valid &= fixed_valid(q[None],sp[None],LEVELS)
                for lev in (925,850):
                    original=floats(old[f'q{lev}'][yi,:,sy,sx])
                    selected=q[:,int(np.flatnonzero(LEVELS==lev)[0])]
                    np.testing.assert_allclose(selected,original,rtol=1e-6,atol=1e-9)
                    max_error=max(max_error,float(np.nanmax(np.abs(selected-original))))
                qv[yi]=q.mean(0)*1000
                out.sync(); log(f'{year}: q JJA saved; q925/q850 match original cache')
            put(out,'valid',valid,('level','lat','lon'))
            put(out,'common925',common925(valid,LEVELS),('lat','lon'))
            put(out,'lsm',lsm,('lat','lon'))
            out.raw_cache_q_max_error_kgkg=max_error; out.complete=1
        partial.replace(target)


def section_statistics(annual):
    p1,p2=annual[YEARS<=2011].mean(0),annual[YEARS>=2011].mean(0)
    delta,low,high,p=contrast_for_windows(annual,YEARS,(1999,2011),(2011,2023))
    np.testing.assert_allclose(delta,p2-p1,rtol=1e-10,atol=1e-12,equal_nan=True)
    y=YEARS[YEARS>=2011]; a=annual[YEARS>=2011]
    slope,trend_p=grid_slope(y,a)
    x=(y-y.mean())[:,None,None]
    se=np.sqrt(((a-a.mean(0)-slope*x)**2).sum(0)/(len(y)-2)/(x*x).sum(0))
    critical=stats.t.ppf(.975,len(y)-2)
    return dict(P1=p1,P2=p2,change=delta,change_low=low,change_high=high,change_p=p,
                trend=slope,trend_low=slope-critical*se,trend_high=slope+critical*se,trend_p=trend_p)


def calculate():
    manifest=source_manifest(); sig=signature(manifest)
    mpath=HERE/'source_manifest.json'
    if mpath.exists():
        assert json.loads(mpath.read_text()) == manifest, 'Source changed; no output overwritten'
    else:
        json_write(mpath.name,manifest)
        json_write('configuration.json',dict(config=CONFIG,signature=sig,
            latex_initial_status=subprocess.check_output(['git','-C',str(ROOT/'latex_ppt'),'status','--porcelain'],text=True)))
    target=HERE/'sections.nc'
    if target.exists():
        with Dataset(target) as d: assert d.complete==1 and d.signature==sig
        log('Sections already completed; calculation not repeated'); return
    extract(sig)
    with Dataset(HERE/'annual_q.nc') as d:
        q,lat,lon,lsm=(floats(d[k][:]) for k in ('q','lat','lon','lsm'))
        valid=np.asarray(d['valid'][:],bool); common=np.asarray(d['common925'][:],bool)
    rows=[]
    with Dataset(HERE/'sections.nc.partial','w') as out:
        provenance(out,sig)
        for axis in ('EW','NS'):
            box=CONFIG[axis]
            yi=np.flatnonzero((lat>=box['lat'][0])&(lat<=box['lat'][1]))
            xi=np.flatnonzero((lon>=box['lon'][0])&(lon<=box['lon'][1]))
            a=q[:,:,yi][:,:,:,xi]; mask=valid[:,yi][:,:,xi]
            sea_land=lsm[yi][:,xi]; lats=lat[yi]; lons=lon[xi]
            annual,coverage,land_fraction,surface_fraction=band_average(a,mask,lats,sea_land,axis)
            matched=common[yi][:,xi]
            same=np.broadcast_to(matched,mask.shape).copy() & mask
            same[LEVELS>925]=False
            common_annual,common_cov,_,_=band_average(a,same,lats,sea_land,axis)
            x=lons if axis=='EW' else lats
            if axis=='NS':
                x=x[::-1]; annual=annual[...,::-1]; common_annual=common_annual[...,::-1]
                coverage=coverage[...,::-1]; common_cov=common_cov[...,::-1]
                land_fraction=land_fraction[...,::-1]; surface_fraction=surface_fraction[::-1]
            group=out.createGroup(axis)
            coords(group,dict(year=YEARS,level=LEVELS,x=x))
            group.description=json.dumps(box)
            group['level'].units='hPa'; group['x'].units='degrees_east' if axis=='EW' else 'degrees_north'
            put(group,'q_annual',annual,('year','level','x'),'g/kg')
            put(group,'q_annual_common925',common_annual,('year','level','x'),'g/kg')
            put(group,'coverage',coverage,('level','x'))
            put(group,'coverage_common925',common_cov,('level','x'))
            put(group,'land_fraction_valid',land_fraction,('level','x'))
            put(group,'surface_land_fraction',surface_fraction,('x',))
            for suffix,annual_data in [('',annual),('_common925',common_annual)]:
                for name,values in section_statistics(annual_data).items():
                    unit='1' if name.endswith('_p') else ('g/kg/year' if name.startswith('trend') else 'g/kg')
                    put(group,name+suffix,values,('level','x'),unit)
            # Geographical summaries fixed before results, not significance-selected.
            bins=[(100,110),(110,120),(120,130),(130,145)] if axis=='EW' else [(15,22),(22,35),(35,50)]
            for lower,upper in bins:
                horizontal=lons[None,:] if axis=='EW' else lats[:,None]
                region=(horizontal>=lower)&((horizontal<upper) if upper!=bins[-1][1] else (horizontal<=upper))
                region=np.broadcast_to(region,mask.shape[-2:])
                weights=np.broadcast_to(np.cos(np.deg2rad(lats))[:,None],mask.shape[-2:])
                for j,lev in enumerate(LEVELS):
                    for sample,vm in [('native_level',mask[j]),('common925',same[j])]:
                        w=weights*region*vm
                        if w.sum()==0: continue
                        s=(np.where(w>0,a[:,j],0)*w).sum((-2,-1))/w.sum()
                        delta,lo,hi,p=contrast_for_windows(s,YEARS,(1999,2011),(2011,2023))
                        fit=slope_summary(YEARS[YEARS>=2011],s[YEARS>=2011])
                        rows.append(dict(section=axis,range=f'{lower}-{upper}',sample=sample,level=int(lev),
                            coverage=float(w.sum()/(weights*region).sum()),land_fraction=float((w*(sea_land>.5)).sum()/w.sum()),
                            P1=float(s[YEARS<=2011].mean()),P2=float(s[YEARS>=2011].mean()),
                            change=float(delta),change_low=float(lo),change_high=float(hi),change_p=float(p),
                            **fit))
            log(f'{axis}: fixed-sample sections, mean differences and trends saved')
        out.complete=1
    with (HERE/'region_summary.csv.partial').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (HERE/'region_summary.csv.partial').replace(HERE/'region_summary.csv')
    (HERE/'sections.nc.partial').replace(target)


def verify():
    manifest=json.loads((HERE/'source_manifest.json').read_text())
    assert manifest==source_manifest(), 'Input modified'
    sig=signature(manifest)
    with Dataset(HERE/'annual_q.nc') as d:
        assert d.complete==1 and d.signature==sig
        error=float(d.raw_cache_q_max_error_kgkg)
        q,lat,lon,lsm=(floats(d[k][:]) for k in ('q','lat','lon','lsm'))
        valid=np.asarray(d['valid'][:],bool)
        assert np.isfinite(q[:,valid]).all()
    with Dataset(HERE/'sections.nc') as d:
        assert d.complete==1 and d.signature==sig
        assert json.loads(d.code_sha256)=={k:digest(HERE/k) for k in ('sections.py','run_sections.py')}
        for axis,g in d.groups.items():
            annual=floats(g['q_annual'][:])
            np.testing.assert_allclose(floats(g['change'][:]),annual[12:].mean(0)-annual[:13].mean(0),atol=1e-12)
            # Independent scalar checks at every other x and four levels.
            x=floats(g['x'][:]); cfg=CONFIG[axis]
            for j in (3,6,11,15):
                for k in range(0,len(x),8):
                    if not np.isfinite(annual[:,j,k]).all(): continue
                    if axis=='EW':
                        ix=int(np.flatnonzero(lon==x[k])[0]); iy=np.flatnonzero((lat>=25)&(lat<=35)&valid[j,:,ix])
                        direct=np.average(q[:,j,iy,ix],axis=-1,weights=np.cos(np.deg2rad(lat[iy])))
                    else:
                        iy=int(np.flatnonzero(lat==x[k])[0]); ix=np.flatnonzero((lon>=110)&(lon<=125)&valid[j,iy,:])
                        direct=q[:,j,iy,ix].mean(-1)
                    np.testing.assert_allclose(direct,annual[:,j,k],atol=1e-12)
                    fit=stats.linregress(YEARS[12:],direct[12:])
                    np.testing.assert_allclose(fit.slope,float(g['trend'][j,k]),atol=1e-12)
                    np.testing.assert_allclose(fit.pvalue,float(g['trend_p'][j,k]),atol=1e-10)
    status=subprocess.check_output(['git','-C',str(ROOT/'latex_ppt'),'status','--porcelain'],text=True)
    assert status==json.loads((HERE/'configuration.json').read_text())['latex_initial_status']
    json_write('checks.json',dict(status='PASS',input_signature=sig,raw_cache_q_max_error_kgkg=error,
        source_files_unchanged=True,latex_status_unchanged=True,period_mean_identity=True,
        independent_scalar_average_and_scipy_trend_checks=True,
        code={k:digest(HERE/k) for k in ('sections.py','run_sections.py')}))
    log('Saved-output and source verification PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['calculate','verify'])
    args=parser.parse_args(); log(f'START {args.stage}: {sys.executable} {" ".join(sys.argv)}')
    try: {'calculate':calculate,'verify':verify}[args.stage]()
    except BaseException as err:
        log(f'FAILED {args.stage}: {type(err).__name__}: {err}'); raise
    log(f'COMPLETE {args.stage}; exit=0')
