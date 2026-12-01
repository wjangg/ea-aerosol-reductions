#!/usr/bin/env python
"""Read-only source extraction for the approved ERA5 humidity follow-up."""
from pathlib import Path
import json
import time

import numpy as np
from netCDF4 import Dataset, num2date

HERE = Path(__file__).resolve().parent
RAW = Path('/geodata3/ERA5/monthly')
JJA = Path('/geodata3/ginseng15/compound/jja')
LSM = Path('/metdata3/ginseng15/ERA5.landseamask.nc')
YEARS = np.arange(1999, 2024)
MONTHS = np.array([6, 7, 8])
EXTENT = (90., 150., 10., 60.)
SINGLE = {
    'sp': ('surface_pressure', 'sp', 'Pa'),
    'd2m': ('2m_dewpoint_temperature', 'd2m', 'K'),
    'sst': ('sea_surface_temperature', 'sst', 'K'),
    'tcwv': ('total_column_water_vapour', 'tcwv', 'kg m**-2'),
}


def floats(value):
    return np.asarray(np.ma.filled(value, np.nan), dtype=np.float64)


def slices(ds):
    lat, lon = floats(ds['latitude'][:]), floats(ds['longitude'][:])
    assert np.all(np.diff(lat) < 0) and np.all(np.diff(lon) > 0)
    iy = np.flatnonzero((lat >= EXTENT[2]) & (lat <= EXTENT[3]))
    ix = np.flatnonzero((lon >= EXTENT[0]) & (lon <= EXTENT[1]))
    return slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1), lat[iy], lon[ix]


def month_indices(ds, year):
    t = ds['valid_time']
    dates = num2date(t[:], t.units, getattr(t, 'calendar', 'standard'))
    indices = [i for i, date in enumerate(dates) if date.month in MONTHS]
    assert [dates[i].month for i in indices] == MONTHS.tolist()
    assert all(dates[i].year == year for i in indices)
    return indices


def main():
    output = HERE / 'era5_monthly_subset.nc'
    if output.exists():
        with Dataset(output) as ds:
            assert ds.complete == 1 and np.array_equal(ds['year'][:], YEARS)
        print(f'Using complete extraction: {output}', flush=True)
        return
    paths = [LSM]
    paths += [JJA / f'{v}_jja_monthly_1980-2023.nc' for v in ('t2m', 'q2m', 'rh2m')]
    for year in YEARS:
        paths += [RAW / folder / f'{year}.nc' for folder, _, _ in SINGLE.values()]
        paths += [RAW / 'specific-humidity' / f'{year}.nc']
    assert all(p.is_file() for p in paths), 'A required source file is missing'
    manifest = [{'path': str(p), 'bytes': p.stat().st_size,
                 'mtime_ns': p.stat().st_mtime_ns} for p in paths]
    (HERE / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with Dataset(LSM) as ds:
        sy, sx, lat, lon = slices(ds)
        lsm = floats(ds['lsm'][0, sy, sx])
    start = time.monotonic()
    temporary = HERE / 'era5_monthly_subset.partial.nc'
    with Dataset(temporary, 'w') as out:
        out.complete = 0
        out.description = 'ERA5 JJA monthly-input diagnostics; source files read only'
        out.source_manifest = 'source_manifest.json'
        for name, values in [('year', YEARS), ('month', MONTHS), ('lat', lat), ('lon', lon)]:
            out.createDimension(name, len(values))
            out.createVariable(name, 'f8' if name in ('lat', 'lon') else 'i4', (name,))[:] = values
        out['lat'].units = 'degrees_north'
        out['lon'].units = 'degrees_east'
        out.createVariable('lsm', 'f4', ('lat', 'lon'))[:] = lsm
        units = {'t2m': 'K', 'q2m': 'kg kg-1', 'rh2m_canonical': '1',
                 'q925': 'kg kg-1', 'q850': 'kg kg-1',
                 **{key: unit for key, (_, _, unit) in SINGLE.items()}}
        for name, unit in units.items():
            v = out.createVariable(name, 'f4', ('year', 'month', 'lat', 'lon'),
                                   zlib=True, complevel=2, fill_value=np.nan,
                                   chunksizes=(1, 3, 101, 121))
            v.units = unit
        for source in ('t2m', 'q2m', 'rh2m'):
            with Dataset(JJA / f'{source}_jja_monthly_1980-2023.nc') as ds:
                sy1, sx1, la1, lo1 = slices(ds)
                assert np.array_equal(lat, la1) and np.array_equal(lon, lo1)
                iy = np.flatnonzero(np.isin(ds['year'][:], YEARS))
                assert np.array_equal(ds['year'][iy], YEARS)
                assert np.array_equal(ds['month'][:], MONTHS)
                values = floats(ds[source][iy, :, sy1, sx1])
                assert np.isfinite(values).all()
                out['rh2m_canonical' if source == 'rh2m' else source][:] = values
            print(f'Loaded canonical {source}: {time.monotonic()-start:.1f}s', flush=True)
        for iy, year in enumerate(YEARS):
            for target, (folder, source, unit) in SINGLE.items():
                with Dataset(RAW / folder / f'{year}.nc') as ds:
                    sy1, sx1, la1, lo1 = slices(ds)
                    assert np.array_equal(lat, la1) and np.array_equal(lon, lo1)
                    assert ds[source].units == unit
                    values = floats(ds[source][month_indices(ds, int(year)), sy1, sx1])
                    if target != 'sst':
                        assert np.isfinite(values).all(), (year, target)
                    out[target][iy] = values
            with Dataset(RAW / 'specific-humidity' / f'{year}.nc') as ds:
                sy1, sx1, la1, lo1 = slices(ds)
                assert np.array_equal(lat, la1) and np.array_equal(lon, lo1)
                assert ds['q'].units == 'kg kg**-1'
                ip = [int(np.flatnonzero(ds['pressure_level'][:] == p)[0]) for p in (925, 850)]
                values = floats(ds['q'][month_indices(ds, int(year)), ip, sy1, sx1])
                assert np.isfinite(values).all() and np.min(values) >= 0
                out['q925'][iy], out['q850'][iy] = values[:, 0], values[:, 1]
            out.sync()
            print(f'Extracted {year} ({iy+1}/{len(YEARS)}): {time.monotonic()-start:.1f}s', flush=True)
        out.complete = 1
    temporary.replace(output)
    print(f'Saved {output} ({output.stat().st_size/1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
