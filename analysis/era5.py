"""Rebuild the manuscript ERA5 diagnostics from native monthly, per-year NetCDF files."""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr
from netCDF4 import Dataset

SOURCES = Path(__file__).resolve().parents[1] / 'sources'
PROJECT = SOURCES / 'project/ANALYSIS'
COMPOUND = SOURCES / 'task2/script-01/compound'
for directory in (PROJECT / 'era5_humidity_followup_20260910',
                  PROJECT / 'era5_moistening_deck_20260930',
                  PROJECT / 'era5_vertical_sections_20260928',
                  PROJECT / 'wrapup/subtasks/q2m_sp',
                  PROJECT / 'physical_units_figures_20261021/fig1',
                  COMPOUND / 'analysis/archive', COMPOUND / 'prepro/archive'):
    sys.path.insert(0, str(directory))
from compute_2m_q_from_d2m_sp import bolton_q_from_td
from compute_rh2m_from_t2m_d2m import bolton_rh_from_t_td
from extract_era5 import EXTENT, MONTHS, SINGLE, floats, month_indices
from fig1_physical_preview import PERIODS, physical_beta
from revise_sections import ea_sections
from run_sections import LEVELS, YEARS, coords, fixed_valid, put, read_raw_q, section_statistics
from step_C_anomaly_sigma import compute_anom
from step_D_compound_freq import THRESHOLD

BASELINE = np.arange(1980, 2024)
EA = (95, 133, 20, 53)
PLOT_REGION = (60, 168, 10, 63)
GLOBAL = (0, 359.75, -90, 90)
SURFACE = dict(t2m=('t2m', 't2m', 'K'), **SINGLE)


def grid_window(ds, box):
    lon, lat = (floats(ds[name][:]) for name in ('longitude', 'latitude'))
    west, east, south, north = box
    iy = np.flatnonzero((lat >= south) & (lat <= north))
    ix = np.flatnonzero((lon >= west) & (lon <= east))
    if not (np.array_equal(lat[iy], np.arange(north, south-.125, -.25))
            and np.array_equal(lon[ix], np.arange(west, east+.125, .25))):
        raise ValueError(f'Expected complete ERA5 0.25 degree grid for {box}')
    return slice(iy[0], iy[-1]+1), slice(ix[0], ix[-1]+1), lat[iy], lon[ix]


def land_grid(path, box):
    with Dataset(path) as d:
        sy, sx, lat, lon = grid_window(d, box)
        mask = floats(d['lsm'][0, sy, sx])
        if not np.isfinite(mask).all():
            raise ValueError(f'Land mask contains missing values in {box}')
    return lat, lon, mask


def surface_year(root, year, box, variables):
    fields = {}
    for name in variables:
        folder, key, unit = SURFACE[name]
        path = root / folder / f'{year}.nc'
        with Dataset(path) as d:
            sy, sx, _, _ = grid_window(d, box)
            v = d[key]
            if v.units != unit or v.dimensions != ('valid_time', 'latitude', 'longitude'):
                raise ValueError(f'Unexpected dimensions or units for {key} in {path}')
            fields[name] = floats(v[month_indices(d, year), sy, sx])
            if name != 'sst' and not np.isfinite(fields[name]).all():
                raise ValueError(f'Missing {key} in {path}')
    fields['q2m'] = bolton_q_from_td(fields['d2m'], fields['sp']/100).astype('f4')
    return fields


def read_baseline(root, box, lat, lon, work):
    # Disk-backed annual reads avoid repeatedly decompressing the same global files.
    arrays = {v: np.memmap(work / v, mode='w+', dtype='f4',
                            shape=(len(BASELINE), 3, len(lat), len(lon))) for v in ('t2m', 'q2m')}
    for i, year in enumerate(BASELINE):
        fields = surface_year(root, year, box, ('t2m', 'd2m', 'sp'))
        for name in arrays:
            arrays[name][i] = fields[name]
        print(f'Read JJA surface fields for {year}', flush=True)
    return {name: xr.DataArray(v, dims=('year', 'month', 'latitude', 'longitude'),
                               coords=dict(year=BASELINE, month=MONTHS, latitude=lat, longitude=lon))
            for name, v in arrays.items()}


def frequency(args):
    lat, lon, lsm = land_grid(args.land_mask, EA)
    with TemporaryDirectory(dir=args.out) as temporary:
        fields = read_baseline(args.raw_root, EA, lat, lon, Path(temporary))
        z = {v: compute_anom(field, monthly=True, detrend=False)[2] for v, field in fields.items()}
        count = ((z['t2m'] > THRESHOLD) & (z['q2m'] > THRESHOLD)).sum('month').astype('i1')
        count = count.rename('count')
        count.attrs.update(units='months per JJA', threshold_sigma=THRESHOLD,
                           definition='T and q each exceed one within-calendar-month sample SD, 1980-2023')
        count.to_netcdf(Path(temporary) / 'count.nc', encoding={'count': {'zlib': True}})
        weights = np.cos(np.deg2rad(lat))[:, None] * (lsm > .5)
        history = (count.values * weights).sum(axis=(1, 2)) / weights.sum()
        assert np.all((history >= 0) & (history <= 3)) and (lsm > .5).sum() == 15834
        np.savez_compressed(Path(temporary) / 'hot_humid.npz', yr_hh=BASELINE.astype(float), ts_hh=history)
        (Path(temporary) / 'count.nc').replace(args.out / 'ea_compound_freq_warmwet_jja_1980-2023.nc')
        (Path(temporary) / 'hot_humid.npz').replace(args.out / 'hot_humid.npz')


def trends(args):
    lat, lon, lsm = land_grid(args.land_mask, GLOBAL)
    land = lsm > .5
    early = dict(latitude=lat[lat >= 0], longitude=lon, land=land[lat >= 0], period=PERIODS[0])
    units = dict(t_units='K decade-1', q_units='g kg-1 decade-1')
    late = dict(latitude=lat, longitude=lon, land=land, period=PERIODS[1], **units)
    regional = dict(latitude=lat, longitude=lon, periods=PERIODS, **units)
    west, east, south, north = PLOT_REGION
    region = (lat[:, None] >= south) & (lat[:, None] <= north) & (lon >= west) & (lon <= east)
    with TemporaryDirectory(dir=args.out) as temporary:
        fields = read_baseline(args.raw_root, GLOBAL, lat, lon, Path(temporary))
        for name, key, reg_key in [('t2m', 't', 'bt'), ('q2m', 'q', 'bm')]:
            for index, period in enumerate(PERIODS, 1):
                result = np.full(land.shape, np.nan)
                for start in range(0, len(lat), 32):
                    rows = slice(start, start+32)
                    beta, _ = physical_beta(fields[name].isel(latitude=rows), name, period)
                    result[rows] = np.where(land[rows], beta, np.nan)
                regional[f'{reg_key}{index}'] = np.where(region, result, np.nan)
                if index == 1:
                    early[key] = result[lat >= 0]
                else:
                    late[key] = result
        for filename, result in [('era5_northern_land_1999_2011.npz', early),
                                 ('era5_global_physical_trends.npz', late),
                                 ('fig01_physical_trends.npz', regional)]:
            path = Path(temporary) / filename
            np.savez_compressed(path, **result)
            path.replace(args.out / filename)


def subset(args):
    lat, lon, lsm = land_grid(args.land_mask, EXTENT)
    output = args.out / 'era5_monthly_subset.nc'
    with TemporaryDirectory(dir=args.out) as temporary:
        partial = Path(temporary) / output.name
        with Dataset(partial, 'w') as out:
            for name, values in [('year', YEARS), ('month', MONTHS), ('lat', lat), ('lon', lon)]:
                out.createDimension(name, len(values))
                out.createVariable(name, 'i4' if name in ('year', 'month') else 'f8', (name,))[:] = values
            out['lat'].units, out['lon'].units = 'degrees_north', 'degrees_east'
            out.createVariable('lsm', 'f4', ('lat', 'lon'))[:] = lsm
            units = {k: spec[2] for k, spec in SURFACE.items()}
            units.update(q2m='kg kg-1', rh2m_canonical='1', q925='kg kg-1', q850='kg kg-1')
            for key, unit in units.items():
                v = out.createVariable(key, 'f4', ('year', 'month', 'lat', 'lon'), fill_value=np.nan,
                                       zlib=True, complevel=2, chunksizes=(1, 3, 101, 121))
                v.units = unit
            for i, year in enumerate(YEARS):
                fields = surface_year(args.raw_root, year, EXTENT, SURFACE)
                fields['rh2m_canonical'] = bolton_rh_from_t_td(fields['t2m'], fields['d2m'])
                q = read_raw_q(args.raw_root / 'specific-humidity' / f'{year}.nc', year, lat, lon, (925, 850))
                fields['q925'], fields['q850'] = q[:, 0], q[:, 1]
                for name, values in fields.items():
                    out[name][i] = values
                print(f'Saved regional JJA fields for {year}', flush=True)
            out.complete = 1
        partial.replace(output)


def sections(args):
    with Dataset(args.subset) as ds:
        assert ds.complete == 1 and ds['sp'].units == 'Pa'
        np.testing.assert_array_equal(ds['year'][:], YEARS)
        np.testing.assert_array_equal(ds['month'][:], MONTHS)
        y, x = (floats(ds[k][:]) for k in ('lat', 'lon'))
        iy = np.flatnonzero((y >= 20) & (y <= 53))
        ix = np.flatnonzero((x >= 95) & (x <= 145))
        sy, sx = slice(iy[0], iy[-1]+1), slice(ix[0], ix[-1]+1)
        lat, lon, lsm = y[sy], x[sx], floats(ds['lsm'][sy, sx])
        annual = np.empty((len(YEARS), len(LEVELS), len(lat), len(lon)))
        valid = np.ones(annual.shape[1:], dtype=bool)
        for i, year in enumerate(YEARS):
            q = read_raw_q(args.raw_root / 'specific-humidity' / f'{year}.nc', year, lat, lon)
            valid &= fixed_valid(q[None], floats(ds['sp'][i, :, sy, sx])[None], LEVELS)
            for level in (925, 850):
                np.testing.assert_array_equal(q[:, LEVELS.tolist().index(level)], ds[f'q{level}'][i, :, sy, sx])
            annual[i] = q.mean(0) * 1000
            print(f'Extracted pressure-level humidity for {year}', flush=True)
    groups = ea_sections(annual, valid, lat, lon, lsm)
    output = args.out / 'ea_sections.nc'
    with TemporaryDirectory(dir=args.out) as temporary:
        partial = Path(temporary) / output.name
        with Dataset(partial, 'w') as out:
            out.fixed_mask = 'Finite monthly q and surface pressure >= level in all 75 JJA months.'
            coords(out, dict(year=YEARS, level=LEVELS, lat=lat, lon=lon))
            put(out, 'q_annual', annual, ('year', 'level', 'lat', 'lon'), 'g/kg')
            put(out, 'valid', valid, ('level', 'lat', 'lon'))
            put(out, 'lsm', lsm, ('lat', 'lon'))
            for axis, data in groups.items():
                group = out.createGroup(axis)
                coords(group, dict(year=YEARS, level=LEVELS, x=data['x']))
                put(group, 'q_annual', data['q_annual'], ('year', 'level', 'x'), 'g/kg')
                put(group, 'surface_land_fraction', data['surface_land_fraction'], ('x',))
                for name in ('coverage', 'land_fraction_valid'):
                    put(group, name, data[name], ('level', 'x'))
                for name, values in section_statistics(data['q_annual']).items():
                    unit = '1' if name.endswith('_p') else ('g/kg/year' if name.startswith('trend') else 'g/kg')
                    put(group, name, values, ('level', 'x'), unit)
            out.complete = 1
        partial.replace(output)


def wet_bulb(args):
    sys.path.insert(0, str(PROJECT / 'monthly_tw_20261003'))
    import analyze_era5_grims as wet
    # The historical ERA5-only entry point expects this relative input location.
    with TemporaryDirectory(dir=args.out) as temporary:
        stage = Path(temporary)
        relative = stage / 'era5_humidity_followup_20260910/era5_monthly_subset.nc'
        relative.parent.mkdir()
        relative.symlink_to(args.subset.resolve(strict=True))
        wet.ANALYSIS = wet.HERE = stage
        wet.era5()
        for output in stage.glob('era5_*.*'):
            output.replace(args.out / output.name)


def decomposition(args):
    sys.path.insert(0, str(PROJECT / 'part1_compound'))
    from fig_part1_cc_scaling import decomp
    from stagem_common import ols_beta
    with xr.open_dataset(args.subset) as ds:
        assert ds.attrs['complete'] == 1
        np.testing.assert_array_equal(ds.year.values, YEARS)
        np.testing.assert_array_equal(ds.month.values, MONTHS)
        ea = ds.sel(lat=slice(53, 20), lon=slice(95, 133))
        # The original JJA annual files stored the arithmetic mean as float32.
        fields = [ea[k].values.mean(1).astype(float) for k in ('t2m', 'q2m', 'rh2m_canonical')]
        weights = np.cos(np.deg2rad(ea.lat.values))[:, None] * (ea.lsm.values > .5)
    rows = []
    for i, (start, end) in enumerate(PERIODS, 1):
        keep = (YEARS >= start) & (YEARS <= end)
        slopes = [ols_beta(YEARS[keep], field[keep])[0] for field in fields]
        means = [field[keep].mean(0) for field in fields]
        d = decomp(*slopes, *means, weights)
        note = f"th {d['th']:+.3f} rh {d['rh']:+.3f} res {d['res']:+.3f}"
        if i == 2:
            note += f" (CC x{d['tot']/(d['a']*d['dT']):.2f})"
        rows.append(dict(metric=f'EAland_cc_trend_era5P{i}', dataset='ERA5', state=f'P{i} trend',
                         value=f"bT{d['dT']:+.4f} dq/q{d['tot']:+.3f}", unit='K/yr, %/yr',
                         note=note))
    with (args.out / 'era5_cc_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    for name, work, description in (
        ('frequency', frequency, 'East Asian hot-humid grid counts and 44-year land series (Fig. 1c)'),
        ('trends', trends, 'Regional, Northern Hemisphere and global physical trend maps (Fig. 1a,b and Table S1a)'),
        ('subset', subset, 'JJA surface fields, q925 and q850 for 1999-2023 (Figs. S1 and S2)'),
        ('sections', sections, 'Pressure-level humidity and EA cross sections (Fig. S2c,d)'),
        ('decomposition', decomposition, 'Fractional humidity trend components (Fig. S2a,b)'),
        ('wet-bulb', wet_bulb, 'ERA5 wet-bulb fields, regional series and trends (Fig. S1)')):
        p = commands.add_parser(name, help=description, description=description)
        if name in ('frequency', 'trends', 'subset', 'sections'):
            p.add_argument('--raw-root', type=Path, required=True, help='Monthly ERA5 root with <variable folder>/<year>.nc')
        if name in ('frequency', 'trends', 'subset'):
            p.add_argument('--land-mask', type=Path, required=True, help='ERA5 native-grid NetCDF file containing lsm')
        if name in ('sections', 'decomposition', 'wet-bulb'):
            p.add_argument('--subset', type=Path, required=True, help='era5_monthly_subset.nc generated by the subset command')
        p.add_argument('--out', type=Path, required=True, help='Directory for recalculated outputs')
        p.set_defaults(work=work)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.work(args)


if __name__ == '__main__':
    main()
