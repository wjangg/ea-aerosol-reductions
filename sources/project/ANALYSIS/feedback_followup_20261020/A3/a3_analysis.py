"""Independent-run surface SW all/clear/CRE diagnostics for A3."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/'ANALYSIS/research_reanalysis_20260921'
sys.path.insert(0, str(OLD/'03_climate_response'))
from climate_response import area_mean, welch_difference, write_csv

VARIABLES = ('rsds', 'rsus', 'rsdsc', 'rsusc')
METRICS = ('all', 'clear', 'cre')
YEARS = np.arange(2015, 2035)
MONTHS = (6, 7, 8)
CASES = ('CTRLNS', 'BCSO2', 'CO2', 'BC', 'SO2')


def flux_diagnostics(fields):
    if any(k not in fields for k in VARIABLES):
        raise ValueError('All four matching total-flux components are required')
    a = {k: np.asarray(fields[k], float) for k in VARIABLES}
    if len({v.shape for v in a.values()}) != 1 or not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError('Fluxes must have matching finite support')
    allsky = a['rsds']-a['rsus']
    clear = a['rsdsc']-a['rsusc']
    return np.stack([allsky, clear, allsky-clear], axis=-1)


def moving_block_indices(n, block_length, repetitions, rng):
    if not 1 <= block_length <= n or repetitions < 1:
        raise ValueError('Invalid block length or repetitions')
    blocks = int(np.ceil(n/block_length))
    starts = rng.integers(0, n-block_length+1, size=(repetitions, blocks))
    return (starts[..., None]+np.arange(block_length)).reshape(repetitions, -1)[:, :n]


def bootstrap_differences(case, control, block_length, repetitions=10000, seed=20261019):
    case, control = np.asarray(case, float), np.asarray(control, float)
    if (case.ndim != 2 or case.shape != control.shape or case.shape[1] != 3
            or not np.isfinite(case).all() or not np.isfinite(control).all()):
        raise ValueError('Expected matching finite year by three-component arrays')
    rng = np.random.default_rng(seed)
    ie = moving_block_indices(len(case), block_length, repetitions, rng)
    ic = moving_block_indices(len(control), block_length, repetitions, rng)
    return case[ie].mean(axis=1)-control[ic].mean(axis=1)


def read_month(path, year, month, reference):
    path = Path(path)
    before = path.stat()
    fields, summaries = {}, {}
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        time = np.asarray(ds['time'][:], float)
        units = getattr(ds['time'], 'units', '')
        match = re.fullmatch(r'months since (\d{4})-(\d{1,2})(?:-1)?', units)
        if match is None or time.shape != (1,) or not np.isfinite(time[0]) or not float(time[0]).is_integer():
            raise ValueError(f'Unsupported monthly time coordinate: {path}')
        if int(match[1])*12+int(match[2])-1+int(time[0]) != year*12+month-1:
            raise ValueError(f'Internal month mismatch: {path}')
        for key in ('lat', 'lon'):
            if (ds[key].shape != reference[key].shape
                    or not np.allclose(ds[key][:], reference[key], atol=2e-6 if key == 'lat' else 0, rtol=0)):
                raise ValueError(f'Grid mismatch: {path} {key}')
        shape = (1, len(reference['lat']), len(reference['lon']))
        for key in VARIABLES:
            if key not in ds.variables:
                raise ValueError(f'Missing flux: {path} {key}')
            var = ds[key]
            if (var.shape != shape or var.dimensions != ('time', 'lat', 'lon')
                    or getattr(var, 'units', '') != 'W m-2'):
                raise ValueError(f'Flux shape or unit mismatch: {path} {key}')
            if key in ('rsdsc', 'rsusc') and 'clearsky' not in getattr(var, 'long_name', ''):
                raise ValueError(f'Unverified clear-sky description: {path} {key}')
            values = np.asarray(var[0], float)
            invalid = ~np.isfinite(values)
            for attr in ('_FillValue', 'missing_value'):
                for sentinel in np.atleast_1d(getattr(var, attr, [])):
                    invalid |= values == sentinel
            if invalid.any() or values.min() < -1e-5 or values.max() > 1500:
                raise ValueError(f'Invalid monthly flux values: {path} {key}')
            fields[key] = values
            summaries[key] = dict(min=float(values.min()), max=float(values.max()), units='W m-2')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Input changed during read: {path}')
    return fields, dict(path=str(path), year=year, month=month, bytes=before.st_size,
                        mtime_ns=before.st_mtime_ns, variables=summaries)


def main():
    sources = []

    def source(path, digest=False):
        path = Path(path)
        st = path.stat()
        record = dict(path=str(path), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        if digest:
            record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        sources.append(record)
        return path

    registry = json.loads(source(OLD/'01_data_qc/source_registry.json', True).read_text())['records']
    registry = {r['internal_experiment']: r for r in registry}
    index = json.loads(source(OLD/'01_data_qc/grims_cache_index.json', True).read_text())
    assert index['method_version'] == 'session1-grims-monthly-v1'
    entries = {(r['experiment'], r['year']): r for r in index['entries']}
    with np.load(source(entries[('CTRLNS', 2015)]['path'])) as cache:
        reference = {key: cache[key].copy() for key in ('lat', 'lon', 'land')}
    lon, lat = np.meshgrid(reference['lon'], reference['lat'])
    mask = reference['land'] & (lat >= 20) & (lat <= 53) & (lon >= 95) & (lon <= 133)
    assert mask.sum() == 274
    weights = np.cos(np.deg2rad(lat))
    availability, monthly_rows, annual_rows, field_info = [], [], [], []
    series, fields_by_case, old_checks, closure = {}, {}, [], []
    for case in CASES:
        print('A3 reading:', case, flush=True)
        peryear, case_rows, case_info, case_checks = [], [], [], []
        error = None
        try:
            for year in YEARS:
                entry = entries[(case, int(year))]
                assert entry['status'] == 'CREATED' and entry['run_id'] == registry[case]['run_id']
                with np.load(source(entry['path'])) as old:
                    metadata = json.loads(str(old['metadata_json']))
                    assert metadata['experiment'] == case and metadata['run_id'] == registry[case]['run_id']
                    assert metadata['year'] == year and metadata['method_version'] == 'session1-grims-monthly-v1'
                    prior_sources = {Path(r['path']).name: r for r in metadata['sources']}
                    for key in ('lat', 'lon', 'land'):
                        np.testing.assert_array_equal(old[key], reference[key])
                    months = []
                    for month in MONTHS:
                        filename = f'grims.{year}{month:02d}.monthly.nc'
                        path = Path(registry[case]['current_input_root'])/str(year)/filename
                        values, info = read_month(path, int(year), month, reference)
                        previous = prior_sources[filename]
                        assert (info['bytes'], info['mtime_ns']) == (previous['bytes'], previous['mtime_ns']), path
                        source(path)
                        info.update(experiment=case, run_id=registry[case]['run_id'], status='PASS')
                        case_info.append(info)
                        im, = np.flatnonzero(old['months'] == month)
                        for variable in ('rsds', 'rsus'):
                            np.testing.assert_array_equal(values[variable], old[variable][im])
                        diagnostics = flux_diagnostics(values)
                        residual = diagnostics[..., 0]-diagnostics[..., 1]-diagnostics[..., 2]
                        closure.append(dict(level='monthly_grid', case=case, year=int(year), month=month,
                                            max_abs_residual=float(np.max(np.abs(residual)))))
                        months.append(diagnostics)
                        for i, metric in enumerate(METRICS):
                            case_rows.append(dict(experiment=case, year=int(year), month=month, metric=metric,
                                                  value=area_mean(diagnostics[..., i], weights, mask), unit='W m-2'))
                    annual = np.mean(months, axis=0)
                    use = np.isin(old['months'], MONTHS)
                    old_all = (old['rsds'][use].astype(float)-old['rsus'][use].astype(float)).mean(axis=0)
                    err = float(np.max(np.abs(annual[..., 0]-old_all)))
                    assert err == 0
                    case_checks.append(dict(case=case, year=int(year), allsky_max_abs_error=err))
                    peryear.append(annual)
        except (OSError, ValueError, AssertionError, KeyError) as exc:
            error = f'{type(exc).__name__}: {exc}'
        availability.append(dict(experiment=case, required=case in CASES[:3], expected_months=60,
                                 checked_months=len(case_info), complete=error is None, reason=error or '',
                                 run_id=registry[case]['run_id'], origin=registry[case]['origin_server']))
        field_info.extend(case_info)
        if error:
            print('A3 unavailable:', case, error, flush=True)
            continue
        fields_by_case[case] = np.stack(peryear)
        series[case] = np.array([[area_mean(field[..., i], weights, mask) for i in range(3)] for field in peryear])
        monthly_rows.extend(case_rows)
        old_checks.extend(case_checks)
        for j, year in enumerate(YEARS):
            fields = fields_by_case[case][j]
            closure.append(dict(level='annual_grid', case=case, year=int(year), month=0,
                max_abs_residual=float(np.max(np.abs(fields[..., 0]-fields[..., 1]-fields[..., 2])))))
            closure.append(dict(level='annual_region', case=case, year=int(year), month=0,
                max_abs_residual=float(abs(series[case][j, 0]-series[case][j, 1]-series[case][j, 2]))))
            for i, metric in enumerate(METRICS):
                annual_rows.append(dict(experiment=case, year=int(year), metric=metric,
                                        value=float(series[case][j, i]), unit='W m-2'))
    write_csv(HERE/'availability.csv', availability)
    (HERE/'input_inventory.json').write_text(json.dumps(field_info, indent=2)+'\n')
    if any(not r['complete'] for r in availability if r['required']):
        raise RuntimeError('Required A3 inputs incomplete; see availability.csv. No partial core analysis.')
    summaries, draws_to_save = [], {}
    for case in CASES[1:]:
        if case not in series:
            continue
        draws = {length: bootstrap_differences(series[case], series['CTRLNS'], length) for length in (3, 5)}
        for length, values in draws.items():
            assert np.max(np.abs(values[:, 0]-values[:, 1]-values[:, 2])) < 1e-10
            draws_to_save[f'{case}_L{length}'] = values
        for i, metric in enumerate(METRICS):
            result = welch_difference(series[case][:, i], series['CTRLNS'][:, i])
            row = dict(experiment=case, metric=metric, unit='W m-2', region='EA_land',
                       case_mean=float(series[case][:, i].mean()), control_mean=float(series['CTRLNS'][:, i].mean()),
                       **result, n_case=20, n_control=20)
            lo, hi = result['ci95_low'], result['ci95_high']
            flags = [lo > 0 or hi < 0]
            for length in (3, 5):
                low, high = np.quantile(draws[length][:, i], [.025, .975])
                row.update({f'mbb{length}_low': float(low), f'mbb{length}_high': float(high)})
                flags.append(low > 0 or high < 0)
            row['zero_excluded_all_methods'] = bool(all(flags))
            row['zero_inclusion_changes_by_method'] = bool(any(flags) and not all(flags))
            row['provenance'] = ('climate1 production binary/build equivalence unverified' if case == 'SO2'
                                  else 'reference source and archived climate2 payload supported; launch-time digest unavailable')
            summaries.append(row)
        delta = series[case].mean(axis=0)-series['CTRLNS'].mean(axis=0)
        closure.append(dict(level='experiment_difference_region', case=case, year=0, month=0,
                            max_abs_residual=float(abs(delta[0]-delta[1]-delta[2]))))
    assert max(r['max_abs_residual'] for r in closure) < 1e-10
    for item in sources:
        st = Path(item['path']).stat()
        assert (st.st_size, st.st_mtime_ns) == (item['bytes'], item['mtime_ns'])
    write_csv(HERE/'annual_series.csv', annual_rows)
    write_csv(HERE/'monthly_regional_series.csv', monthly_rows)
    write_csv(HERE/'summary.csv', summaries)
    write_csv(HERE/'closure.csv', closure)
    np.savez_compressed(HERE/'annual_flux_fields.npz', years=YEARS, metrics=np.array(METRICS),
                        lat=reference['lat'], lon=reference['lon'], ea_land=mask, **fields_by_case)
    np.savez_compressed(HERE/'bootstrap_draws.npz', **draws_to_save)
    results = dict(summary=summaries, availability=availability, sources=sources, old_allsky_checks=old_checks,
        max_closure_residual=max(r['max_abs_residual'] for r in closure), mask_cells=int(mask.sum()),
        bootstrap=dict(method='independent non-circular overlapping moving blocks; same within-run indices for all components',
                       block_lengths=[3,5], repetitions=10000, seed=20261019),
        method='JJA equal-month means 2015–2034; native Gaussian EA land 20–53N,95–133E; cos latitude; independent Welch 95% CI',
        limitations=['Model years under repeated boundary conditions, not observed calendar-year change.',
                     'CRE difference includes cloud masking and is not pure aerosol-cloud microphysical forcing.',
                     'Clear-sky changes include non-aerosol state effects; not aerosol-free DRE.',
                     'Intervals are pointwise without multiple-comparison correction; 20-year bootstrap is sensitivity, not definitive calibration.',
                     'A2 production-binary provenance gaps remain.'], sources_unchanged=True)
    (HERE/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    for row in summaries:
        print(f"{row['experiment']:6s} {row['metric']:5s}: {row['difference']:+.6f} [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] p={row['p']:.5g}; block intervals {row['mbb3_low']:+.5f},{row['mbb3_high']:+.5f} / {row['mbb5_low']:+.5f},{row['mbb5_high']:+.5f}", flush=True)


if __name__ == '__main__':
    main()
