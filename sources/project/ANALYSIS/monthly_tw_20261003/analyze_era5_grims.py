"""Read existing monthly caches; write only this analysis directory."""
import json
from pathlib import Path
import numpy as np
import xarray as xr
from scipy import stats
import statsmodels.api as sm
from metpy.calc import wet_bulb_temperature
from metpy.units import units

from monthly_tw import (HERE, ANALYSIS, esat, rh_from_tq, rh_from_dewpoint,
                        stull, stull_valid, area_mean, jja_mean, ols_beta,
                        welch_difference, write_csv, provenance_scope, sha256)

CASES = ('CTRLNS', 'BCSO2', 'CO2', 'BC', 'SO2')
UNITS = {'t': 'degC', 'q': 'g kg-1', 'tw': 'degC', 'tw_pressure': 'degC'}
SOURCES = []


def register(path):
    path = Path(path)
    stamp = path.stat()
    SOURCES.append(dict(path=str(path), bytes=stamp.st_size, mtime_ns=stamp.st_mtime_ns,
                        sha256=sha256(path)))


def pressure_tw(t_c, rh, p_pa):
    """Independent installed MetPy/Normand sensitivity, not the Stull baseline."""
    e = rh/100.*esat(t_c+273.15)
    log_ratio = np.log(e/611.2)
    td_c = 243.5*log_ratio/(17.67-log_ratio)
    result = wet_bulb_temperature(units.Quantity(p_pa, 'Pa'), units.Quantity(t_c, 'degC'),
                                  units.Quantity(td_c, 'degC')).m_as('degC')
    assert np.isfinite(result).all() and np.max(result-t_c) < .01
    return result


def quality(t, rh, tw, mask):
    t, rh, tw = (x[..., mask] for x in (t, rh, tw))
    delta_coefficient = t*(np.arctan(.151997*np.sqrt(rh+8.313659))
                           - np.arctan(.151977*np.sqrt(rh+8.313659)))
    return dict(grid_months=t.size, temperature_C_range=[float(t.min()), float(t.max())],
                rh_percent_range=[float(rh.min()), float(rh.max())],
                outside_rectangular_fit_count=int((~stull_valid(t, rh)).sum()),
                cold_dry_corner_count=int(((t < 0) & (rh < 30)).sum()),
                tw_above_t_count=int((tw > t).sum()), max_tw_minus_t_C=float(np.max(tw-t)),
                park_printed_coefficient_max_abs_difference_C=float(np.max(np.abs(delta_coefficient))))


def save_nc(name, data):
    data.attrs.update(tw_definition='Stull(2011) applied to monthly mean inputs before equal-month JJA averaging',
                      not_daily_extremes='true', stull_pressure='1013.25 hPa approximation',
                      rh_clipping='none', ea_box='20-53N, 95-133E')
    data.to_netcdf(HERE/name, encoding={v: {'zlib': True, 'complevel': 2} for v in data.data_vars})


def summarize_trend(years, values):
    fit = stats.linregress(years, values)
    critical = stats.t.ppf(.975, len(years)-2)
    robust = sm.OLS(values, sm.add_constant(years-years.mean())).fit(
        cov_type='HAC', cov_kwds={'maxlags': 2, 'use_correction': True}, use_t=True)
    return dict(slope_per_year=float(fit.slope), ols_low=float(fit.slope-critical*fit.stderr),
                ols_high=float(fit.slope+critical*fit.stderr), ols_p=float(fit.pvalue),
                hac2_low=float(robust.conf_int()[1, 0]), hac2_high=float(robust.conf_int()[1, 1]),
                hac2_p=float(robust.pvalues[1]))


def era5():
    path = ANALYSIS/'era5_humidity_followup_20260910/era5_monthly_subset.nc'
    register(path)
    with xr.open_dataset(path) as source:
        assert source.attrs['complete'] == 1
        ds = source.sel(lat=source.lat[(source.lat >= 20) & (source.lat <= 53)],
                        lon=source.lon[(source.lon >= 95) & (source.lon <= 133)]).load()
    years, months, lat, lon = (ds[k].values for k in ('year', 'month', 'lat', 'lon'))
    assert np.array_equal(years, np.arange(1999, 2024))
    t, td, p, q = (ds[k].values.astype(float) for k in ('t2m', 'd2m', 'sp', 'q2m'))
    rh = rh_from_dewpoint(t, td)
    np.testing.assert_allclose(rh, ds.rh2m_canonical.values*100, atol=2e-5, rtol=1e-6)
    t -= 273.15
    tw = stull(t, rh, extrapolate=True)
    mask = ds.lsm.values > .5
    assert mask.sum() == 15834
    masks = {'EA_land': mask, 'common_fit': mask & stull_valid(t, rh).all(axis=(0, 1)),
             'lowland_p850': mask & (p >= 85000).all(axis=(0, 1))}
    fields = {k: jja_mean(v, months, 1) for k, v in {'t': t, 'q': q*1000, 'tw': tw}.items()}
    annual = xr.Dataset({k: (('year', 'lat', 'lon'), v, {'units': UNITS[k]}) for k, v in fields.items()},
                        coords={'year': years, 'lat': lat, 'lon': lon})
    for key, value in masks.items():
        annual[key] = (('lat', 'lon'), value)
    save_nc('era5_annual.nc', annual)
    rows, series_rows, map_fields = [], [], {}
    for mask_name, selected in masks.items():
        for metric, values in fields.items():
            series = area_mean(values, lat, selected)
            for year, value in zip(years, series):
                series_rows.append(dict(mask=mask_name, metric=metric, year=int(year), value=float(value)))
            for first, last in [(1999, 2011), (2011, 2023), (1999, 2010), (2012, 2023)]:
                use = (years >= first) & (years <= last)
                rows.append(dict(mask=mask_name, metric=metric, period=f'{first}-{last}',
                                 n_years=int(use.sum()), unit=UNITS[metric]+'/year',
                                 **summarize_trend(years[use], series[use])))
        if mask_name == 'EA_land':
            for metric, values in fields.items():
                maps = [ols_beta(years[(years >= first) & (years <= last)],
                                values[(years >= first) & (years <= last)])[0]
                        for first, last in [(1999, 2011), (2011, 2023)]]
                map_fields[metric] = (('period', 'lat', 'lon'), np.stack(maps), {'units': UNITS[metric]+'/year'})
    write_csv(HERE/'era5_summary.csv', rows)
    write_csv(HERE/'era5_series.csv', series_rows)
    map_ds = xr.Dataset(map_fields, coords={'period': ['1999-2011', '2011-2023'], 'lat': lat, 'lon': lon})
    map_ds['EA_land'] = (('lat', 'lon'), mask)
    save_nc('era5_trend_maps.nc', map_ds)
    # Deterministic 2-degree subsample, paired algorithms on the same cells/months.
    sl = (slice(None), slice(None), slice(None, None, 8), slice(None, None, 8))
    smask, slat, slon = mask[::8, ::8], lat[::8], lon[::8]
    sample_t, sample_rh, sample_p, sample_tw = (x[sl] for x in (t, rh, p, tw))
    print(f'ERA5 pressure sensitivity: {smask.sum()} sampled land cells', flush=True)
    physical = np.full_like(sample_t, np.nan)
    physical[..., smask] = pressure_tw(sample_t[..., smask], sample_rh[..., smask], sample_p[..., smask])
    sensitivity = []
    for metric, value in [('tw', sample_tw), ('tw_pressure', physical)]:
        series = area_mean(value.mean(axis=1), slat, smask)
        for first, last in [(1999, 2011), (2011, 2023)]:
            use = (years >= first) & (years <= last)
            sensitivity.append(dict(metric=metric, period=f'{first}-{last}', sampled_cells=int(smask.sum()),
                                    **summarize_trend(years[use], series[use])))
    write_csv(HERE/'era5_pressure_sensitivity.csv', sensitivity)
    sample = xr.Dataset({k: (('year', 'month', 'lat', 'lon'), v)
                         for k, v in [('t', sample_t), ('rh', sample_rh), ('p', sample_p),
                                      ('tw', sample_tw), ('tw_pressure', physical)]},
                        coords={'year': years, 'month': months, 'lat': slat, 'lon': slon})
    sample['EA_land'] = (('lat', 'lon'), smask)
    save_nc('era5_pressure_sample.nc', sample)
    qc = quality(t, rh, tw, mask)
    qc.update(mask_cells={key: int(value.sum()) for key, value in masks.items()},
              sampled_pressure_cells=int(smask.sum()),
              sampled_mean_stull_minus_pressure_C=float(area_mean(sample_tw-physical, slat, smask).mean()),
              max_abs_seasonal_input_aggregation_bias_C=float(np.max(np.abs(area_mean(
                  stull(t.mean(axis=1), rh.mean(axis=1), extrapolate=True)-fields['tw'], lat, mask)))))
    return qc


def grims():
    root = ANALYSIS/'research_reanalysis_20260921/01_data_qc/grims_cache'
    years, months = np.arange(2015, 2035), np.array([6, 7, 8])
    reference, monthly, qc = None, {}, {}
    for case in CASES:
        by_year = {key: [] for key in ('t', 'q', 'p')}
        for year in years:
            path = root/case/f'{year}.npz'
            register(path)
            with np.load(path, allow_pickle=False) as raw:
                metadata = json.loads(str(raw['metadata_json']))
                assert metadata['experiment'] == case and metadata['year'] == year
                assert metadata['method_version'] == 'session1-grims-monthly-v1'
                for key, unit in [('tas', 'K'), ('huss', 'kg kg-1'), ('sp', 'Pa')]:
                    assert metadata['variables'][key]['units'] == unit
                grid = {key: raw[key].copy() for key in ('lat', 'lon', 'land')}
                if reference is None:
                    reference = grid
                for key in grid:
                    np.testing.assert_array_equal(grid[key], reference[key])
                iy = np.flatnonzero((grid['lat'] >= 20) & (grid['lat'] <= 53))
                ix = np.flatnonzero((grid['lon'] >= 95) & (grid['lon'] <= 133))
                im = np.flatnonzero(np.isin(raw['months'], months))
                np.testing.assert_array_equal(raw['months'][im], months)
                for key, source in [('t', 'tas'), ('q', 'huss'), ('p', 'sp')]:
                    by_year[key].append(raw[source][im][:, iy][:, :, ix].astype(float))
        a = {key: np.stack(value) for key, value in by_year.items()}
        a['rh'] = rh_from_tq(a['t'], a['q'], a['p'])
        a['t'] -= 273.15
        a['q'] *= 1000
        a['tw'] = stull(a['t'], a['rh'], extrapolate=True)
        monthly[case] = a
        print('GRIMs Stull computed:', case, flush=True)
    lat, lon = reference['lat'][iy], reference['lon'][ix]
    mask = reference['land'][iy][:, ix].astype(bool)
    assert mask.sum() == 274
    common_fit = mask & np.logical_and.reduce([stull_valid(a['t'], a['rh']).all(axis=(0, 1)) for a in monthly.values()])
    lowland = mask & np.logical_and.reduce([(a['p'] >= 85000).all(axis=(0, 1)) for a in monthly.values()])
    masks = {'EA_land': mask, 'common_fit': common_fit, 'lowland_p850': lowland}
    for case, a in monthly.items():
        print('GRIMs full EA-land pressure sensitivity:', case, flush=True)
        physical = np.full_like(a['t'], np.nan)
        physical[..., mask] = pressure_tw(a['t'][..., mask], a['rh'][..., mask], a['p'][..., mask])
        a['tw_pressure'] = physical
        qc[case] = quality(a['t'], a['rh'], a['tw'], mask)
        qc[case]['mean_stull_minus_pressure_C'] = float(area_mean(a['tw']-physical, lat, mask).mean())
    annual_fields = {metric: np.stack([jja_mean(monthly[case][metric], months, 1) for case in CASES])
                     for metric in UNITS}
    ds = xr.Dataset({metric: (('case', 'year', 'lat', 'lon'), value, {'units': UNITS[metric]})
                     for metric, value in annual_fields.items()},
                    coords={'case': list(CASES), 'year': years, 'lat': lat, 'lon': lon})
    for key, selected in masks.items():
        ds[key] = (('lat', 'lon'), selected)
    save_nc('grims_annual.nc', ds)
    rows, series_rows, maps = [], [], {}
    for mask_name, selected in masks.items():
        for metric, values in annual_fields.items():
            series = area_mean(values, lat, selected)
            for index, case in enumerate(CASES):
                for year, value in zip(years, series[index]):
                    series_rows.append(dict(mask=mask_name, metric=metric, case=case, year=int(year), value=float(value)))
                if index:
                    rows.append(dict(mask=mask_name, metric=metric, unit=UNITS[metric], contrast=case+'-CTRLNS',
                                     n_case=20, n_reference=20, case_mean=float(series[index].mean()),
                                     reference_mean=float(series[0].mean()),
                                     **welch_difference(series[index], series[0]),
                                     provenance=provenance_scope(case, 'CTRLNS')))
    for metric, values in annual_fields.items():
        maps[metric] = (('contrast', 'lat', 'lon'), values[1:].mean(axis=1)-values[0].mean(axis=0), {'units': UNITS[metric]})
    map_ds = xr.Dataset(maps, coords={'contrast': [c+'-CTRLNS' for c in CASES[1:]], 'lat': lat, 'lon': lon})
    map_ds['EA_land'] = (('lat', 'lon'), mask)
    save_nc('grims_response_maps.nc', map_ds)
    write_csv(HERE/'grims_summary.csv', rows)
    write_csv(HERE/'grims_series.csv', series_rows)
    qc['mask_cells'] = {key: int(value.sum()) for key, value in masks.items()}
    return qc


def main():
    reference = float(stull(20., 50.))
    assert abs(reference-13.69934) < 5e-6
    qc = {'ncar_reference_T20_RH50_C': reference, 'era5': era5(), 'grims': grims()}
    for source in SOURCES:
        stamp = Path(source['path']).stat()
        assert stamp.st_size == source['bytes'] and stamp.st_mtime_ns == source['mtime_ns']
    qc.update(sources_unchanged=True, sources=SOURCES)
    (HERE/'era5_grims_qc.json').write_text(json.dumps(qc, indent=2, allow_nan=False)+'\n')
    print('ERA5 and GRIMs analysis complete; run verify_results.py', flush=True)


if __name__ == '__main__':
    main()
