"""Native-grid/member monthly Tw with existing RAMIP masks and trend convention."""
import json
import sys
from pathlib import Path
import numpy as np
import xarray as xr
from scipy import stats

from monthly_tw import (HERE, stull, stull_valid, area_mean, jja_mean, ols_beta,
                        welch_difference, write_csv, check_coordinates)
from analyze_era5_grims import register, SOURCES, quality, save_nc

LEGACY = Path('/home/ginseng15/task2/script-01/compound/analysis')
sys.path.insert(0, str(LEGACY))
from step_R7sa_per_model_forced_beta import beta_per_member, SAN_MODELS
from step_R7sc_mmm_pass_fail import regrid_lsm

ROOT = Path('/geodata3/ginseng15/compound/ramip/cache_jja')
EXPS = ('ssp370', 'ssp370-eas126aer')
YEARS = np.arange(2015, 2050)
UNITS = {'t': 'degC/year', 'q': 'g kg-1/year', 'tw': 'degC/year'}


def load(model, experiment, variable, expected_units, reference=None):
    path = ROOT/model/f'{experiment}_ensemble_{variable}_jja.nc'
    register(path)
    with xr.open_dataset(path) as ds:
        assert ds.attrs['units'] == expected_units
        assert ds.attrs['model'] == model and ds.attrs['experiment'] == experiment
        if reference is None:
            reference = {k: ds[k].values.copy() for k in ('member', 'year', 'month', 'lat', 'lon')}
            reference['members'] = ds.attrs['members']
        else:
            check_coordinates(reference, ds, ('member', 'year', 'month', 'lat', 'lon'))
            assert ds.attrs['members'] == reference['members']
        np.testing.assert_array_equal(ds.year, YEARS)
        np.testing.assert_array_equal(ds.month, [6, 7, 8])
        assert len(reference['members'].split(',')) == ds.sizes['member'] == 10
        iy = np.flatnonzero((ds.lat.values >= 20) & (ds.lat.values <= 53))
        ix = np.flatnonzero((ds.lon.values >= 95) & (ds.lon.values <= 133))
        values = ds[variable].isel(lat=iy, lon=ix).transpose('member', 'year', 'month', 'lat', 'lon').values.astype(float)
    assert np.isfinite(values).all(), path
    return values, reference, iy, ix


def main():
    rows, member_rows, series_rows, qc = [], [], [], {}
    register('/metdata3/ginseng15/ERA5.landseamask.nc')
    for model in SAN_MODELS:
        print('RAMIP loading:', model, flush=True)
        arrays, refs = {}, {}
        for exp in EXPS:
            t, ref, iy, ix = load(model, exp, 'tas', 'K')
            rh, _, _, _ = load(model, exp, 'hurs', '%', ref)
            q, _, _, _ = load(model, exp, 'q2m_derived', 'kg kg-1', ref)
            t -= 273.15
            arrays[exp] = dict(t=t, rh=rh, q=q*1000, tw=stull(t, rh, extrapolate=True))
            refs[exp] = ref
        check_coordinates(refs[EXPS[0]], refs[EXPS[1]], ('year', 'month', 'lat', 'lon'))
        ref = refs[EXPS[0]]
        np.testing.assert_array_equal(iy, np.flatnonzero((ref['lat'] >= 20) & (ref['lat'] <= 53)))
        np.testing.assert_array_equal(ix, np.flatnonzero((ref['lon'] >= 95) & (ref['lon'] <= 133)))
        # Native land means, not a common-grid replacement of existing regional scalars.
        # Call the original mask function; no fallback to all land on regrid failure.
        land = regrid_lsm(ref['lat'], ref['lon'], method='conservative')[iy][:, ix]
        lat, lon = ref['lat'][iy], ref['lon'][ix]
        common = land & np.logical_and.reduce([stull_valid(a['t'], a['rh']).all(axis=(0, 1, 2)) for a in arrays.values()])
        assert land.any() and common.any()
        masks = {'EA_land': land, 'common_fit': common}
        qc[model] = {'mask_cells': {k: int(v.sum()) for k, v in masks.items()},
                     'max_scenario_coordinate_roundoff_degrees': max(float(np.max(np.abs(refs[EXPS[0]][k]-refs[EXPS[1]][k]))) for k in ('lat', 'lon')),
                     'members': {e: refs[e]['members'] for e in EXPS},
                     'scenario_member_ids_identical': refs[EXPS[0]]['members'] == refs[EXPS[1]]['members'],
                     'scenarios': {e: quality(a['t'], a['rh'], a['tw'], land) for e, a in arrays.items()}}
        annual_tw = np.stack([jja_mean(arrays[e]['tw'], [6, 7, 8], 2) for e in EXPS])
        saved = xr.Dataset({'tw': (('experiment', 'member', 'year', 'lat', 'lon'), annual_tw, {'units': 'degC'})},
                           coords={'experiment': list(EXPS), 'member': np.arange(10), 'year': YEARS, 'lat': lat, 'lon': lon})
        for name, mask in masks.items():
            saved[name] = (('lat', 'lon'), mask)
        save_nc(f'ramip_{model}_annual_tw.nc', saved)
        map_fields = {}
        for metric in ('t', 'q', 'tw'):
            slopes = {exp: beta_per_member(arrays[exp][metric], 2035, 2049).astype(float) for exp in EXPS}
            annual_slopes = {exp: np.stack([ols_beta(YEARS[20:], member[20:].mean(axis=1))[0]
                                           for member in arrays[exp][metric]]) for exp in EXPS}
            map_fields[metric] = (('lat', 'lon'), slopes[EXPS[1]].mean(axis=0)-slopes[EXPS[0]].mean(axis=0),
                                  {'units': UNITS[metric]})
            for mask_name, mask in masks.items():
                for basis, beta in [('monthly_OLS', slopes), ('annual_JJA_OLS', annual_slopes)]:
                    b = {exp: area_mean(beta[exp], lat, mask) for exp in EXPS}
                    row = dict(model=model, mask=mask_name, metric=metric, basis=basis, unit=UNITS[metric],
                               n_case=10, n_reference=10, case_mean=float(b[EXPS[1]].mean()),
                               reference_mean=float(b[EXPS[0]].mean()),
                               **welch_difference(b[EXPS[1]], b[EXPS[0]]))
                    rows.append(row)
                    for exp in EXPS:
                        for member, value in zip(refs[exp]['members'].split(','), b[exp]):
                            member_rows.append(dict(model=model, mask=mask_name, metric=metric, basis=basis,
                                                    experiment=exp, member=member, slope_per_year=float(value)))
                for exp in EXPS:
                    series = area_mean(jja_mean(arrays[exp][metric], [6, 7, 8], 2), lat, mask)
                    for im, member in enumerate(refs[exp]['members'].split(',')):
                        for year, value in zip(YEARS, series[im]):
                            series_rows.append(dict(model=model, mask=mask_name, metric=metric, experiment=exp,
                                                    member=member, year=int(year), value=float(value)))
        maps = xr.Dataset(map_fields, coords={'lat': lat, 'lon': lon})
        maps['EA_land'] = (('lat', 'lon'), land)
        save_nc(f'ramip_{model}_trend_maps.nc', maps)
        for metric in ('t', 'q', 'tw'):
            row, = [r for r in rows if r['model'] == model and r['metric'] == metric
                    and r['mask'] == 'EA_land' and r['basis'] == 'monthly_OLS']
            print(f"  {metric}: {row['difference']:+.6f} [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] /year", flush=True)
    write_csv(HERE/'ramip_summary.csv', rows)
    write_csv(HERE/'ramip_member_slopes.csv', member_rows)
    write_csv(HERE/'ramip_series.csv', series_rows)
    mmm = []
    for mask in ('EA_land', 'common_fit'):
        for basis in ('monthly_OLS', 'annual_JJA_OLS'):
            for metric in ('t', 'q', 'tw'):
                values = np.array([r['difference'] for r in rows if r['mask'] == mask
                                   and r['basis'] == basis and r['metric'] == metric])
                assert len(values) == 9
                half = stats.t.ppf(.975, 8)*values.std(ddof=1)/3.
                mmm.append(dict(mask=mask, basis=basis, metric=metric, unit=UNITS[metric], n_models=9,
                                mean=float(values.mean()), ci95_low=float(values.mean()-half),
                                ci95_high=float(values.mean()+half), positive_models=int((values > 0).sum()),
                                interval='t interval across 9 equal-weight model means; models not guaranteed independent'))
    write_csv(HERE/'ramip_mmm.csv', mmm)
    for source in SOURCES:
        stamp = Path(source['path']).stat()
        assert stamp.st_size == source['bytes'] and stamp.st_mtime_ns == source['mtime_ns']
    (HERE/'ramip_qc.json').write_text(json.dumps(dict(models=qc, sources=SOURCES, sources_unchanged=True),
                                               indent=2, allow_nan=False)+'\n')
    print('RAMIP monthly analysis complete', flush=True)


if __name__ == '__main__':
    main()
