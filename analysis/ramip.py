"""Rebuild RAMIP manuscript diagnostics from a CMIP6Plus mirror or native JJA caches."""
import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import stats
import xarray as xr

PACKAGE = Path(__file__).resolve().parents[1]
SOURCES = PACKAGE / 'sources'
COMPOUND = SOURCES / 'task2/script-01/compound'
ANALYSIS = SOURCES / 'project/ANALYSIS'
for path in (COMPOUND/'analysis', COMPOUND/'prepro', COMPOUND/'prepro/ramip',
             ANALYSIS/'part1_compound', ANALYSIS/'monthly_tw_20261003', ANALYSIS/'ocean',
             ANALYSIS/'feedback_followup_20261019/A1',
             ANALYSIS/'feedback_followup_20261019/ramip_figure_revision'):
    sys.path.insert(0, str(path))

from build_ensmean_ensemble import SAN_MODELS, SAN_EXPS
from ramip_cache import YEARS, MONTHS, VARIABLES, write_cache
from step_R7sa_per_model_forced_beta import beta_per_member
from step_R7sc_mmm_pass_fail import regrid_lsm
import step_R7sc_mmm_pass_fail as r7
from monthly_tw import area_mean, stull, welch_difference, write_csv
from paired_statistics import monthly_slopes, pair_indices

WINDOW = slice(20, 35)


def read_cache(a, model, exp, var, kind):
    path = a.cache_root / model / f'{exp}_{kind}_{var}_jja.nc'
    ds = xr.open_dataset(path)
    try:
        if (ds.attrs['model'], ds.attrs['experiment'], ds.attrs['units']) != (model, exp, VARIABLES[var]):
            raise ValueError(f'{path}: model, experiment or units mismatch')
        if var == 'q2m_derived' and 'hurs + ps' not in ds.attrs.get('derived_from', ''):
            raise ValueError(f'{path}: expected humidity derived with member surface pressure')
        np.testing.assert_array_equal(ds.year, YEARS)
        np.testing.assert_array_equal(ds.month, MONTHS)
        if kind == 'ensemble':
            from config import members_of
            if set(ds.attrs['members'].split(',')) != set(members_of(model, exp)) or ds.sizes['member'] != 10:
                raise ValueError(f'{path}: incomplete manuscript member set')
        dims = ('year','month','lat','lon')
        if kind == 'ensemble':
            dims = ('member',) + dims
        if ds[var].dims != dims:
            raise ValueError(f'{path}: expected {dims}')
        return ds
    except Exception:
        ds.close()
        raise


def select_ea(lat, lon):
    return (np.flatnonzero((lat >= 20) & (lat <= 53)),
            np.flatnonzero((lon >= 95) & (lon <= 133)))


def check_grid(lat, lon, ds):
    for values, name in ((lat, 'lat'), (lon, 'lon')):
        np.testing.assert_allclose(values, ds[name], rtol=0, atol=1e-10)


def regional(a):
    from run_a1 import KEYS, member_metrics, model_summary, mmm_summary

    metrics, wet, pairings, all_values = [], [], {}, {'t': [], 'q': []}
    summaries = {}
    for model in a.models:
        print(f'Native-grid regional diagnostics: {model}', flush=True)
        with read_cache(a, model, SAN_EXPS[0], 'tas', 'ensemble') as ds:
            lat, lon = ds.lat.values.copy(), ds.lon.values.copy()
        iy, ix = select_ea(lat, lon)
        land = regrid_lsm(lat, lon)[np.ix_(iy, ix)]
        names, series, tw_slopes = {}, {}, {}
        for exp in SAN_EXPS:
            arrays = {}
            for var in ('tas', 'hurs', 'q2m_derived'):
                with read_cache(a, model, exp, var, 'ensemble') as ds:
                    check_grid(lat, lon, ds)
                    ids = ds.attrs['members'].split(',')
                    if names.setdefault(exp, ids) != ids:
                        raise ValueError(f'{model}/{exp}: variable member order differs')
                    arrays[var] = ds[var].isel(lat=iy, lon=ix).values.astype(float)
            t, q = arrays['tas'], arrays['q2m_derived'] * 1000.
            for key, field in (('t', t), ('q', q)):
                series[exp, key] = area_mean(field[:, WINDOW], lat[iy], land)
            tw = stull(t - 273.15, arrays['hurs'], extrapolate=True)
            tw_slopes[exp] = area_mean(beta_per_member(tw, 2035, 2049), lat[iy], land)
        c, e = SAN_EXPS
        ci, ei = pair_indices(model, names[c], names[e])
        pairs = [(names[c][i], names[e][j]) for i, j in zip(ci, ei)]
        pairings[model] = pairs
        summaries[model] = {}
        for key in ('t', 'q'):
            vals = member_metrics(series[c, key][ci], series[e, key][ei], YEARS[WINDOW], MONTHS)
            all_values[key].append(vals)
            summaries[model][key] = {k: model_summary(vals[k]) for k in KEYS}
            for absolute in ('mu_case', 'mu_control'):
                summaries[model][key][absolute]['p'] = None
            for j, (ctrl, case) in enumerate(pairs):
                metrics.append(dict(model=model, metric=key, control_member=ctrl, case_member=case,
                                    **{k: float(vals[k][j]) for k in KEYS}))
        wet.append(dict(model=model, mask='EA_land', metric='tw', basis='monthly_OLS', unit='degC/year',
                        n_case=10, n_reference=10, case_mean=float(tw_slopes[e].mean()),
                        reference_mean=float(tw_slopes[c].mean()), **welch_difference(tw_slopes[e], tw_slopes[c])))
    write_csv(a.output/'member_metrics.csv', metrics)
    write_csv(a.output/'ramip_summary.csv', wet)
    if len(a.models) > 1:
        summaries['MMM'] = {key: {k: mmm_summary([v[k] for v in all_values[key]]) for k in KEYS}
                            for key in ('t', 'q')}
        for key in ('t', 'q'):
            for absolute in ('mu_case', 'mu_control'):
                summaries['MMM'][key][absolute]['p'] = None
        values = np.array([r['difference'] for r in wet])
        half = stats.t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
        write_csv(a.output/'ramip_mmm.csv', [dict(mask='EA_land', basis='monthly_OLS', metric='tw',
                  unit='degC/year', n_models=len(values), mean=float(values.mean()),
                  ci95_low=float(values.mean()-half), ci95_high=float(values.mean()+half),
                  positive_models=int((values > 0).sum()), interval='t interval across model means')])
    (a.output/'results.json').write_text(json.dumps(dict(models=a.models, pairing=pairings,
                summaries=summaries), indent=2, allow_nan=False)+'\n')


def maps(a):
    from step_R7sb_regrid_to_2deg import make_target_ds, regrid_one
    lat2, lon2 = np.arange(-89., 90., 2), np.arange(1., 360., 2)
    target = make_target_ds(lat2, lon2)
    land = regrid_lsm(lat2, lon2)
    means, pvalues = {}, {}
    for var in ('tas', 'q2m_derived'):
        model_means, pairs = [], []
        for model in a.models:
            print(f'Global 2-degree map: {model}, {var}', flush=True)
            series, slopes, members = {}, {}, {}
            for exp in SAN_EXPS:
                with read_cache(a, model, exp, var, 'ensmean') as ds:
                    if exp == SAN_EXPS[0]:
                        lat, lon = ds.lat.values.copy(), ds.lon.values.copy()
                    check_grid(lat, lon, ds)
                    series[exp] = ds[var].isel(year=WINDOW).values
                with read_cache(a, model, exp, var, 'ensemble') as ds:
                    check_grid(lat, lon, ds)
                    members[exp] = ds.attrs['members'].split(',')
                    slopes[exp] = np.stack([monthly_slopes(ds[var].isel(member=j, year=WINDOW).values,
                                                YEARS[WINDOW], MONTHS) for j in range(ds.sizes['member'])])
            c, e = SAN_EXPS
            ci, ei = pair_indices(model, members[c], members[e])
            # Published centers used float32 ensemble-mean differences before OLS.
            center = monthly_slopes(series[e]-series[c], YEARS[WINDOW], MONTHS).astype('f4')
            native = xr.Dataset({'center': (('lat','lon'), center),
                                 'diff': (('pair','lat','lon'), slopes[e][ei] - slopes[c][ci])},
                                coords={'lat': lat, 'lon': lon})
            result = regrid_one(native, target)
            model_means.append(result.center.values.astype('f4'))
            pairs.append(result['diff'].values)
        means[var] = np.nanmean(model_means, axis=0).astype(float)
        pvalues[var] = stats.ttest_1samp(np.concatenate(pairs), 0, axis=0).pvalue
    np.savez_compressed(a.output/'physical_fields.npz', temperature_K_decade=means['tas']*10,
                        humidity_gkg_decade=means['q2m_derived']*10000, latitude=lat2, longitude=lon2,
                        land=land, humidity_significant=land & (pvalues['q2m_derived'] < .1))
    np.savez_compressed(a.output/'ramip_paired_pvalues.npz', lat=lat2, lon=lon2,
                        t=pvalues['tas'], q=pvalues['q2m_derived'], models=a.models)


def aod(a):
    import extract_ramip_stagem as e4
    import stagem_common as sc
    import step_A3b_ramip_mmm_aod_map as a3
    a3.CACHE_JJA_ROOT = a.cache_root
    land = regrid_lsm(e4.LAT2, e4.LON2)
    per, maps2 = {'box': [], 'land': []}, []
    for model in a.models:
        print(f'AOD: {model}', flush=True)
        annual = {}
        for exp in SAN_EXPS:
            with read_cache(a, model, exp, 'od550aer', 'ensmean') as ds:
                if exp == SAN_EXPS[0]:
                    lat, lon = ds.lat.values.astype(float), ds.lon.values.astype(float)
                check_grid(lat, lon, ds)
                annual[exp] = np.nanmean(ds.od550aer.values, axis=1, dtype=float)
        forced = annual[SAN_EXPS[1]]-annual[SAN_EXPS[0]]
        per['box'].append(sc.ea_box_mean(forced, lat, lon))
        on_land = [np.where(land, e4.regrid2(f, lat, lon), np.nan) for f in forced]
        per['land'].append(sc.ea_box_mean(np.stack(on_land), e4.LAT2, e4.LON2))
        field, la, lo = a3.per_model_forced_field(model, 'trend', (2035, 2049))
        maps2.append(a3.regrid_to_2deg(field, la, lo))
    rows, yearly = [], []
    for kind, entries in per.items():
        for model, series in zip(a.models, entries):
            rows += [dict(model=model, mask=kind, year=int(y), forced_AOD=float(v)) for y,v in zip(YEARS,series)]
        for j, y in enumerate(YEARS):
            values = np.asarray(entries)[:, j]
            yearly.append(dict(dataset='RAMIP', mask=kind, year=int(y), value=values.mean(),
                               sd=values.std(ddof=1) if len(values)>1 else ''))
    write_csv(a.output/'ramip_per_model.csv', rows)
    write_csv(a.output/'ramip_aod_yearly.csv', yearly)
    np.savez_compressed(a.output/'ramip_aod_map.npz', a_field=np.nanmean(maps2, axis=0).astype('f4'),
                        a_lat=a3.TARGET_LAT, a_lon=a3.TARGET_LON)


def cc(a):
    import fig_part1_cc_scaling as scaling
    e4 = scaling.e4
    e4.CACHE_JJA = a.cache_root
    iy, ix = select_ea(e4.LAT2, e4.LON2)
    land = regrid_lsm(e4.LAT2, e4.LON2)[np.ix_(iy, ix)]
    w = np.cos(np.deg2rad(e4.LAT2[iy]))[:, None] * land
    models = []
    for model in a.models:
        fields = []
        for var in ('tas', 'q2m_derived', 'hurs'):
            for exp in SAN_EXPS:
                with read_cache(a, model, exp, var, 'ensmean') as ds:
                    if exp == SAN_EXPS[0]:
                        lat, lon = ds.lat.values.copy(), ds.lon.values.copy()
                    check_grid(lat, lon, ds)
            trend, base, lat, lon = scaling.forced_trend_and_base(model, var)
            fields.append([e4.regrid2(field, lat, lon)[np.ix_(iy, ix)] for field in (trend, base)])
        result = scaling.decomp(*(f[0] for f in fields), *(f[1] for f in fields), w)
        models.append(dict(result, md=model))
        print(f'Fractional humidity trend: {model}', flush=True)
    mmm = {k: float(np.mean([m[k] for m in models])) for k in result}
    (a.output/'ramip_cc_values.json').write_text(json.dumps(dict(models=models, MMM=mmm),
                                                          indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    cache = sub.add_parser('cache', help='CMIP6Plus monthly mirror to the adopted member and mean files')
    cache.add_argument('--raw-root', required=True, type=Path)
    cache.add_argument('--cache-root', required=True, type=Path)
    cache.add_argument('--experiment', choices=SAN_EXPS)
    cache.add_argument('--variable', action='append', choices=VARIABLES, help='repeatable; default: tas, hurs, q2m_derived and od550aer')
    ocean = sub.add_parser('ocean', help='monthly surface fluxes and the OISST ocean mask (Step 0)')
    ocean.add_argument('--raw-root', required=True, type=Path)
    ocean.add_argument('--oisst-mask', required=True, type=Path)
    ocean.add_argument('--output', required=True, type=Path)
    for child in (cache, ocean):
        child.add_argument('--model', choices=SAN_MODELS, help='process one model')
    stages = {'regional':regional, 'maps':maps, 'aod':aod, 'cc':cc}
    for name in stages:
        child = sub.add_parser(name)
        child.add_argument('--cache-root', required=True, type=Path)
        child.add_argument('--land-mask', required=True, type=Path)
        child.add_argument('--output', required=True, type=Path)
        child.add_argument('--model', choices=SAN_MODELS, help='one-model diagnostic; omit for manuscript results')
    pack = sub.add_parser('assemble', help='write rebuilt nine-model inputs under output/figure_data')
    for key in ('regional', 'maps', 'aod', 'cc', 'modis', 'output'):
        pack.add_argument('--'+key, required=True, type=Path)
    a = parser.parse_args()
    if a.stage == 'assemble':
        from ramip_assemble import assemble
        return assemble(a)
    a.models = [a.model] if a.model else list(SAN_MODELS)
    destination = a.cache_root if a.stage == 'cache' else a.output
    inputs = a.raw_root if a.stage in ('cache', 'ocean') else a.cache_root
    if destination.resolve().is_relative_to(inputs.resolve()):
        parser.error('Choose a separate output directory outside the input tree.')
    destination.mkdir(parents=True, exist_ok=True)
    if a.stage == 'cache':
        variables = list(dict.fromkeys(a.variable or ['tas','hurs','q2m_derived','od550aer']))
        for model in a.models:
            for exp in ([a.experiment] if a.experiment else SAN_EXPS):
                write_cache(a.raw_root, a.cache_root, model, exp, variables)
    elif a.stage == 'ocean':
        import step0_ramip_dsw as s0
        s0.ROOT, s0.OISST_REF = str(a.raw_root), str(a.oisst_mask)
        s0.MODELS = {m: s0.MODELS[m] for m in a.models}
        # The original function reuses any existing .npz without checking the raw root.
        with TemporaryDirectory(dir=a.output) as tmp:
            s0.OUT_DIR = str(Path(tmp)/'step0_cache')
            s0.CSV_OUT = str(Path(tmp)/'step0_dsw_metrics.csv')
            s0.main()
            with open(s0.CSV_OUT, newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['model'] != 'STATS' and any(int(row[v+'_nmem']) == 0 for v in s0.VARS):
                        raise ValueError(f"No complete surface flux ensemble for {row['model']}")
            for path in Path(tmp).rglob('*'):
                if path.is_file():
                    target = a.output/path.relative_to(tmp)
                    target.parent.mkdir(exist_ok=True, parents=True)
                    path.replace(target)
    else:
        r7.ERA5_LSM_F = str(a.land_mask)
        stages[a.stage](a)


if __name__ == '__main__':
    main()
