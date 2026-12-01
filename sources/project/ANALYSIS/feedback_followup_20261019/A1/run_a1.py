"""A1 native-grid regional means and paired monthly trends."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/'ANALYSIS/monthly_tw_20261003'
FIG = HERE.parent/'ramip_figure_revision'
sys.path.insert(0, str(FIG))
sys.path.insert(0, str(OLD))
from paired_statistics import difference_summary, monthly_slopes, pair_indices
from monthly_tw import area_mean

EXPS = ('ssp370', 'ssp370-eas126aer')
YEARS = np.arange(2035, 2050)
MONTHS = np.array([6, 7, 8])
KEYS = ('mu_control', 'mu_case', 'delta_mu', 'beta_control', 'beta_case', 'delta_beta')


def member_metrics(control, case, years, months):
    c, e = np.asarray(control, float), np.asarray(case, float)
    if (c.ndim != 3 or c.shape != e.shape or c.shape[1:] != (15, 3)
            or not np.isfinite(c).all() or not np.isfinite(e).all()):
        raise ValueError('Expected finite, matching (member, 15 years, 3 months) arrays')
    b_c = np.array([monthly_slopes(a, years, months) for a in c])
    b_e = np.array([monthly_slopes(a, years, months) for a in e])
    mu_c, mu_e = c.mean(axis=(1, 2)), e.mean(axis=(1, 2))
    delta_mu, delta_beta = mu_e - mu_c, b_e - b_c
    np.testing.assert_allclose(delta_mu, (e-c).mean(axis=(1, 2)), rtol=0, atol=2e-12)
    np.testing.assert_allclose(delta_beta, [monthly_slopes(a, years, months) for a in e-c],
                               rtol=0, atol=2e-12)
    return dict(mu_control=mu_c, mu_case=mu_e, delta_mu=delta_mu,
                beta_control=b_c, beta_case=b_e, delta_beta=delta_beta)


def model_summary(values):
    a = np.asarray(values, float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError('Expected finite member statistics')
    result = difference_summary(a)
    return dict(mean=float(result['mean']), sd=float(result['sd']), p=float(result['p']),
                n=int(result['n']), positive_count=int((a > 0).sum()),
                negative_count=int((a < 0).sum()), zero_count=int((a == 0).sum()))


def mmm_summary(model_values):
    means = np.array([np.mean(a) for a in model_values])
    result = model_summary(means)
    result.update(p=model_summary(np.concatenate(model_values))['p'],
                  n_models=len(means), n_pairs=sum(len(a) for a in model_values),
                  min_model_mean=float(means.min()), max_model_mean=float(means.max()))
    return result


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

    def rows(path):
        with source(path, True).open(newline='') as stream:
            return list(csv.DictReader(stream))

    prior = json.loads(source(FIG/'statistics.json', True).read_text())
    qc = json.loads(source(OLD/'ramip_qc.json', True).read_text())
    old_sources = {r['path']: r for r in qc['sources']}
    old_series, old_slopes = rows(OLD/'ramip_series.csv'), rows(OLD/'ramip_member_slopes.csv')
    mean_lookup = {(r['model'], r['metric'], r['experiment'], r['member'], int(r['year'])): float(r['value'])
                   for r in old_series if r['mask'] == 'EA_land'}
    slope_lookup = {(r['model'], r['metric'], r['experiment'], r['member']): float(r['slope_per_year'])
                    for r in old_slopes if r['mask'] == 'EA_land' and r['basis'] == 'monthly_OLS'}
    models = list(prior['pairings'])
    assert len(models) == 9
    member_rows, summary_rows, monthly_rows, checks = [], [], [], []
    summaries, values_by_metric = {}, {'t': [], 'q': []}
    for model in models:
        print('A1 regional values:', model, flush=True)
        with Dataset(source(OLD/f'ramip_{model}_trend_maps.nc', True)) as ds:
            lat, lon = np.array(ds['lat'][:]), np.array(ds['lon'][:])
            mask = np.array(ds['EA_land'][:], dtype=bool)
        assert int(mask.sum()) == qc['models'][model]['mask_cells']['EA_land']
        summaries[model] = {}
        for metric, var, unit, factor in [('t', 'tas', 'K', 1.), ('q', 'q2m_derived', 'kg kg-1', 1000.)]:
            arrays, names = {}, {}
            for exp in EXPS:
                path = source(Path('/geodata3/ginseng15/compound/ramip/cache_jja')/model/f'{exp}_ensemble_{var}_jja.nc')
                old = old_sources[str(path)]
                assert path.stat().st_size == old['bytes'] and path.stat().st_mtime_ns == old['mtime_ns']
                with Dataset(path) as ds:
                    assert ds.units == unit and ds.model == model and ds.experiment == exp
                    names[exp] = ds.members.split(',')
                    assert names[exp] == qc['models'][model]['members'][exp].split(',')
                    assert len(names[exp]) == 10
                    iy = np.flatnonzero((ds['lat'][:] >= 20) & (ds['lat'][:] <= 53))
                    ix = np.flatnonzero((ds['lon'][:] >= 95) & (ds['lon'][:] <= 133))
                    it = np.flatnonzero((ds['year'][:] >= 2035) & (ds['year'][:] <= 2049))
                    np.testing.assert_array_equal(ds['year'][it], YEARS)
                    np.testing.assert_array_equal(ds['month'][:], MONTHS)
                    np.testing.assert_allclose(ds['lat'][iy], lat, rtol=0, atol=1e-10)
                    np.testing.assert_allclose(ds['lon'][ix], lon, rtol=0, atol=1e-10)
                    assert ds[var].dimensions == ('member', 'year', 'month', 'lat', 'lon')
                    raw = np.ma.filled(ds[var][:, it, :, iy, ix], np.nan).astype(float)*factor
                assert np.isfinite(raw).all(), path
                assert (raw > 180).all() and (raw < 350).all() if metric == 't' else ((raw > 0).all() and (raw < 50).all())
                series = area_mean(raw, lat, mask)
                arrays[exp] = series
                previous_mean = np.array([[mean_lookup[(model, metric, exp, m, int(y))]
                                           for y in YEARS] for m in names[exp]])
                if metric == 't':
                    previous_mean += 273.15
                mean_error = float(np.max(np.abs(series.mean(axis=2)-previous_mean)))
                assert mean_error < 2e-10, (model, metric, exp, mean_error)
                new_beta = np.array([monthly_slopes(a, YEARS, MONTHS) for a in series])
                previous_beta = np.array([slope_lookup[(model, metric, exp, m)] for m in names[exp]])
                beta_error = float(np.max(np.abs(new_beta-previous_beta)))
                assert beta_error < 1e-8, (model, metric, exp, beta_error)
                checks.append(dict(model=model, metric=metric, experiment=exp,
                                   selected_grid_months=int(raw.size), land_cells=int(mask.sum()),
                                   min_value=float(raw.min()), max_value=float(raw.max()),
                                   max_annual_mean_error=mean_error, max_slope_error_per_year=beta_error))
                for j, m in enumerate(names[exp]):
                    for k, year in enumerate(YEARS):
                        for l, month in enumerate(MONTHS):
                            monthly_rows.append(dict(model=model, metric=metric, experiment=exp, member=m,
                                                     year=int(year), month=int(month), value=float(series[j, k, l])))
            ci, ei = pair_indices(model, names[EXPS[0]], names[EXPS[1]])
            pairs = list(zip(np.array(names[EXPS[0]])[ci], np.array(names[EXPS[1]])[ei]))
            assert [list(pair) for pair in pairs] == prior['pairings'][model]
            vals = member_metrics(arrays[EXPS[0]][ci], arrays[EXPS[1]][ei], YEARS, MONTHS)
            values_by_metric[metric].append(vals)
            for j, (c, e) in enumerate(pairs):
                member_rows.append(dict(model=model, metric=metric, control_member=c, case_member=e,
                                        **{key: float(vals[key][j]) for key in KEYS}))
            summaries[model][metric] = {}
            for key in KEYS:
                result = model_summary(vals[key])
                # Absolute climate means are context, not a test against zero kelvin.
                if key in ('mu_control', 'mu_case'):
                    result['p'] = None
                summaries[model][metric][key] = result
    summaries['MMM'] = {}
    for metric in ('t', 'q'):
        summaries['MMM'][metric] = {}
        for key in KEYS:
            result = mmm_summary([vals[key] for vals in values_by_metric[metric]])
            if key in ('mu_control', 'mu_case'):
                result['p'] = None
            summaries['MMM'][metric][key] = result
        old = prior['regional'][metric]['mmm']
        assert abs(summaries['MMM'][metric]['delta_beta']['mean']-old['mean']) < 1e-8
    for model in models+['MMM']:
        for metric in ('t', 'q'):
            for key in KEYS:
                s = summaries[model][metric][key]
                scale = 10. if 'beta' in key else 1.
                summary_rows.append(dict(model=model, metric=metric, statistic=key,
                    unit=('K' if metric == 't' else 'g kg-1')+(' decade-1' if 'beta' in key else ''),
                    mean=s['mean']*scale, sd=s['sd']*scale, p=s['p'],
                    significant_p_lt_01=None if s['p'] is None else bool(s['p'] < .1),
                    n_spread=s['n'], n_test=90 if model == 'MMM' else 10,
                    sd_basis='9 model means' if model == 'MMM' else '10 member statistics',
                    positive_count=s['positive_count'], negative_count=s['negative_count'], zero_count=s['zero_count'],
                    min_model_mean=s.get('min_model_mean', np.nan)*scale,
                    max_model_mean=s.get('max_model_mean', np.nan)*scale))
    for filename, data in [('member_metrics.csv', member_rows), ('summary.csv', summary_rows),
                           ('regional_monthly_series.csv', monthly_rows)]:
        with (HERE/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for entry in sources:
        st = Path(entry['path']).stat()
        assert st.st_size == entry['bytes'] and st.st_mtime_ns == entry['mtime_ns']
    result = dict(models=models, summaries=summaries, checks=checks, sources=sources,
                  pairing=prior['pairings'], sources_unchanged=True,
                  member_units='mu: K or g kg-1; beta: same unit per year; summary.csv beta per decade',
                  method='native-grid EA land, cos(latitude); equal JJA months and years; monthly OLS 2035–2049',
                  uncertainty='model SD of 10 members; MMM SD of 9 model means; ddof=1; not CI',
                  test='two-sided paired t-test for contrasts (model n=10; MMM pooled n=90); one-sample test for individual scenario trends; p<0.1',
                  limitations=['Pairing convention is not proof of identical restarts.',
                               'MMM pooled p assumes independent member contrasts; model dependence is not corrected.',
                               'SSP370 trends are total background changes, not greenhouse-gas-only effects.',
                               'Previous member slopes were stored after float32 grid-point rounding; this calculation remains float64.'])
    (HERE/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summaries['MMM'], indent=2), flush=True)


if __name__ == '__main__':
    main()
