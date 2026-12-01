"""Recompute only the member spread and significance used by RAMIP figures."""
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys

from netCDF4 import Dataset
import numpy as np
from scipy import stats
import xarray as xr

from paired_statistics import difference_summary, monthly_slopes, pair_indices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = Path('/home/ginseng15/task2/script-01/compound/analysis')
RAW = Path('/geodata3/ginseng15/compound/ramip')
sys.path.insert(0, str(LEGACY))
from step_R7sb_regrid_to_2deg import make_target_ds, regrid_one

EXPS = ('ssp370', 'ssp370-eas126aer')
SOURCES = []


def source(path, hash_file=False):
    path = Path(path)
    record = dict(path=str(path), size=path.stat().st_size,
                  mtime_ns=path.stat().st_mtime_ns)
    if hash_file:
        record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    SOURCES.append(record)
    return path


def rows(path):
    with source(path, True).open(newline='') as stream:
        return list(csv.DictReader(stream))


def regional(payload):
    members = rows(ROOT/'ANALYSIS/monthly_tw_20261003/ramip_member_slopes.csv')
    previous = rows(ROOT/'ANALYSIS/monthly_tw_20261003/ramip_summary.csv')
    old_mmm = rows(ROOT/'ANALYSIS/monthly_tw_20261003/ramip_mmm.csv')
    normalization = rows(LEGACY/'cache/step_R7_sanity_pass_fail_2deg_w2035-2049_raw.csv')
    sigma = {metric: float(next(r for r in normalization if r['level'] == 'MMM'
                               and r['var'] == var)['sigma_model_native_eamean'])
             for metric, var in [('t', 'tas'), ('q', 'q2m_derived')]}
    result, pairings = {}, {}
    for metric in ('t', 'q', 'tw'):
        models, differences = [], []
        for i, model in enumerate(payload['common_models']):
            selected = {exp: [r for r in members if r['mask'] == 'EA_land'
                             and r['basis'] == 'monthly_OLS' and r['model'] == model
                             and r['metric'] == metric and r['experiment'] == exp]
                        for exp in EXPS}
            ci, ei = pair_indices(model, [r['member'] for r in selected[EXPS[0]]],
                                 [r['member'] for r in selected[EXPS[1]]])
            assert len(ci) == len(ei) == 10
            control = np.array([float(selected[EXPS[0]][j]['slope_per_year']) for j in ci])
            case = np.array([float(selected[EXPS[1]][j]['slope_per_year']) for j in ei])
            pairs = [(selected[EXPS[0]][j]['member'], selected[EXPS[1]][k]['member'])
                     for j, k in zip(ci, ei)]
            if model in pairings:
                assert pairs == pairings[model]
            pairings[model] = pairs
            diff = case - control
            summary = difference_summary(diff)
            np.testing.assert_allclose(summary['p'], stats.ttest_rel(case, control).pvalue,
                                       rtol=1e-13, atol=1e-15)
            old, = [r for r in previous if r['mask'] == 'EA_land'
                    and r['basis'] == 'monthly_OLS' and r['metric'] == metric and r['model'] == model]
            center = float(old['difference'])
            np.testing.assert_allclose(summary['mean'], center, rtol=0, atol=1e-14)
            entry = dict(model=model, mean=center, sd=float(summary['sd']),
                         p=float(summary['p']), n=10, paired_differences=diff.tolist(),
                         old_p=float(old['p']),
                         old_ci95_half=(float(old['ci95_high'])-float(old['ci95_low']))/2)
            if metric in sigma:
                scale = (1/1000 if metric == 'q' else 1) / sigma[metric]
                axis = 'T' if metric == 't' else 'Q'
                # The figure center was computed from float32 ensemble-mean fields.
                delta = center*scale-float(payload['pts_'+axis][i])
                assert abs(delta) < 2e-7, (model, metric, delta)
                entry.update(normalized_sd=entry['sd']*scale,
                             original_figure_center=float(payload['pts_'+axis][i]),
                             recomputed_minus_original_center=delta)
            models.append(entry)
            differences.append(diff)
        means = np.array([r['mean'] for r in models])
        pooled = difference_summary(np.concatenate(differences))
        prior, = [r for r in old_mmm if r['mask'] == 'EA_land'
                  and r['basis'] == 'monthly_OLS' and r['metric'] == metric]
        np.testing.assert_allclose(means.mean(), float(prior['mean']), rtol=0, atol=1e-14)
        mmm = dict(mean=float(prior['mean']), intermodel_sd=float(means.std(ddof=1)),
                   pooled_p=float(pooled['p']), n_pairs=90, n_models=9,
                   old_ci95_half=(float(prior['ci95_high'])-float(prior['ci95_low']))/2)
        result[metric] = dict(models=models, mmm=mmm)
    return result, pairings


def map_significance(payload, pairings):
    target = make_target_ds(payload['lat_2d'], payload['lon_2d'])
    all_differences, checks = [], []
    for model in payload['common_models']:
        print('Humidity paired map:', model, flush=True)
        slopes, coords, members = {}, {}, {}
        for exp in EXPS:
            path = source(RAW/'cache_jja'/model/f'{exp}_ensemble_q2m_derived_jja.nc')
            with Dataset(path) as ds:
                np.testing.assert_array_equal(ds['year'][:], np.arange(2015, 2050))
                np.testing.assert_array_equal(ds['month'][:], [6, 7, 8])
                assert ds['q2m_derived'].units == 'kg kg-1'
                assert ds['q2m_derived'].dimensions == ('member', 'year', 'month', 'lat', 'lon')
                members[exp] = ds.members.split(',')
                coords[exp] = {k: np.array(ds[k][:]) for k in ('lat', 'lon')}
                fields = []
                # Read one member at a time to keep peak memory bounded.
                for j in range(10):
                    values = np.ma.filled(ds['q2m_derived'][j, 20:35], np.nan)
                    fields.append(monthly_slopes(values, np.arange(2035, 2050), [6, 7, 8]))
                slopes[exp] = np.stack(fields)
        for key in ('lat', 'lon'):
            np.testing.assert_allclose(coords[EXPS[0]][key], coords[EXPS[1]][key], rtol=0, atol=1e-10)
        ci, ei = pair_indices(model, members[EXPS[0]], members[EXPS[1]])
        assert list(zip(np.array(members[EXPS[0]])[ci], np.array(members[EXPS[1]])[ei])) == pairings[model]
        diff = slopes[EXPS[1]][ei] - slopes[EXPS[0]][ci]
        # Paired rearrangement cannot change the ensemble-mean response.
        np.testing.assert_allclose(diff.mean(axis=0), slopes[EXPS[1]].mean(axis=0)-slopes[EXPS[0]].mean(axis=0),
                                   rtol=1e-10, atol=1e-16)
        native = xr.Dataset({'difference': (('pair', 'lat', 'lon'), diff)},
                            coords=coords[EXPS[0]])
        on_grid = regrid_one(native, target)['difference'].values
        all_differences.append(on_grid)
        previous_path = source(RAW/'regrid_2deg'/f'{model}_q2m_derived_beta_forced_w2035-2049_2deg_raw.nc')
        with xr.open_dataset(previous_path) as ds:
            previous = ds['beta'].values
        error = float(np.nanmax(np.abs(on_grid.mean(axis=0) - previous)))
        # Old ensemble averaging was float32; allow only tiny absolute rounding.
        assert error < 1e-8, (model, error)
        checks.append(dict(model=model, max_mean_delta_kgkg_per_year=error,
                           pair_count=10, complete_grid_cells=int(np.isfinite(on_grid).all(axis=0).sum())))
    pooled = np.concatenate(all_differences, axis=0)
    summary = difference_summary(pooled)
    np.testing.assert_allclose(summary['p'], stats.ttest_1samp(pooled, 0, axis=0).pvalue,
                               rtol=1e-12, atol=1e-14)
    land = np.asarray(payload['lsm_2d'], dtype=bool)
    significant = (summary['p'] < .1) & land
    old_path = source(RAW/'mmm/MMM_q2m_derived_pvalue_member_w2035-2049_2deg.nc')
    with xr.open_dataset(old_path) as ds:
        old_p = ds['pvalue_member'].values
    np.testing.assert_array_equal(payload['sig_q'], (old_p < .1) & land)
    lon, lat = np.meshgrid(payload['lon_2d'], payload['lat_2d'])
    counts = {}
    for name, mask in [('display_land', land & (lon >= 60) & (lon <= 168) & (lat >= 10) & (lat <= 63)),
                       ('EA_land', land & (lon >= 95) & (lon <= 133) & (lat >= 20) & (lat <= 53))]:
        counts[name] = dict(total=int(mask.sum()), old_p_lt_01=int(((old_p < .1) & mask).sum()),
                            old_p_lt_005=int(((old_p < .05) & mask).sum()),
                            paired_p_lt_01=int(((summary['p'] < .1) & mask).sum()),
                            paired_p_lt_005=int(((summary['p'] < .05) & mask).sum()),
                            gained=int((significant & ~payload['sig_q'] & mask).sum()),
                            lost=int((~significant & payload['sig_q'] & mask).sum()))
    np.savez_compressed(HERE/'paired_humidity_map.npz', p=summary['p'], significant=significant,
                        paired_slopes=pooled, lat=payload['lat_2d'], lon=payload['lon_2d'])
    return dict(model_checks=checks, counts=counts, n_pairs=90, df=89,
                test='two-sided paired t-test; no spatial multiple-testing adjustment',
                old_threshold=.1, new_threshold=.1)


def main():
    with source(ROOT/'ANALYSIS/figure_list_20261003/ramip_land_fix/corrected_payload.pkl', True).open('rb') as stream:
        payload = pickle.load(stream)['payload']
    regions, pairings = regional(payload)
    maps = map_significance(payload, pairings)
    record = dict(regional=regions, pairings=pairings, map=maps,
                  pairing_status='EC-Earth numeric order approved by user; other models match full variant IDs. Restart identities are not asserted.',
                  spread='within-model SD of 10 paired differences; MMM SD of 9 model means; ddof=1',
                  time='OLS over 45 JJA monthly samples in 2035–2049, unchanged', sources=SOURCES)
    (HERE/'statistics.json').write_text(json.dumps(record, indent=2)+'\n')
    with (HERE/'regional_changes.csv').open('w', newline='') as stream:
        names = ['metric', 'model', 'mean', 'sd', 'p', 'old_p', 'old_ci95_half']
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for metric, value in regions.items():
            for row in value['models']:
                writer.writerow(dict(metric=metric, **{key: row[key] for key in names[1:]}))
    print(json.dumps(maps['counts'], indent=2), flush=True)
    print('Revised statistics saved; original inputs not modified.', flush=True)


if __name__ == '__main__':
    main()
