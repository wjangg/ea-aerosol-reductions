"""Translate independently rebuilt RAMIP diagnostics into the manuscript reader's files."""
import csv
import json
from pathlib import Path
import pickle
from shutil import copyfile

import numpy as np

from build_ensmean_ensemble import SAN_MODELS
from monthly_tw import write_csv


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def assemble(a):
    root = a.output/'figure_data/project'
    analysis = root/'ANALYSIS'
    paired = analysis/'feedback_followup_20261019/ramip_figure_revision'
    a1 = paired.parent/'A1'
    monthly = analysis/'monthly_tw_20261003'
    aod = analysis/'wrapup/subtasks/aod_land_comparison_811fee0'
    maps = analysis/'physical_units_figures_20261021/fig2'
    tests = analysis/'grims_bivariate_figures_20261115'
    cc = analysis/'s1_s2_cc_revision_20261021'
    s4 = root/'.worktrees/era5-moistening-20260929/figures/feedback_A1_A4_20261020'
    regional = json.loads((a.regional/'results.json').read_text())
    cc_data = json.loads((a.cc/'ramip_cc_values.json').read_text())
    model_rows = read_rows(a.aod/'ramip_per_model.csv')
    models = list(SAN_MODELS)
    if regional['models'] != models or [r['md'] for r in cc_data['models']] != models:
        raise ValueError('The assembled manuscript requires all nine manuscript models.')
    ramip = read_rows(a.aod/'ramip_aod_yearly.csv')
    modis = [r for r in read_rows(a.modis) if r['dataset']=='MODIS' and r['mask']=='land']
    for row in modis:
        row['sd'] = ''
    observations = sorted(modis, key=lambda r: int(r['year']))
    np.testing.assert_array_equal([int(r['year']) for r in observations], np.arange(2010, 2024))
    years = np.arange(2015, 2050)
    land_series = sorted((r for r in ramip if r['mask']=='land'), key=lambda r: int(r['year']))
    np.testing.assert_array_equal([int(r['year']) for r in land_series], years)
    per = np.array([[float(r['forced_AOD']) for r in sorted(
                    (r for r in model_rows if r['model']==m and r['mask']=='land'),
                    key=lambda r: int(r['year']))] for m in models])
    means, sd = per.mean(0), per.std(0, ddof=1)
    np.testing.assert_allclose(means, [float(r['value']) for r in land_series], rtol=0, atol=2e-16)
    np.testing.assert_allclose(sd, [float(r['sd']) for r in land_series], rtol=0, atol=2e-16)
    with (np.load(a.maps/'physical_fields.npz') as fields,
          np.load(a.maps/'ramip_paired_pvalues.npz') as p,
          np.load(a.aod/'ramip_aod_map.npz') as aerosol):
        if list(p['models']) != models:
            raise ValueError('Fig. 2c needs the paired map from all nine models.')
        np.testing.assert_array_equal(p['lat'], fields['latitude'])
        np.testing.assert_array_equal(p['lon'], fields['longitude'])
        np.testing.assert_array_equal(fields['humidity_significant'], fields['land'] & (p['q'] < .1))
        payload = dict(lat_2d=p['lat'], lon_2d=p['lon'], lsm_2d=fields['land'],
                       sig_q=fields['humidity_significant'], common_models=models, n_models=len(models),
                       pts_n=np.array([len(regional['pairing'][m]) for m in models]))
        # Crop rectangle in inches measured from the pinned pre-physical-unit layout.
        # The final drawer supplies the T/q centers, spreads and map from the physical fields.
        data = dict(payload=payload,
                    figure_bounds=(0.10013888888888886, -0.07277777777777782,
                                   11.207229166666666, 6.788333333333333),
                    yrs_o=np.arange(2010, 2024), val_anom=np.array([float(r['value']) for r in observations]),
                    yrs_r=years, mmm_r=means, std_r=sd, **{k: aerosol[k] for k in ('a_field','a_lat','a_lon')})
    for folder in (a1, paired, monthly, aod, maps, tests, cc, s4):
        folder.mkdir(parents=True, exist_ok=True)
    for filename in ('member_metrics.csv', 'results.json'):
        copyfile(a.regional/filename, a1/filename)
    for filename in ('ramip_summary.csv', 'ramip_mmm.csv'):
        copyfile(a.regional/filename, monthly/filename)
    copyfile(a.maps/'physical_fields.npz', maps/'physical_fields.npz')
    copyfile(a.maps/'ramip_paired_pvalues.npz', tests/'ramip_paired_pvalues.npz')
    copyfile(a.aod/'ramip_per_model.csv', aod/'ramip_per_model.csv')
    write_csv(aod/'aod_yearly_comparison.csv', observations+ramip,
              fieldnames=('dataset','mask','year','value','sd'))
    copyfile(a.cc/'ramip_cc_values.json', cc/'cc_values.json')
    (s4/'data.json').write_text(json.dumps({'a1': regional}, indent=2, allow_nan=False)+'\n')
    with (paired/'revised_payload.pkl').open('wb') as stream:
        pickle.dump(data, stream)
