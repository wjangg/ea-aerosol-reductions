"""Reproduce the existing CC calculation from caches without updating source outputs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/home/ginseng15/GRIMs_fixedSST')
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'ANALYSIS/part1_compound/fig_part1_cc_scaling.py'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/grims-s1-s2-cc-mpl')
sys.path.insert(0, str(SOURCE.parent))
import fig_part1_cc_scaling as source


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    np = source.np
    era5_path = ROOT / 'ANALYSIS/era5_humidity_followup_20260910/legacy_cc_reproduction.csv'
    protected_paths = [SOURCE, SOURCE.with_suffix('.png'), SOURCE.parent / 'moisture_circ_metrics.csv', era5_path]
    protected = {str(p): sha(p) for p in protected_paths}
    with era5_path.open() as stream:
        era5 = [{key: (row[key] if key == 'window' else float(row[key]))
                 for key in ('window', 'tot', 'th', 'rh', 'res', 'dT', 'a')}
                for row in csv.DictReader(stream)]
    lat, lon = source.e4.LAT2, source.e4.LON2
    land = source.sc.land_mask_2deg(lat, lon)
    iy, ix = (lat >= 20) & (lat <= 53), (lon >= 95) & (lon <= 133)
    weights = np.cos(np.deg2rad(lat[iy]))[:, None] * np.ones(int(ix.sum()))
    weights = np.where(land[np.ix_(iy, ix)], weights, 0.)
    models, inputs = [], {}
    for model in source.e4.MODELS:
        fields = []
        for variable in ('tas', 'q2m_derived', 'hurs'):
            trend, base, source_lat, source_lon = source.forced_trend_and_base(model, variable)
            fields.append([source.e4.regrid2(field, source_lat, source_lon)[np.ix_(iy, ix)]
                           for field in (trend, base)])
            for experiment in source.e4.EXPS:
                path = source.e4.cache_path(model, experiment, 'ensmean', variable)
                inputs[path] = sha(path)
        result = source.decomp(*(field[0] for field in fields), *(field[1] for field in fields), weights)
        result['md'] = model
        models.append(result)
        print(f'{model}: temperature={result["dT"]:+.4f}, relative q={result["tot"]:+.3f}', flush=True)
    assert len(models) == 9
    mean = {key: float(np.mean([m[key] for m in models])) for key in ('tot', 'th', 'rh', 'res', 'dT', 'a')}
    # Independent recorded results from the adopted 4 September analysis.
    np.testing.assert_allclose([mean[k] for k in ('dT', 'tot', 'th', 'rh', 'res')],
                              [.0100, .043, .060, -.014, -.002], atol=.0005, rtol=0)
    assert all(sha(p) == expected for p, expected in protected.items())
    result = dict(models=models, MMM=mean, era5=era5, source_sha256=protected,
                  cache_sha256=inputs, source_version='2026-09-04 adopted surface-pressure-aware humidity')
    (HERE / 'cc_values.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PASS: existing CC values reproduced; source code, metrics and source artwork unchanged.')


if __name__ == '__main__':
    main()
