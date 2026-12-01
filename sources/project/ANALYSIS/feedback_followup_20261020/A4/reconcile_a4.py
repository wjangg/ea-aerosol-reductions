"""Reconcile saved humidity diagnostics; no new raw-data trend analysis."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARTS = ('temperature', 'pressure', 'relative_humidity', 'residual')


def select_one(rows, **keys):
    matches = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f'Expected one saved row: {keys}; found {len(matches)}')
    return matches[0]


def era5_terms(rows):
    output = []
    for tag, period in (('P1', '1999–2011'), ('P2', '2011–2023')):
        row = select_one(rows, metric='EAland_cc_trend_era5'+tag)
        if (row['dataset'], row['state'], row['unit']) != ('ERA5', tag+' trend', 'K/yr, %/yr'):
            raise ValueError('ERA5 source definition or units mismatch')
        match = re.fullmatch(r'th ([+-]\d+\.\d+) rh ([+-]\d+\.\d+) res ([+-]\d+\.\d+)(?: \(CC x\d+\.\d+\))?', row['note'])
        value = re.fullmatch(r'bT([+-]\d+\.\d+) dq/q([+-]\d+\.\d+)', row['value'])
        if match is None or value is None:
            raise ValueError('Unrecognized ERA5 saved-term notation')
        temperature, rh, residual = map(Decimal, match.groups())
        total = Decimal(value[2])
        if temperature+rh+residual != total:
            raise ValueError('Saved ERA5 terms do not close at their stored precision')
        output.append(dict(period=period, temperature=temperature, relative_humidity=rh,
                           residual=residual, total=total, unit='% yr-1',
                           status='saved three-decimal diagnostic; not a new fit'))
    change = {key: output[1][key]-output[0][key] for key in ('temperature', 'relative_humidity', 'residual', 'total')}
    output.append(dict(period='P2 minus P1', **change, unit='% yr-1',
                       status='arithmetic difference of saved rounded diagnostics; not acceleration or causal attribution'))
    return output


def grims_terms(summary, annual):
    output = []
    for case in ('BCSO2', 'CO2', 'BC', 'SO2'):
        contrast = case+'-CTRLNS'
        terms, samples = {}, {}
        for component in ('total',)+PARTS:
            row = select_one(summary, contrast=contrast, component=component)
            subset = [r for r in annual if r['contrast'] == contrast and r['component'] == component]
            if (row['unit'], row['region']) != ('g kg-1', 'ea_land') or any(
                    (r['unit'], r['region']) != ('g kg-1', 'ea_land') for r in subset):
                raise ValueError('GRIMs saved source definition or units mismatch')
            subset.sort(key=lambda r: int(r['year']))
            if [int(r['year']) for r in subset] != list(range(2015, 2035)):
                raise ValueError('GRIMs annual coverage must be exactly 2015–2034')
            samples[component] = np.array([float(r['value']) for r in subset])
            terms[component] = float(row['mean'])
            if not np.isfinite(samples[component]).all() or not np.isfinite(terms[component]) or not np.isclose(
                    samples[component].mean(), terms[component], atol=1e-12, rtol=0):
                raise ValueError('GRIMs summary does not match finite annual saved values')
        closure = samples['total']-sum(samples[k] for k in PARTS)
        if np.max(np.abs(closure)) > 1e-12 or abs(terms['total']-sum(terms[k] for k in PARTS)) > 1e-12:
            raise ValueError('GRIMs saved decomposition fails closure')
        output.append(dict(experiment=case, **terms, unit='g kg-1', annual_count=20,
            max_annual_closure=float(np.max(np.abs(closure))),
            method='saved monthly-grid symmetric T/pressure/RH partition; matched-year diagnostic, not paired inference',
            provenance=('climate1 production binary/build equivalence unverified' if case == 'SO2'
                        else 'archived climate2 payload supported; launch-time binary digest unavailable')))
    return output


def main():
    paths = dict(era5=ROOT/'ANALYSIS/part1_compound/moisture_circ_metrics.csv',
                 grims=ROOT/'ANALYSIS/research_reanalysis_20260921/03_climate_response/humidity_decomposition.csv',
                 annual=ROOT/'ANALYSIS/research_reanalysis_20260921/03_climate_response/humidity_decomposition_annual.csv',
                 era5_code=ROOT/'ANALYSIS/part1_compound/fig_part1_cc_scaling.py',
                 grims_code=ROOT/'ANALYSIS/research_reanalysis_20260921/03_climate_response/climate_response.py',
                 poster_code=ROOT/'ANALYSIS/kms_poster_revision_20261001/render.py',
                 poster_sources=ROOT/'.worktrees/era5-moistening-20260929/figures/kms_poster_revision_20261001/SOURCES.md')
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}

    def read(name):
        with paths[name].open() as stream:
            return list(csv.DictReader(stream))

    era5 = era5_terms(read('era5'))
    grims = grims_terms(read('grims'), read('annual'))
    for filename, rows in (('era5_saved_terms.csv', era5), ('grims_saved_terms.csv', grims)):
        with (HERE/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = dict(era5=era5, grims=grims, source_sha256=hashes,
        era5_definition='JJA 1999–2011 and 2011–2023; 20–53N,95–133E; 0.25-degree land>0.5; gridwise terms weighted by qbar*cos(lat)',
        era5_precision='three-decimal archived values only; arithmetic P2-P1, no new trend fits or significance tests',
        grims_definition='JJA 2015–2034 model years, equal months; native Gaussian EA land; saved symmetric state difference, not trend',
        limitations=['ERA5 periods share 2011; no independent-period inference.',
                     'Diagnostic temperature/RH terms are not separate causal forcing contributions.',
                     'GRIMs pressure is explicit; GRIMs roundoff residual is not ERA5 trend residual.',
                     'GRIMs nonlinear partition uses matched model years as a diagnostic convention; no paired inference.',
                     'Outdated source docstring values/domain are not used; current code and poster records define the audit.',
                     'Older provenance language is superseded by the qualified A2 audit; production gaps remain.'])
    for path, digest in hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    (HERE/'results.json').write_text(json.dumps(result, default=str, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(dict(era5=era5, grims=grims), default=str, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
