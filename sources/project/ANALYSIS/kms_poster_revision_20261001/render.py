"""Poster regional means from saved analyses; no new model analysis."""
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT/'.worktrees/era5-moistening-20260929'
OUT = REPO/'figures/kms_poster_revision_20261001'
MODEL = ROOT/'ANALYSIS/research_reanalysis_20260921'
COLORS = {'CO2': '#E69F00', 'BCSO2': '#202020', 'BC': '#1E90FF', 'SO2': '#FF1744'}
LABELS = {'CO2': r'CO$_2$', 'BCSO2': r'BC+SO$_2$', 'BC': 'BC', 'SO2': r'SO$_2$'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 20, 'axes.labelsize': 21,
                     'xtick.labelsize': 21, 'ytick.labelsize': 19, 'legend.fontsize': 20,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def select(rows, **keys):
    found = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(found) != 1:
        raise ValueError(f'Expected one record for {keys}; got {len(found)}')
    return found[0]


def means_figure(rows, metrics, titles, cases, letters=('a', 'b')):
    fig, axes = plt.subplots(1, len(metrics), figsize=(12, 3.0), sharex=True, squeeze=False)
    axes = axes[0]
    records = []
    for j, case in enumerate(cases):
        for i, metric in enumerate(metrics):
            ax = axes[i]
            row = select(rows, metric=metric, contrast=case+'-CTRLNS', region='ea_land', season='JJA')
            mean, lo, hi, p = [float(row[k]) for k in ('difference', 'ci95_low', 'ci95_high', 'p')]
            artist = ax.errorbar(mean, j, xerr=[[mean-lo], [hi-mean]], fmt='o',
                                color=COLORS[case], mfc=COLORS[case] if p < .05 else 'white',
                                ms=10, capsize=5, lw=2)
            np.testing.assert_allclose(artist.lines[0].get_xdata(orig=False), [mean], rtol=0, atol=0)
            np.testing.assert_allclose(artist.lines[2][0].get_segments()[0][:, 0], [lo, hi], rtol=0, atol=1e-12)
            records.append(dict(metric=metric, case=case, mean=mean, low=lo, high=hi, p=p))
    for ax, title, letter in zip(axes, titles, letters):
        ax.axvline(0, color='#aebdbb', lw=1)
        ax.set(yticks=range(len(cases)), yticklabels=['Δ('+LABELS[c]+')' for c in cases],
               ylim=(len(cases)-.5, -.5), xlabel=r'W m$^{-2}$')
        ax.set_title(f'{letter}  {title}', loc='left', fontsize=23, fontweight='bold', pad=12)
        ax.tick_params(labelsize=23)
        ax.tick_params(axis='y', length=0, pad=9)
        ax.xaxis.label.set_size(23)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.margins(x=.12)
    fig.subplots_adjust(left=.16, bottom=.30, right=.96, top=.83, wspace=.72)
    return fig, records


def humidity_figure(rows, cases=('CO2', 'BCSO2', 'BC', 'SO2')):
    records = []
    for case in cases:
        data = {key: float(select(rows, contrast=case+'-CTRLNS', region='ea_land', component=key)['mean'])
                for key in ('temperature', 'relative_humidity', 'pressure', 'residual', 'total')}
        data['closure_residual'] = data.pop('residual')
        # Presentation remainder groups pressure with the original numerical residual.
        data['residual'] = data['total']-data['temperature']-data['relative_humidity']
        np.testing.assert_allclose(data['residual'], data['pressure']+data['closure_residual'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(sum(data[k] for k in ('temperature', 'relative_humidity', 'residual')),
                                   data['total'], rtol=0, atol=1e-12)
        records.append(dict(case=case, **data))
    fig, ax = plt.subplots(figsize=(9.5, 3.3))
    ax.axhline(0, color='#aebdbb', lw=1)
    x = np.arange(len(cases))
    for key, label, color, offset in [('temperature', 'Temperature', '#d97839', -.23),
                                     ('relative_humidity', 'RH', '#329da2', 0),
                                     ('residual', 'Residual', '#aeb8bd', .23)]:
        bars = ax.bar(x+offset, [r[key] for r in records], width=.21, color=color, label=label)
        np.testing.assert_allclose([b.get_height() for b in bars], [r[key] for r in records], rtol=0, atol=0)
    total, = ax.plot(x, [r['total'] for r in records], 'D', ms=8, color='#202020', label=r'Total $\Delta q$')
    np.testing.assert_allclose(total.get_ydata(), [r['total'] for r in records], rtol=0, atol=0)
    ax.set(xticks=x, xticklabels=[LABELS[c] for c in cases], ylabel=r'g kg$^{-1}$', ylim=(-.19, .205))
    ax.set_yticks([-.1, 0, .1, .2])
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(label) for label in ['Temperature', 'RH', 'Residual', r'Total $\Delta q$']]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc='lower center',
              bbox_to_anchor=(.5, 1), ncol=4, frameon=False, columnspacing=.8, handletextpad=.3, borderaxespad=0)
    fig.subplots_adjust(left=.16, bottom=.22, right=.99, top=.76)
    return fig, records


def cc_figure(rows):
    """Re-layout the two saved ERA5 trend decompositions; no fits or raw data."""
    records = []
    for tag, period in [('P1', '1999–2011'), ('P2', '2011–2023')]:
        row = select(rows, metric='EAland_cc_trend_era5'+tag)
        terms = [Decimal(v) for v in re.search(
            r'th ([+-][0-9.]+) rh ([+-][0-9.]+) res ([+-][0-9.]+)', row['note']).groups()]
        total = Decimal(re.search(r'dq/q([+-][0-9.]+)', row['value']).group(1))
        assert sum(terms) == total
        records.append(dict(period=period, terms=[float(v) for v in terms], total=float(total)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.0), sharey=True)
    fig.subplots_adjust(left=.08, right=.995, bottom=.26, top=.76, wspace=.20)
    for ax, row in zip(axes, records):
        bars = ax.bar(range(3), row['terms'], width=.62,
                      color=['#397d78', '#71818a', '#c9cecd'], edgecolor='#71818a', linewidth=.6)
        total_line = ax.axhline(row['total'], color='#27343a', lw=1.3)
        ax.axhline(0, color='#aebdbb', lw=.7)
        ax.set(ylim=(-.43, .43), xlim=(-.55, 2.55), yticks=[-.3, 0, .3],
               xticks=range(3), xticklabels=['Temperature', 'RH', 'Residual'])
        ax.tick_params(axis='x', length=0, labelsize=22, pad=5)
        ax.tick_params(axis='y', labelsize=19)
        ax.set_title(row['period'], loc='left', fontsize=23, fontweight='bold', pad=7)
        ax.set_title(f"Total {row['total']:+.3f}", loc='right', fontsize=20, pad=7)
        np.testing.assert_array_equal([p.get_height() for p in bars], row['terms'])
        np.testing.assert_array_equal(total_line.get_ydata(), [row['total']]*2)
    return fig, records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (HERE/'previews').mkdir(exist_ok=True)
    paths = {'climate': MODEL/'03_climate_response/response_summary.csv',
             'direct': MODEL/'03_climate_response/direct_contrasts.csv',
             'radiation': MODEL/'02_chem_radiation/radiation_summary.csv',
             'humidity': MODEL/'03_climate_response/humidity_decomposition.csv',
             'era5_cc': ROOT/'ANALYSIS/part1_compound/moisture_circ_metrics.csv'}
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = {str(p): sha(p) for p in paths.values()}
    data = {k: list(csv.DictReader(p.open())) for k, p in paths.items()}
    outputs = [
        ('surface_energy_means', means_figure(data['climate'], ['swnet', 'hfss'],
                                             ['Net shortwave', 'Sensible heat'], ['CO2', 'BCSO2'])),
        ('species_radiation_means', means_figure(data['radiation'], ['irf_toa', 'irf_sfc'],
                                                ['TOA IRF', 'Surface IRF'], ['BC', 'SO2', 'BCSO2'], letters=('c', 'd'))),
        ('era5_cc_poster', cc_figure(data['era5_cc'])),
    ]
    checks = {}
    for name, (fig, records) in outputs:
        if name != 'era5_cc_poster' or not (OUT/(name+'.pdf')).exists():
            fig.savefig(OUT/(name+'.pdf'))
        fig.savefig(HERE/'previews'/(name+'.png'), dpi=150)
        plt.close(fig)
        checks[name] = records
    climate = {(r['metric'], r['contrast']): r for r in data['climate']
               if r['region'] == 'ea_land' and r['season'] == 'JJA'}
    direct = [select(data['direct'], metric=key, contrast='BCSO2-CO2', region='ea_land', season='JJA')
              for key in ('swnet', 'hfss')]
    for row in direct:
        mean_difference = float(climate[row['metric'], 'BCSO2-CTRLNS']['difference'])-float(climate[row['metric'], 'CO2-CTRLNS']['difference'])
        np.testing.assert_allclose(mean_difference, float(row['difference']), atol=1e-12, rtol=0)
    assert before == {str(p): sha(p) for p in paths.values()}
    (OUT/'validation.json').write_text(json.dumps(dict(status='PASS', source_sha256=before,
        figures=checks, archived_direct_contrasts=direct,
        display=dict(figure='Fig. 5', panels={'a':'surface_energy_means/swnet', 'b':'surface_energy_means/hfss',
                                            'c':'species_radiation_means/irf_toa', 'd':'species_radiation_means/irf_sfc'},
                     orientation='experiment rows, horizontal means and 95% confidence intervals',
                     case_notation='Δ(experiment) = experiment minus CTL; matches Fig. 4',
                     era5_cc='Fig. 2; standalone ERA5 relative JJA humidity trends (% per year); original saved three-decimal terms'),
        outputs={p.name: sha(p) for p in OUT.glob('*.pdf')}), indent=2)+'\n')
    print('PASS: Fig. 5a–d preserves 10 horizontal mean/interval points; Fig. 2 preserves 6 ERA5 CC terms and 2 totals; sources unchanged.')


if __name__ == '__main__':
    main()
