"""Approved figure-list reassembly; existing analyses and publications stay read-only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANALYSIS = ROOT / 'ANALYSIS'
REPO = ROOT / '.worktrees/era5-moistening-20260929'
OUT = REPO / 'figures/research_figure_list_20261003'
MODEL = ANALYSIS / 'research_reanalysis_20260921'
TW = ANALYSIS / 'monthly_tw_20261003'
sys.path.insert(0, str(MODEL / '05_slide_revision_20260922'))
import render_revision as r
sys.path.insert(0, str(TW))
import render_results as tw
from matplotlib.lines import Line2D

r.COLORS.update(tw.COLORS)
plt, np = r.plt, r.np
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
PANELS, RECORDS = {}, {}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def protect():
    baseline = HERE / 'protected_sources.json'
    if baseline.exists():
        saved = json.loads(baseline.read_text())
        assert all(sha(p) == h for p, h in saved.items()), 'An existing source or poster changed'
        return saved
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=REPO).decode().split('\0')
    paths = [REPO / p for p in tracked if p]
    paths += list(REPO.glob('*.pdf'))
    paths += [p for p in TW.iterdir() if p.suffix in ('.nc', '.csv', '.pdf', '.py', '.json')]
    paths += [ANALYSIS / 'part1_compound/fig4panel_data.npz', Path(r.__file__), Path(tw.__file__)]
    paths += list((MODEL / '03_climate_response').glob('*.csv'))
    paths += list((MODEL / '02_chem_radiation').glob('*.csv'))
    saved = {str(p): sha(p) for p in sorted(set(paths)) if p.is_file()}
    baseline.write_text(json.dumps(saved, indent=2) + '\n')
    return saved


def save(fig, name, count):
    assert not [t.get_text() for t in fig.texts if t.get_text()], 'No embedded overall title/caption'
    for suffix, dpi in [('pdf', 240), ('png', 140)]:
        fig.savefig(OUT / f'{name}.{suffix}', dpi=dpi, bbox_inches='tight', pad_inches=.07)
    PANELS[name] = count
    plt.close(fig)
    print(f'Saved {name}: {count} panels.', flush=True)


def copy_asset(source, name, count):
    shutil.copy2(source, OUT / (name + source.suffix))
    PANELS[name] = count


def observations():
    source = r.load_module(ANALYSIS / 'part1_compound/fig_part1_compound_4panel.py', 'observation_readonly')
    # The original drawer's import selects Nimbus OTF; restore the project's
    # TrueType family so Matplotlib's Type-42 PDF embedding remains valid.
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.sans-serif': ['DejaVu Sans'], 'pdf.fonttype': 42})
    data = source.load_data()  # Cached, verified inputs only; never call build_data/main.
    fig = plt.figure(figsize=(11, 6.3))
    a = fig.add_axes([.065, .55, .41, .36], projection=source.PR)
    b = fig.add_axes([.565, .55, .41, .36], projection=source.PR)
    c = fig.add_axes([.065, .11, .41, .29])
    d = fig.add_axes([.565, .11, .41, .29])
    source.draw_bivariate(a, data['bt1'], data['bm1'], data['blat'], data['blon'], 'a', source.biv.P1_LABEL, True)
    source.draw_bivariate(b, data['bt2'], data['bm2'], data['blat'], data['blon'], 'b', source.biv.P2_LABEL, False)
    source.draw_bivariate_legend(a)
    source.draw_lines(c, data, 'c')
    source.draw_hh(d, data, 'd')
    for ax in (c, d):
        ax.set_xlabel('Year')
    np.testing.assert_array_equal(c.lines[0].get_ydata(), data['ts_m2'])
    np.testing.assert_array_equal(c.lines[3].get_ydata(), data['ts_md'])
    np.testing.assert_array_equal(d.lines[0].get_ydata(), data['ts_hh'])
    save(fig, 'fig01_observed', 4)
    fig = plt.figure(figsize=(8, 4.4))
    ax = fig.add_axes([.08, .12, .79, .78], projection=source.PR)
    cax = fig.add_axes([.89, .12, .018, .78])
    source.draw_aod_map(fig, ax, cax, data, '')
    save(fig, 'figS01_modis', 1)
    copy_asset(REPO / 'figures/research_figure_list_20260907/fig_part1_ramip.png', 'fig02_ramip', 4)


def draw_forest(ax, records, cases, unit, labels=True):
    ax.axvline(0, color='.6', lw=.8, zorder=0)
    for y, case in enumerate(cases):
        row = records[case]
        mean, lo, hi, p = [float(row[k]) for k in ('difference', 'ci95_low', 'ci95_high', 'p')]
        artist = ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt='o', color=r.COLORS[case],
                            mfc=r.COLORS[case] if p < .05 else 'white', ms=6.5, capsize=3.5, lw=1.5)
        np.testing.assert_allclose(artist.lines[0].get_xdata(orig=False), [mean], atol=0, rtol=0)
        np.testing.assert_allclose(artist.lines[2][0].get_segments()[0][:, 0], [lo, hi], atol=1e-12, rtol=0)
    ax.set(ylim=(len(cases)-.45, -.55), xlabel=unit)
    if labels:
        ax.set_yticks(range(len(cases)), [tw.LABELS[c] for c in cases])
    else:
        ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.margins(x=.15)


def regional_panels(expected, keys, cases, titles, name):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.2))
    for index, (ax, key, title) in enumerate(zip(axes.flat, keys, titles)):
        records = {case: expected[key, case + '-CTRLNS'] for case in cases}
        draw_forest(ax, records, cases, r.ROWS[key][1].strip('[]') or 'AOD')
        ax.set_title(f'{chr(97+index)}  {title}', loc='left', fontsize=12, weight='bold', pad=9)
    fig.tight_layout(h_pad=2.2, w_pad=3.0)
    save(fig, name, 4)


def checked_maps(maps, reference, keys, cases, expected, name, maps_only=False, all_cases=None, first_letter=0):
    fig, checks = r.build_map(maps, reference, keys, cases)
    for check in checks:
        row = expected[check['metric'], check['case'] + '-CTRLNS']
        np.testing.assert_allclose([check['mean'], check['mean']-check['ci95_half'], check['mean']+check['ci95_half'], check['p']],
                                  [float(row[k]) for k in ('difference', 'ci95_low', 'ci95_high', 'p')], atol=1e-9, rtol=0)
    axes = list(fig.axes)
    n = len(cases)
    for i, key in enumerate(keys):
        maps_row = axes[i*(n+2):i*(n+2)+n]
        forest = axes[i*(n+2)+n]
        if maps_only:
            forest.remove()
            for j, ax in enumerate(maps_row):
                next(t for t in ax.texts if len(t.get_text()) == 1).set_text(chr(97+first_letter+i*n+j))
        elif all_cases:
            forest.clear()
            records = {case: expected[key, case + '-CTRLNS'] for case in all_cases}
            draw_forest(forest, records, all_cases, r.ROWS[key][1].strip('[]'), labels=False)
            forest.text(0, 1.025, chr(97+i*(n+1)+n), transform=forest.transAxes, fontsize=12.5, weight='bold', va='bottom')
            if i == 0:
                forest.set_title('EA land mean', fontsize=12, weight='bold', pad=8)
            forest.xaxis.set_major_locator(r.style.MaxNLocator(nbins=3))
            RECORDS.setdefault('main3_regional_records', []).extend([dict(records[case], case=case) for case in all_cases])
    if all_cases:
        handles = [Line2D([], [], marker='o', color=r.COLORS[c], lw=0, label=tw.LABELS[c]) for c in all_cases]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.54, -.015))
    save(fig, name, len(keys)*(len(cases)+(not maps_only)))


def model_figures():
    climate = r.load_module(MODEL / '03_climate_response/climate_response.py', 'climate_readonly_newlist')
    chemistry = r.load_module(MODEL / '02_chem_radiation/chem_radiation.py', 'chemistry_readonly_newlist')
    expected = {(row['metric'], row['contrast']): row for p in [MODEL / '03_climate_response/response_summary.csv',
                MODEL / '02_chem_radiation/chemistry_summary.csv', MODEL / '02_chem_radiation/radiation_summary.csv']
                for row in rows(p) if row['region'] == 'ea_land' and row['season'] == 'JJA'}
    cmaps, cref, _, _ = climate.load_climate_data()
    print('Read existing climate caches; no analysis outputs changed.', flush=True)
    checked_maps(cmaps, cref, ('tas', 'huss'), ('BCSO2', 'CO2'), expected, 'fig03_grims_tq', all_cases=('CO2', 'BCSO2', 'BC', 'SO2'))
    checked_maps(cmaps, cref, ('tas', 'huss'), ('BC', 'SO2'), expected, 'figS07_species_tq', maps_only=True)
    checked_maps(cmaps, cref, ('swnet', 'lwnet'), ('BCSO2', 'CO2'), expected, 'figS08_energy_radiative', maps_only=True)
    checked_maps(cmaps, cref, ('hfss', 'hfls'), ('BCSO2', 'CO2'), expected, 'figS08_energy_turbulent', maps_only=True, first_letter=4)
    regional_panels(expected, ('swnet', 'lwnet', 'hfss', 'hfls'), ('BCSO2', 'CO2'),
                    ('Net SW (downward +)', 'Net LW (downward +)', 'Sensible heat (upward +)', 'Latent heat (upward +)'), 'fig04_energy')
    _, chem_entries = chemistry.load_cache_entries('cache_index.json')
    _, grims_entries = chemistry.load_cache_entries('grims_cache_index.json', 'CREATED')
    chem, _, ref, _ = chemistry.load_maps(chem_entries, grims_entries, MODEL / '02_chem_radiation/absorption_radiation_jja.npz')
    print('Read existing chemistry/radiation caches.', flush=True)
    species = ('BC', 'SO2', 'BCSO2')
    for keys, name, only, offset in [
        (('loading_bc_mg_m2', 'loading_so2_mg_m2'), 'figS09_loadings', False, 0),
        (('aod550_bc', 'aod550_so4'), 'figS10_component_aod', False, 0),
        (('aod550_total', 'atmabs'), 'figS11_optics_maps', True, 0),
        (('irf_toa', 'irf_sfc'), 'figS11_irf_maps', True, 6)]:
        checked_maps(chem['JJA'], ref, keys, species, expected, name, maps_only=only, first_letter=offset)
    regional_panels(expected, ('aod550_total', 'atmabs', 'irf_toa', 'irf_sfc'), species,
                    ('Total AOD', 'Atmospheric SW absorption', 'TOA aerosol SW IRF', 'Surface aerosol SW IRF'), 'fig05_optics')


def wet_bulb():
    copy_asset(TW / 'era5_tw_diagnostic.pdf', 'figS14_era5_tw', 3)
    copy_asset(TW / 'tw_sensitivity.pdf', 'figS16_tw_sensitivity', 2)
    captured = {}
    tw.save = lambda fig, name: captured.update({name: fig})
    tw.grims()  # Reuses native-grid renderer; recomputes display extent only and checks saved EA results.
    fig = captured['grims_tw_diagnostic']
    for ax in list(fig.axes)[:-6]:
        ax.remove()
    maps = list(fig.axes)[:4]
    forest, cax = list(fig.axes)[4:]
    fig.set_size_inches(12.8, 6.6)
    positions = [( .06, .60, .255, .255), (.365, .60, .255, .255),
                 ( .06, .19, .255, .255), (.365, .19, .255, .255)]
    for index, (ax, pos, letter, case) in enumerate(zip(maps, positions, 'abde', tw.COLORS)):
        ax.set_position(pos)
        next(t for t in ax.texts if len(t.get_text()) == 1).set_text(letter)
        ax.set_title(r.LABELS[case], color=r.COLORS[case], fontsize=12, weight='bold', pad=8)
        ax.tick_params(labelleft=index in (0, 2))
    cax.set_position([.637, .20, .009, .64])
    forest.set_position([.82, .60, .17, .26])
    forest.clear()
    data = {row['contrast'].split('-')[0]: row for row in rows(TW/'grims_summary.csv') if row['mask']=='EA_land' and row['metric']=='tw'}
    draw_forest(forest, data, tuple(tw.COLORS), r'$\Delta T_w$ [°C]')
    forest.tick_params(labelsize=8)
    forest.set_title('c  GRIMs EA land', loc='left', fontsize=11, weight='bold')
    ax = fig.add_axes([.82, .105, .17, .365])
    data = [row for row in rows(TW/'ramip_summary.csv') if row['mask']=='EA_land' and row['basis']=='monthly_OLS' and row['metric']=='tw']
    for y, row in enumerate(data):
        artist = tw.point(ax, y, *[float(row[k])*10 for k in ('difference', 'ci95_low', 'ci95_high')], plt.get_cmap('Set1')(y), True)
        artist.lines[0].set_markeredgecolor('black')
        for bar in (*artist.lines[1], *artist.lines[2]):
            bar.set_color('gray')
        for cap in artist.lines[1]:
            cap.set_markeredgecolor('gray')
    mean, = [row for row in rows(TW/'ramip_mmm.csv') if row['mask']=='EA_land' and row['basis']=='monthly_OLS' and row['metric']=='tw']
    tw.point(ax, 10, *[float(mean[k])*10 for k in ('mean', 'ci95_low', 'ci95_high')], '#222222', False, 'D')
    tw.era_style.forest_base(ax, r'°C decade$^{-1}$')
    ax.set_yticks(list(range(9))+[10], [row['model'] for row in data]+['MMM'])
    ax.set_ylim(10.8, -.8)
    ax.tick_params(labelsize=7.5)
    ax.set_title('f  RAMIP EA land', loc='left', fontsize=11, weight='bold')
    save(fig, 'figS15_model_tw', 6)
    RECORDS['tw_display_checks'] = tw.CHECKS


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = protect()
    observations()
    model_figures()
    wet_bulb()
    assert all(sha(p) == h for p, h in protected.items()), 'Protected original asset changed'
    result = dict(status='PASS', panels=PANELS, protected_sha256=protected, **RECORDS,
                  output_sha256={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.suffix in ('.pdf', '.png')})
    (OUT/'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print('PASS: native fields, regional points and intervals checked; existing sources unchanged.', flush=True)


def compile_document():
    stem = REPO/'research_figure_list_2026-10-03_EN'
    for _ in range(2):
        run = subprocess.run(['pdflatex', '-recorder', '-interaction=nonstopmode', '-halt-on-error', stem.name+'.tex'],
                             cwd=REPO, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout[-6000:]
    assert not re.search(r'Overfull|undefined references|Rerun to get cross-references|destination with the same identifier', stem.with_suffix('.log').read_text())
    assets = set()
    for line in stem.with_suffix('.fls').read_text().splitlines():
        if line.startswith('INPUT '):
            path = (REPO/line[6:]).resolve()
            if path.is_relative_to(REPO/'figures') and path.suffix in ('.pdf', '.png'):
                assets.add(path)
    assert len(assets) == 23, f'Unexpected compiled figure-asset count: {len(assets)}'
    fonts = subprocess.run(['pdffonts', str(stem.with_suffix('.pdf'))], capture_output=True, text=True, check=True)
    assert not fonts.stderr, fonts.stderr
    assert all(line.split()[-5] == 'yes' for line in fonts.stdout.splitlines()[2:]), 'Unembedded font'
    info = subprocess.check_output(['pdfinfo', str(stem.with_suffix('.pdf'))], text=True)
    pages = int(re.search(r'Pages:\s+(\d+)', info)[1])
    assert pages == 29
    assets.update([stem.with_suffix('.tex'), stem.with_suffix('.pdf')])
    protect()
    (OUT/'document_validation.json').write_text(json.dumps(dict(status='PASS', pages=pages,
        all_fonts_embedded=True, font_warnings=[], source_assets=23,
        sha256={str(p): sha(p) for p in sorted(assets)}), indent=2)+'\n')
    print('PASS: 29-page PDF compiled twice; fonts valid; exact compiled inputs recorded.', flush=True)


if __name__ == '__main__':
    # Keep the established entry point on the latest approved document.
    from build_compact import main as compact_main, compile_document as compact_document
    parser = argparse.ArgumentParser()
    parser.add_argument('--document-only', action='store_true', help='Compile existing rendered assets and record dependencies')
    args = parser.parse_args()
    if not args.document_only:
        compact_main()
    compact_document()
