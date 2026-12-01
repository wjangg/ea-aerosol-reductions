"""Re-export the existing 20-year T/q results for the selected poster only."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/grims-poster-sst-mpl')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / 'ANALYSIS/research_reanalysis_20260921'
REPO = ROOT / '.worktrees/era5-moistening-20260929'
OUT = REPO / 'figures/kms_poster_sst_20261005'
sys.path.insert(0, str(MODEL / '05_slide_revision_20260922'))
import render_revision as r

CASES = ('CO2', 'BCSO2', 'BCSO2_SST', 'BC', 'SO2')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_figure(maps, reference):
    """Retain the approved native-grid style with room for the fifth map."""
    r.COLORS.update(BC='#1E90FF', CO2='#E69F00')
    lat, lon = reference['lat'], reference['lon']
    land = reference['land'].astype(bool)
    mask = r.style.grid_masks(lat, lon, land)['ea_land']
    weights = r.np.cos(r.np.deg2rad(lat))[:, None] * r.np.ones((1, len(lon)))
    lon2, lat2 = r.np.meshgrid(lon, lat)
    projection = r.ccrs.PlateCarree()
    figure = r.plt.figure(figsize=(18.8, 5.1))
    grid = figure.add_gridspec(2, 7, left=.077, right=.985, bottom=.14, top=.90,
                              hspace=.30, wspace=.08, width_ratios=[1]*5 + [.34, .82])
    records, layout = [], []
    # Native fonts are 12% larger, preserving the old print sizes at 840 mm width.
    scale = 1.12
    for row_index, key in enumerate(('tas', 'huss')):
        label, unit, cmap_name, levels, ticks, land_only = r.ROWS[key]
        assert land_only
        cmap = r.BUBR if cmap_name == 'BuBr' else r.plt.get_cmap(cmap_name)
        norm = r.style.BoundaryNorm(levels, cmap.N, extend='both')
        map_axes = []
        for column, case in enumerate(CASES):
            difference, pvalue = r.style.map_difference(maps[case][key], maps['CTRLNS'][key])
            axis = figure.add_subplot(grid[row_index, column], projection=projection)
            map_axes.append(axis)
            plotted = r.np.where(land, difference, r.np.nan)
            image = axis.pcolormesh(lon, lat, plotted, cmap=cmap, norm=norm,
                                    shading='auto', transform=projection, rasterized=True)
            r.np.testing.assert_array_equal(r.np.ma.filled(image.get_array(), r.np.nan).ravel(), plotted.ravel())
            significant = (pvalue < .05) & r.np.isfinite(plotted)
            dots = axis.scatter(lon2[significant], lat2[significant], s=1, color='black',
                                alpha=.45, linewidths=0, transform=projection, rasterized=True)
            r.np.testing.assert_array_equal(dots.get_offsets(),
                                            r.np.column_stack((lon2[significant], lat2[significant])))
            result = r.style.welch_result(
                [r.style.area_mean(field, weights, mask) for field in maps[case][key]],
                [r.style.area_mean(field, weights, mask) for field in maps['CTRLNS'][key]])
            records.append(dict(metric=key, case=case, rendered_cell_mismatches=0,
                                rendered_significance_mismatches=0, **result))
            axis.coastlines(linewidth=.55)
            axis.plot([95,133,133,95,95], [20,20,53,53,20], color='black', linewidth=.9,
                      transform=projection)
            axis.set_extent([60,168,10,63], crs=projection)
            axis.set_xticks([60,90,120,150], crs=projection)
            axis.set_yticks([20,40,60], crs=projection)
            axis.xaxis.set_major_formatter(r.style.LongitudeFormatter(zero_direction_label=True))
            axis.yaxis.set_major_formatter(r.style.LatitudeFormatter())
            axis.tick_params(labelsize=9*scale, length=2.5, labelbottom=row_index == 1, labelleft=column == 0)
            axis.text(0, 1.025, chr(97 + row_index*6 + column), transform=axis.transAxes,
                      fontsize=12.5*scale, fontweight='bold', va='bottom')
            if row_index == 0:
                axis.set_title(r.LABELS[case], color=r.COLORS[case], fontsize=12*scale,
                               fontweight='bold', pad=8)
        row_label = map_axes[0].text(-.23, .5, label, rotation=90, va='center', ha='center',
                                    transform=map_axes[0].transAxes, fontsize=13*scale, fontweight='bold')
        forest = figure.add_subplot(grid[row_index, 6])
        forest.axvline(0, color='#687487', linewidth=.9, zorder=1)
        endpoints = [0.]
        for y, record in enumerate(records[row_index*5:(row_index+1)*5]):
            mean, half, case = record['mean'], record['ci95_half'], record['case']
            endpoints.extend([mean-half, mean+half])
            artist = forest.errorbar(mean, y, xerr=half, fmt='o', color=r.COLORS[case],
                                     markerfacecolor=r.COLORS[case] if record['p'] < .05 else 'white',
                                     markeredgewidth=1.5, markersize=7, linewidth=1.7,
                                     capsize=3.5, capthick=1.3, zorder=3)
            r.np.testing.assert_allclose(artist.lines[0].get_xdata(orig=False), [mean], rtol=0, atol=0)
            r.np.testing.assert_allclose(artist.lines[2][0].get_segments()[0][:, 0],
                                         [mean-half, mean+half], rtol=0, atol=1e-12)
        lower, upper = min(endpoints), max(endpoints)
        pad = .14 * max(upper-lower, 1e-12)
        forest.set(xlim=(lower-pad, upper+pad), ylim=(4.55, -.55), yticks=[])
        bounds = forest.get_xlim()
        positions = r.style.MaxNLocator(nbins=4, steps=[1,2,2.5,5,10]).tick_values(*bounds)
        forest.set_xticks(positions[(positions >= bounds[0]) & (positions <= bounds[1])])
        forest.xaxis.set_major_formatter(r.style.FuncFormatter(lambda value, _: f'{value:g}'))
        forest.tick_params(axis='x', length=3, labelsize=10*scale, pad=4)
        forest.set_xlabel(unit.strip('[]'), fontsize=10*scale, labelpad=4)
        panel_letter = forest.text(0, 1.025, 'f' if row_index == 0 else 'l', transform=forest.transAxes,
                                    fontsize=12.5*scale, fontweight='bold', va='bottom')
        if row_index == 0:
            forest.set_title(r.style.FOREST_TITLE, fontsize=12.5*scale, fontweight='bold', pad=8)
        forest.spines[['left', 'right', 'top']].set_visible(False)
        forest.spines['bottom'].set_color('#748091')
        figure.canvas.draw()
        first, last = map_axes[0].get_position(), map_axes[-1].get_position()
        color_axis = figure.add_axes([last.x1+.008, first.y0, .010, first.height])
        bar = figure.colorbar(image, cax=color_axis, ticks=ticks, extend='both')
        bar.ax.tick_params(labelsize=9*scale, length=2.5)
        bar.ax.set_title(unit, fontsize=8.5*scale, pad=5)
        position = forest.get_position()
        forest.set_position([position.x0, first.y0, position.width, first.height])
        layout.append((color_axis, forest, panel_letter, map_axes[0], row_label))
    figure.canvas.draw()
    engine = figure.canvas.get_renderer()
    for color_axis, forest, letter, first_map, row_label in layout:
        right = max(t.get_window_extent(engine).x1 for t in color_axis.get_yticklabels() if t.get_visible())
        assert right + 5 < forest.get_window_extent(engine).x0, 'Colorbar labels overlap mean panel'
        assert not (forest.title.get_text() and letter.get_window_extent(engine).overlaps(forest.title.get_window_extent(engine)))
        assert not any(row_label.get_window_extent(engine).overlaps(t.get_window_extent(engine))
                       for t in first_map.get_yticklabels() if t.get_visible())
    return figure, records


def main():
    summary = MODEL / '03_climate_response/response_summary.csv'
    index_path = MODEL / '01_data_qc/grims_cache_index.json'
    inputs = [summary, index_path, MODEL / '01_data_qc/source_registry.json',
              Path(r.__file__), MODEL / '03_climate_response/climate_response.py',
              REPO / 'figures/kms_poster_20261001/grims_temperature_humidity.pdf']
    protected = {str(p): sha(p) for p in inputs}
    entries = json.loads(index_path.read_text())['entries']
    cache_stats = {row['path']: (Path(row['path']).stat().st_size, Path(row['path']).stat().st_mtime_ns)
                   for row in entries}
    assert {(row['experiment'], row['year']) for row in entries} == {
        (case, year) for case in ('CTRLNS', *CASES) for year in range(2015, 2035)}
    climate = r.load_module(MODEL / '03_climate_response/climate_response.py', 'poster_climate_readonly')
    maps, reference, _, _ = climate.load_climate_data()
    print('Read the six existing 2015–2034 climate caches.', flush=True)
    with summary.open() as stream:
        expected = {(row['metric'], row['contrast']): row for row in csv.DictReader(stream)
                    if row['region'] == 'ea_land' and row['season'] == 'JJA'}
    figure, records = build_figure(maps, reference)
    for row in records:
        target = expected[row['metric'], row['case'] + '-CTRLNS']
        assert int(target['n_case']) == int(target['n_reference']) == 20
        r.np.testing.assert_allclose(
            [row['mean'], row['mean'] - row['ci95_half'], row['mean'] + row['ci95_half'], row['p']],
            [float(target[key]) for key in ('difference', 'ci95_low', 'ci95_high', 'p')],
            atol=1e-9, rtol=0)
    OUT.mkdir(parents=True, exist_ok=True)
    preview = HERE / 'previews'
    preview.mkdir(exist_ok=True)
    pdf = OUT / 'grims_temperature_humidity.pdf'
    figure.savefig(pdf, dpi=260, bbox_inches='tight', pad_inches=.05)
    figure.savefig(preview / 'grims_temperature_humidity.png', dpi=150, bbox_inches='tight', pad_inches=.05)
    r.plt.close(figure)
    assert protected == {path: sha(Path(path)) for path in protected}
    assert cache_stats == {path: (Path(path).stat().st_size, Path(path).stat().st_mtime_ns)
                           for path in cache_stats}
    record = dict(status='PASS', years=[2015, 2034], samples_per_case=20, cases=list(CASES),
                  contrast='each experiment minus CTRLNS (displayed as CTL)',
                  figures=dict(grims_temperature_humidity=records),
                  scales={key: dict(levels=r.ROWS[key][3].tolist(), ticks=r.ROWS[key][4].tolist(),
                                    land_only=r.ROWS[key][5]) for key in ('tas', 'huss')},
                  source_sha256=protected, existing_cache_count=len(cache_stats),
                  existing_cache_metadata_unchanged=True, original_figure_unchanged=True,
                  outputs={pdf.name: sha(pdf)})
    (OUT / 'validation.json').write_text(json.dumps(record, indent=2) + '\n')
    print('PASS: all 10 map/mean comparisons match the saved 20-year CTL contrasts.', flush=True)


if __name__ == '__main__':
    main()
