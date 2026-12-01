"""Direct JJA evaporation diagnostics alongside the validated manuscript fields."""
import csv
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / 'research_reanalysis_20260921'
QC = MODEL / '01_data_qc'
spec = importlib.util.spec_from_file_location('climate', MODEL / '03_climate_response/climate_response.py')
climate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(climate)
CONTRASTS = dict(climate.RESPONSES, **{'BCSO2_SST-BCSO2': ('BCSO2_SST', 'BCSO2')})
REGIONS = ('ea_land', 'ea_ocean', 'ea_all')
METRICS = ('huss', 'evpr', 'hfls')


def read_evpr(path, year, month, grid):
    with Dataset(path) as ds:
        time = np.asarray(ds['time'][:])
        match = re.fullmatch(r'months since (\d{4})-(\d{1,2})(?:-1)?', ds['time'].units)
        if (match is None or time.size != 1 or not np.isfinite(time[0])
                or not float(time[0]).is_integer()):
            raise ValueError(f'Unsupported time axis in {path}')
        if int(match[1]) * 12 + int(match[2]) - 1 + int(time[0]) != year * 12 + month - 1:
            raise ValueError(f'Wrong month in {path}')
        np.testing.assert_allclose(ds['lat'][:], grid['lat'], rtol=0, atol=2e-6)
        np.testing.assert_array_equal(ds['lon'][:], grid['lon'])
        var = ds['evpr']
        if var.units != 'kg m-2 s-1' or var.shape != (1, len(grid['lat']), len(grid['lon'])):
            raise ValueError(f'Wrong evaporation units or dimensions in {path}')
        raw = var[0]
        if np.ma.getmaskarray(raw).any():
            raise ValueError(f'Missing evaporation values in {path}')
        values = np.asarray(raw, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite evaporation in {path}')
        return values


def jja_evaporation(monthly):
    values = np.asarray(monthly, dtype=float)
    if values.ndim != 3 or values.shape[0] != 3 or not np.isfinite(values).all():
        raise ValueError('Exactly three complete monthly fields are required')
    # One kg m-2 of liquid-water equivalent is one mm. Keep negative net fluxes.
    return values.mean(axis=0) * 86400.


def file_stat(path):
    stat = Path(path).stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def load_evaporation(maps, grid):
    index = json.loads((QC / 'grims_cache_index.json').read_text())['entries']
    sources, caches = [], []
    for case in climate.EXPERIMENTS:
        years = []
        for year in climate.YEARS:
            entry, = [v for v in index if (v['experiment'], v['year']) == (case, year)]
            path = Path(entry['path'])
            caches.append({'path': str(path), **file_stat(path)})
            with np.load(path, allow_pickle=False) as cache:
                metadata = json.loads(str(cache['metadata_json']))
                monthly = []
                for month in climate.JJA:
                    source, = [v for v in metadata['sources']
                               if Path(v['path']).name == f'grims.{year}{month:02d}.monthly.nc']
                    before = file_stat(source['path'])
                    assert before == {key: source[key] for key in before}, source['path']
                    values = read_evpr(source['path'], year, month, grid)
                    # Confirm each selected raw file is the source of the existing climate cache.
                    with Dataset(source['path']) as ds:
                        for key in ('huss', 'hfls'):
                            np.testing.assert_array_equal(ds[key][0], cache[key][month - 1])
                    assert before == file_stat(source['path']), source['path']
                    monthly.append(values)
                    sources.append(dict(experiment=case, run_id=metadata['run_id'], year=year,
                                        month=month, path=source['path'], **before,
                                        minimum_kg_m2_s=float(values.min()), maximum_kg_m2_s=float(values.max()),
                                        negative_cells=int((values < 0).sum())))
                years.append(jja_evaporation(monthly))
        maps[case]['evpr'] = np.stack(years)
        print(f'{case}: 60 JJA monthly files validated and aggregated.', flush=True)
    assert len(sources) == 360 and len({v['path'] for v in sources}) == 360
    return sources, caches


def summarize(maps, grid, masks):
    weights = np.broadcast_to(np.cos(np.deg2rad(grid['lat']))[:, None], masks['ea_land'].shape)
    series = {(case, key, region): np.array([climate.area_mean(field, weights, masks[region])
              for field in maps[case][key]]) for case in climate.EXPERIMENTS
              for key in METRICS for region in REGIONS}
    climate.METRICS['evpr'] = ('surface evaporation', 'mm day-1')
    rows = [climate.make_summary_row(key, region, contrast, case, control,
            series[case, key, region], series[control, key, region])
            for contrast, (case, control) in CONTRASTS.items() for key in METRICS for region in REGIONS]
    expected = {}
    for filename in ('response_summary.csv', 'direct_contrasts.csv'):
        with (MODEL / '03_climate_response' / filename).open() as stream:
            for row in csv.DictReader(stream):
                expected[row['contrast'], row['metric'], row['region']] = row
    for row in rows:
        if row['metric'] != 'evpr':
            old = expected[row['contrast'], row['metric'], row['region']]
            keys = ('difference', 'ci95_low', 'ci95_high', 'p')
            np.testing.assert_allclose([row[k] for k in keys], [float(old[k]) for k in keys], atol=1e-9, rtol=0)
    climate.write_csv(HERE / 'response_summary.csv', rows)
    climate.write_csv(HERE / 'annual_region_series.csv', [
        dict(experiment=case, metric=key, region=region, year=year, value=float(value))
        for (case, key, region), values in series.items() for year, value in zip(climate.YEARS, values)])
    comparison = []
    for case in climate.EXPERIMENTS:
        for region in REGIONS:
            evap = series[case, 'evpr', region]
            lh = series[case, 'hfls', region]
            residual = lh - evap * 2.5e6 / 86400.
            comparison.append(dict(experiment=case, region=region, evpr_mm_day=float(evap.mean()),
                                   hfls_W_m2=float(lh.mean()), assumed_Lv_J_kg=2.5e6,
                                   mean_hfls_minus_LvE_W_m2=float(residual.mean()),
                                   annual_correlation=float(np.corrcoef(evap, lh)[0, 1])))
    climate.write_csv(HERE / 'evpr_hfls_check.csv', comparison)
    return rows


def draw_comparison(grid, response_maps, contrasts, filename):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/grims-evpr-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    import cartopy.crs as ccrs
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

    projection = ccrs.PlateCarree()
    lon2, lat2 = np.meshgrid(grid['lon'], grid['lat'])
    fig = plt.figure(figsize=(12.6, 6.6))
    gs = fig.add_gridspec(2, 3, left=.075, right=.99, bottom=.17, top=.91, hspace=.32, wspace=.10)
    rendered = []
    for row, (key, unit) in enumerate((('huss', r'g kg$^{-1}$'), ('evpr', r'mm day$^{-1}$'))):
        levels = np.linspace(-.4, .4, 17)
        cmap = plt.get_cmap('BrBG')
        norm = BoundaryNorm(levels, cmap.N, extend='both')
        axes = []
        for col, (contrast, title) in enumerate(contrasts):
            difference, p = response_maps[contrast, key]
            ax = fig.add_subplot(gs[row, col], projection=projection)
            axes.append(ax)
            image = ax.pcolormesh(grid['lon'], grid['lat'], difference, cmap=cmap, norm=norm,
                                  shading='auto', rasterized=True, transform=projection)
            np.testing.assert_array_equal(np.asarray(image.get_array()).ravel(), difference.ravel())
            significant = (p < .05) & (lon2 >= 60) & (lon2 <= 168) & (lat2 >= 10) & (lat2 <= 63)
            dots = ax.scatter(lon2[significant], lat2[significant], s=1.1, c='black', alpha=.55,
                              linewidths=0, transform=projection, rasterized=True)
            np.testing.assert_array_equal(dots.get_offsets(), np.column_stack((lon2[significant], lat2[significant])))
            ax.coastlines(linewidth=.6)
            ax.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color='black', lw=.8, transform=projection)
            ax.set_extent([60, 168, 10, 63], crs=projection)
            ax.set_xticks([60, 90, 120, 150], crs=projection)
            ax.set_yticks([20, 40, 60], crs=projection)
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            ax.tick_params(labelsize=10, labelleft=col == 0, length=3)
            ax.text(-.01, 1.025, chr(97 + 3*row + col), fontsize=13, weight='bold', transform=ax.transAxes)
            if row == 0:
                ax.set_title(title, fontsize=12, weight='bold', pad=9)
            if col == 0:
                ax.text(-.16, .5, r'$\Delta q_{2m}$' if key == 'huss' else r'$\Delta E$',
                        fontsize=14, rotation=90, va='center', ha='center', transform=ax.transAxes)
            rendered.append(dict(figure=filename, contrast=contrast, metric=key, cell_mismatches=0,
                                 stipple_mismatches=0, land_and_ocean=True))
        fig.canvas.draw()
        first, last = axes[0].get_position(), axes[-1].get_position()
        cax = fig.add_axes([first.x0+.14, first.y0-.075, last.x1-first.x0-.28, .018])
        cb = fig.colorbar(image, cax=cax, orientation='horizontal', ticks=[-.4, -.2, 0, .2, .4], extend='both')
        cb.set_label(unit, fontsize=11, labelpad=1)
        cb.ax.tick_params(labelsize=10, length=2)
    fig.text(.5, .025, 'JJA 2015-2034 | Native grid | Dots indicate unadjusted Welch p < 0.05',
             ha='center', fontsize=10)
    for extension, dpi in (('pdf', 260), ('png', 160)):
        fig.savefig(HERE / f'{filename}.{extension}', dpi=dpi, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    return rendered


def main():
    protected_paths = [QC / 'grims_cache_index.json', QC / 'source_registry.json',
                       MODEL / '03_climate_response/climate_response.py',
                       MODEL / '03_climate_response/response_summary.csv',
                       MODEL / '03_climate_response/direct_contrasts.csv']
    protected = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_paths}
    maps, grid, masks, registry = climate.load_climate_data()
    print('Validated manuscript climate fields loaded.', flush=True)
    sources, caches = load_evaporation(maps, grid)
    rows = summarize(maps, grid, masks)
    metadata = dict(period='2015-2034', season='JJA', monthly_weighting='equal', years_weighting='equal',
                    input_unit='kg m-2 s-1', output_unit='mm day-1', conversion_factor=86400,
                    positive_direction='upward', negative_values='retained',
                    ea_bounds=[95, 133, 20, 53], ea_land_cells=int(masks['ea_land'].sum()),
                    regional_weighting='cos(latitude)', source_registry=registry)
    np.savez_compressed(HERE / 'evpr_jja.npz', lat=grid['lat'], lon=grid['lon'], land=grid['land'],
                        years=np.array(climate.YEARS), metadata_json=json.dumps(metadata),
                        **{case: maps[case]['evpr'] for case in climate.EXPERIMENTS})
    response_maps = {(name, key): climate.map_difference(maps[case][key], maps[control][key])
                     for name, (case, control) in CONTRASTS.items() for key in METRICS}
    with Dataset(HERE / 'response_maps.nc', 'w') as ds:
        for name, values in [('lat', grid['lat']), ('lon', grid['lon'])]:
            ds.createDimension(name, len(values))
            ds.createVariable(name, 'f8', (name,))[:] = values
        ds['lat'].units, ds['lon'].units = 'degrees_north', 'degrees_east'
        ds.description = json.dumps(metadata)
        for (contrast, key), (difference, p) in response_maps.items():
            name = contrast.replace('-', '_minus_') + '_' + key
            var = ds.createVariable(name, 'f8', ('lat', 'lon'), zlib=True)
            var[:] = difference
            var.units = climate.METRICS[key][1]
            var.contrast = contrast
            var.provenance_scope = climate.provenance_scope(*CONTRASTS[contrast])
            ds.createVariable(name+'_p', 'f8', ('lat', 'lon'), zlib=True)[:] = p
    rendered = draw_comparison(grid, response_maps, [
        ('BCSO2-CTRLNS', r'BC+SO$_2$ - CTL'), ('BC-CTRLNS', 'BC - CTL'),
        ('SO2-CTRLNS', r'SO$_2$ - CTL')], 'species_q_evaporation')
    rendered += draw_comparison(grid, response_maps, [
        ('BCSO2-CTRLNS', r'BC+SO$_2$ - CTL'), ('BCSO2_SST-CTRLNS', r'BC+SO$_2$+$\Delta$SST - CTL'),
        ('BCSO2_SST-BCSO2', r'SST addition')], 'sst_q_evaporation')
    assert protected == {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in protected}
    for entry in sources + caches:
        assert file_stat(entry['path']) == {key: entry[key] for key in ('bytes', 'mtime_ns')}
    (HERE / 'source_manifest.json').write_text(json.dumps(dict(metadata=metadata, sources=sources, caches=caches), indent=2)+'\n')
    report = dict(status='PASS', raw_months=len(sources), experiment_years=len(caches),
                  prior_huss_hfls_statistics_match=True, prior_inputs_unchanged=True,
                  raw_huss_hfls_match_prior_caches=True, summary_rows=len(rows),
                  regional_subdivisions_added=False, rendered_checks=rendered,
                  source_sha256=protected, method=metadata,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE / 'validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print('PASS. Direct evaporation, comparison maps, and matching climate summaries saved.', flush=True)
    for row in rows:
        if row['region'] == 'ea_land' and row['metric'] == 'evpr':
            print(row['contrast'], row['difference'], row['ci95_low'], row['ci95_high'], row['p'])


if __name__ == '__main__':
    main()
