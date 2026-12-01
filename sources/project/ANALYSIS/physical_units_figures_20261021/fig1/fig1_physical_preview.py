#!/usr/bin/env python
"""Preview only: recompute Fig. 1a,b physical monthly-anomaly OLS trends.

physical monthly anomalies; calendar-month climatology removed, no variance normalization
All output stays beside this script; historical inputs are read only.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import xarray as xr


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'ANALYSIS/part1_compound'
RAW = Path('/geodata3/ginseng15/compound/jja')
BASELINE = ROOT / '.worktrees/era5-moistening-20260929/figures/research_figure_list_20261003/compact/fig01_observed.png'
PERIODS = ((1999, 2011), (2011, 2023))


def physical_beta(da, variable, period):
    """Keep existing monthly-anomaly/fractional-time OLS, omit only sigma division."""
    da = da.transpose('year', 'month', 'latitude', 'longitude').sortby('year').sortby('month')
    if not (np.array_equal(da.year.values, np.arange(1980, 2024)) and
            np.array_equal(da.month.values, [6, 7, 8])):
        raise ValueError('Require complete, unique 1980–2023 years and June/July/August')
    if variable not in ('t2m', 'q2m'):
        raise ValueError('Only t2m and q2m have defined physical conversions')
    values = da.values.astype(np.float64)
    anomaly = values - np.nanmean(values, axis=0, keepdims=True)
    years = da.year.values
    time = (years[:, None] + (da.month.values[None, :] - 6) / 12.).ravel()
    keep = (time >= period[0]) & (time < period[1] + 1)
    if keep.sum() != 39:
        raise ValueError('Each approved trend window must contain 39 months')
    selected = anomaly.reshape((-1,) + anomaly.shape[2:])[keep]
    dt = time[keep] - time[keep].mean()
    beta = np.einsum('t,tij->ij', dt, selected - selected.mean(axis=0)) / np.dot(dt, dt)
    return beta * (10. if variable == 't2m' else 10000.), int(keep.sum())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def replace_map_rgb(axis, rgb, lat, lon, projection):
    # Cartopy stores a warped map-domain image, so set_data(global_rgb) misregisters it.
    axis.images[0].remove()
    axis.imshow(rgb, extent=(float(lon.min()), float(lon.max()),
                             float(lat.min()), float(lat.max())),
                origin='upper', transform=projection, interpolation='nearest')


def main():
    sys.path.insert(0, str(SOURCE))
    original = importlib.import_module('fig_part1_compound_4panel')
    import matplotlib.pyplot as plt
    from PIL import Image

    paths = [SOURCE / 'fig_part1_compound_4panel.py', SOURCE / 'fig_bivariate_trend_p1.py',
             SOURCE / 'fig4panel_data.npz', SOURCE / 'fig_part1_compound_4panel.png', BASELINE,
             Path('/home/ginseng15/task2/script-01/compound/analysis/archive/step_C_anomaly_sigma.py'),
             RAW / 't2m_jja_monthly_1980-2023.nc', RAW / 'q2m_jja_monthly_1980-2023.nc']
    before = {str(p): sha256(p) for p in paths}
    with np.load(original.CACHE) as cached:
        data = {k: cached[k] for k in cached.files}
    lat, lon = data['blat'], data['blon']
    ilat = np.flatnonzero((lat >= 10) & (lat <= 63))
    ilon = np.flatnonzero((lon >= 60) & (lon <= 168))
    physical = {}
    sources = {}
    for variable, keys, expected_units in [('t2m', ['bt1', 'bt2'], 'K'),
                                            ('q2m', ['bm1', 'bm2'], 'kg kg-1')]:
        path = RAW / f'{variable}_jja_monthly_1980-2023.nc'
        with xr.open_dataset(path) as ds:
            if ds[variable].attrs.get('units') != expected_units:
                raise ValueError(f'Unexpected units for {variable}')
            window = ds[variable].sel(latitude=lat[ilat], longitude=lon[ilon]).load()
            sources[variable] = {'path': str(path), 'sha256': before[str(path)],
                'input_units': expected_units, 'attributes': dict(ds[variable].attrs),
                'full_shape': list(ds[variable].shape), 'read_shape': list(window.shape),
                'year': window.year.values.tolist(), 'month': window.month.values.tolist(),
                'latitude': window.latitude.values.tolist(), 'longitude': window.longitude.values.tolist()}
        for period, key in zip(PERIODS, keys):
            beta, count = physical_beta(window, variable, period)
            target = np.full(data[key].shape, np.nan)
            target[np.ix_(ilat, ilon)] = beta
            target[~np.isfinite(data[key])] = np.nan
            physical[key] = target
            sources[variable][key] = {'period': list(period), 'n_months': count,
                'unit': 'K decade-1' if variable == 't2m' else 'g kg-1 decade-1',
                'absolute_percentiles_50_90_95_99_100': np.percentile(np.abs(target[np.isfinite(target)]), [50,90,95,99,100]).tolist()}
            print(key, sources[variable][key])

    np.savez_compressed(OUT / 'fig01_physical_trends.npz', **physical,
                        latitude=lat, longitude=lon, periods=PERIODS,
                        t_units='K decade-1', q_units='g kg-1 decade-1')
    shutil.copy2(BASELINE, OUT / 'fig01_normalized_original.png')
    figure = original.make_figure(data)
    # The historical compact PNG has the EA box only on a; the live maker adds b/e.
    figure.axes[1].lines[0].remove()
    figure.axes[4].lines[0].remove()
    figure.set_dpi(original.DPI)
    figure.canvas.draw()
    normal_pixels = np.asarray(figure.canvas.buffer_rgba()).copy()
    fixed_bbox = figure.get_tightbbox(figure.canvas.get_renderer()).padded(.1)
    figure.savefig(OUT / 'fig01_normalized_regenerated.png', dpi=original.DPI, bbox_inches=fixed_bbox)
    with Image.open(BASELINE) as historical, Image.open(OUT / 'fig01_normalized_regenerated.png') as regenerated:
        assert np.array_equal(np.asarray(historical), np.asarray(regenerated)), 'Historical normalized styling changed'

    # Both periods share each variable's physical scale; colours retain Stevens2D.
    tmax, qmax = 1.5, 1.5
    clipping = {key: float(np.mean(np.abs(grid[np.isfinite(grid)]) >
                                   (tmax if key.startswith('bt') else qmax)))
                for key, grid in physical.items()}
    for axis, tk, qk in [(figure.axes[0], 'bt1', 'bm1'), (figure.axes[1], 'bt2', 'bm2')]:
        rgb = original.biv.bivariate_rgb(physical[tk] / tmax, physical[qk] / qmax, 1.)
        replace_map_rgb(axis, rgb, lat, lon, original.PR)
    legend = figure.axes[0].child_axes[0]
    legend.clear()
    n = 120
    xx, yy = np.meshgrid(np.linspace(-tmax, tmax, n), np.linspace(-qmax, qmax, n))
    legend.imshow(original.biv.bivariate_rgb(xx/tmax, yy/qmax, 1.), origin='lower',
                  extent=(-tmax,tmax,-qmax,qmax), aspect='auto')
    for edge in original.biv._band_edges_from(original.biv.N_LEVELS, original.biv.BAND_EDGES):
        if edge:
            for sign in [-1, 1]:
                legend.axvline(sign*edge*tmax, color='k', lw=.3, alpha=.5)
                legend.axhline(sign*edge*qmax, color='k', lw=.3, alpha=.5)
    legend.axvline(0, color='k', lw=.5)
    legend.axhline(0, color='k', lw=.5)
    legend.set_xticks([-tmax,0,tmax])
    legend.set_yticks([-qmax,0,qmax])
    legend.set_xlabel(r'$\beta_{T2m}$ [K decade$^{-1}$]', fontsize=6, labelpad=2)
    legend.set_ylabel(r'$\beta_{q2m}$ [g kg$^{-1}$ decade$^{-1}$]', fontsize=6, labelpad=1)
    legend.tick_params(labelsize=6,pad=1,length=2)
    for x,y,label in [(+.5,+.5,'Hot\nHumid'),(-.5,+.5,'Cool\nHumid'),
                      (-.5,-.5,'Cool\nDry'),(+.5,-.5,'Hot\nDry')]:
        legend.text(x*tmax,y*qmax,label,ha='center',va='center',fontsize=6.5,fontweight='bold')
    for spine in legend.spines.values():
        spine.set_linewidth(.8)
    legend.set_zorder(5)
    legend.patch.set_facecolor('white')
    legend.patch.set_alpha(.95)

    figure.canvas.draw()
    physical_pixels = np.asarray(figure.canvas.buffer_rgba()).copy()
    lower_start = normal_pixels.shape[0] // 2
    assert np.array_equal(normal_pixels[lower_start:], physical_pixels[lower_start:]), 'Panels c/d/e changed'
    png_path = OUT / 'fig01_physical_preview.png'
    figure.savefig(png_path,dpi=original.DPI,bbox_inches=fixed_bbox)
    figure.savefig(OUT / 'fig01_physical_preview.pdf',dpi=original.DPI,bbox_inches=fixed_bbox)
    plt.close(figure)
    with Image.open(OUT / 'fig01_normalized_regenerated.png') as nimage, Image.open(png_path) as pimage:
        narr, parr = np.asarray(nimage), np.asarray(pimage)
        assert narr.shape == parr.shape
        # Frozen framing keeps the complete lower row exactly equal in exported PNGs.
        assert np.array_equal(narr[narr.shape[0]//2:], parr[parr.shape[0]//2:])
        exported_lower_hash = hashlib.sha256(parr[parr.shape[0]//2:].tobytes()).hexdigest()
    after = {str(p): sha256(p) for p in paths}
    assert before == after, 'A protected historical input changed'
    report = {'method': 'physical monthly anomalies; calendar-month climatology removed, no variance normalization',
        'climatology': '1980–2023 mean for each calendar month June/July/August, at each grid point',
        'ols': 'sum((t-mean(t))*(anomaly-mean(anomaly)))/sum((t-mean(t))**2)',
        'time': 'year + (month-6)/12; unchanged from normalized map method',
        'conversions': {'t2m': 'K/year * 10', 'q2m': 'kg/kg/year * 1000 * 10'},
        'note': 'The fractional-time OLS denominator is retained; this is not annual-JJA OLS or fixed-month-effects regression.',
        'shared_2011': True, 'display_domain': [60,168,10,63],
        'global_arrays': 'Values outside the read/display window are NaN; original grid/land mask is retained inside.',
        'scales': {'temperature_limits_K_per_decade': [-tmax,tmax], 'humidity_limits_g_per_kg_per_decade': [-qmax,qmax],
                   'both_panels_share_scales': True, 'colour_scheme': 'Original Stevens2D, 5 per-axis magnitude bands',
                   'colour_saturated_fraction_of_finite_display_land_cells': clipping,
                   'saved_trends_are_unclipped': True},
        'sources': sources, 'protected_sha256_before': before, 'protected_sha256_after': after,
        'verification': {'protected_inputs_unchanged': before==after,
            'c_d_e_native_canvas_lower_half_pixel_identical': True,
            'c_d_e_exported_png_lower_half_pixel_identical': True,
            'historical_normalized_baseline_reproduced_pixel_identically': True,
            'historical_c_d_e_exported_png_lower_half_pixel_identical': True,
            'exported_lower_half_sha256': exported_lower_hash,
            'hot_humid_plus_1sigma_definition_unchanged': True,
            'normalized_source_copied_without_change': sha256(OUT/'fig01_normalized_original.png')==before[str(BASELINE)]}}
    (OUT/'fig01_provenance.json').write_text(json.dumps(report,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+'\n')
    print('Written', png_path)
    print('Protected inputs and lower-row pixels unchanged.')


if __name__ == '__main__':
    main()
