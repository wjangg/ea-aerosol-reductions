"""Correct EA averaging bands; reuse existing readers, masks, fits and plot style.

Only this geographic revision is computed. Completed process/transport analyses
and the original dirty Overleaf worktree remain read-only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent
OLD = BASE/'era5_vertical_sections_20260928'
sys.path.insert(0, str(OLD))
from sections import band_average, fixed_valid


def ea_sections(q, valid, lat, lon, lsm):
    lat, lon = np.asarray(lat), np.asarray(lon)
    for coord, edges in ((lat, (20, 53)), (lon, (95, 133))):
        for edge in edges:
            if np.count_nonzero(coord == edge) != 1:
                raise ValueError(f'Missing exact EA boundary {edge}')
    groups = {}
    for axis in ('EW', 'NS'):
        iy = np.flatnonzero((lat >= 20) & (lat <= 53))
        ix = np.flatnonzero((lon >= 95) & (lon <= (145 if axis == 'EW' else 133)))
        if axis == 'NS':
            iy = iy[np.argsort(lat[iy])]
        values = band_average(q[:, :, iy][:, :, :, ix], valid[:, iy][:, :, ix],
                              lat[iy], lsm[iy][:, ix], axis)
        groups[axis] = dict(zip(('q_annual', 'coverage', 'land_fraction_valid', 'surface_land_fraction'), values))
        groups[axis]['x'] = lon[ix] if axis == 'EW' else lat[iy]
    return groups


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def protection():
    repo = ROOT/'latex_ppt'
    state = {key: hashlib.sha256(subprocess.check_output(['git', '-C', str(repo), *args])).hexdigest()
             for key, args in [('head', ['rev-parse', 'HEAD']), ('status', ['status', '--porcelain=v1']),
                               ('diff', ['diff', '--binary']), ('staged', ['diff', '--cached', '--binary'])]}
    paths = [OLD/'annual_q.nc', OLD/'sections.nc', OLD/'sections.py', OLD/'run_sections.py',
             BASE/'era5_humidity_followup_20260910/era5_monthly_subset.nc',
             BASE/'era5_moistening_process_20260928/analysis_core.py',
             BASE/'era5_moistening_presentation_20260929/render.py',
             BASE/'era5_moisture_transport_20260930/analysis_fields.nc',
             BASE/'era5_moisture_transport_20260930/regional_statistics.csv',
             BASE/'era5_moisture_transport_20260930/boundary_statistics.csv']
    raw = [Path('/geodata3/ERA5/monthly/specific-humidity')/f'{y}.nc' for y in range(1999, 2024)]
    return dict(original_worktree=state, inputs={str(p): sha(p) for p in paths},
                raw={str(p): dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in raw})


def calculate():
    from netCDF4 import Dataset
    from run_sections import (SUBSET, RAW, YEARS, LEVELS, floats, read_raw_q,
                              coords, put, section_statistics)
    baseline = HERE/'protected_inputs.json'
    state = protection()
    if baseline.exists():
        assert json.loads(baseline.read_text()) == state, 'Protected inputs changed'
    else:
        baseline.write_text(json.dumps(state, indent=2)+'\n')
    target = HERE/'ea_sections.nc'
    if target.exists():
        print('Completed EA section cache reused; no recalculation', flush=True)
        return
    with Dataset(SUBSET) as d, Dataset(OLD/'annual_q.nc') as previous:
        lat0, lon0 = floats(d['lat'][:]), floats(d['lon'][:])
        iy = np.flatnonzero((lat0 >= 20) & (lat0 <= 53))
        ix = np.flatnonzero((lon0 >= 95) & (lon0 <= 145))
        sy, sx = slice(iy[0], iy[-1]+1), slice(ix[0], ix[-1]+1)
        lat, lon, lsm = lat0[iy], lon0[ix], floats(d['lsm'][sy, sx])
        annual = np.empty((len(YEARS), len(LEVELS), len(lat), len(lon)))
        valid = np.ones(annual.shape[1:], bool)
        error = 0.
        for i, year in enumerate(YEARS):
            q = read_raw_q(RAW/f'{year}.nc', int(year), lat, lon)
            valid &= fixed_valid(q[None], floats(d['sp'][i, :, sy, sx])[None], LEVELS)
            annual[i] = q.mean(0)*1000
            for j, level in enumerate(LEVELS):
                if level in (925, 850):
                    np.testing.assert_allclose(q[:, j], floats(d[f'q{level}'][i, :, sy, sx]), rtol=1e-6, atol=1e-9)
            # Read-only overlap check against the completed old multi-level cache.
            old_lat, old_lon = floats(previous['lat'][:]), floats(previous['lon'][:])
            oy = np.flatnonzero((old_lat >= 20) & (old_lat <= 50))
            ny = np.flatnonzero((lat >= 20) & (lat <= 50))
            nx = np.flatnonzero(lon >= 100)
            original = floats(previous['q'][i, :, oy, :])
            current = annual[i][:, ny][:, :, nx]
            np.testing.assert_array_equal(current, original)
            error = max(error, float(np.max(np.abs(current-original))))
            print(f'{year}: expanded EA band; overlap matches old q cache', flush=True)
    groups = ea_sections(annual, valid, lat, lon, lsm)
    with Dataset(HERE/'ea_sections.nc.partial', 'w') as out:
        out.complete = 0
        out.description = 'EW: 20-53N, 95-145E context; NS: 95-133E, 20-53N. Both land and water.'
        out.fixed_mask = 'Each pressure/location: finite q and sp >= pressure in all 75 JJA months.'
        out.old_cache_max_difference = error
        coords(out, dict(year=YEARS, level=LEVELS, lat=lat, lon=lon))
        put(out, 'q_annual', annual, ('year', 'level', 'lat', 'lon'), 'g/kg')
        put(out, 'valid', valid, ('level', 'lat', 'lon'))
        put(out, 'lsm', lsm, ('lat', 'lon'))
        for axis, data in groups.items():
            g = out.createGroup(axis)
            coords(g, dict(year=YEARS, level=LEVELS, x=data['x']))
            for name in ('q_annual', 'coverage', 'land_fraction_valid', 'surface_land_fraction'):
                dims = ('year', 'level', 'x') if name == 'q_annual' else (('x',) if name == 'surface_land_fraction' else ('level', 'x'))
                put(g, name, data[name], dims, 'g/kg' if name == 'q_annual' else '1')
            for name, value in section_statistics(data['q_annual']).items():
                unit = '1' if name.endswith('_p') else ('g/kg/year' if name.startswith('trend') else 'g/kg')
                put(g, name, value, ('level', 'x'), unit)
        out.complete = 1
    (HERE/'ea_sections.nc.partial').replace(target)


def verify():
    from netCDF4 import Dataset
    from scipy.stats import linregress
    from run_sections import floats, YEARS
    assert protection() == json.loads((HERE/'protected_inputs.json').read_text())
    count = 0
    with Dataset(HERE/'ea_sections.nc') as d:
        assert d.complete == 1 and d.old_cache_max_difference == 0
        lat, lon = floats(d['lat'][:]), floats(d['lon'][:])
        q, valid = floats(d['q_annual'][:]), np.asarray(d['valid'][:], bool)
        for axis, g in d.groups.items():
            for j in (3, 6, 11, 15):
                for k in range(0, len(g['x']), 12):
                    x = float(g['x'][k])
                    if axis == 'EW':
                        xi = int(np.flatnonzero(lon == x)[0])
                        yi = np.flatnonzero(valid[j, :, xi])
                        if not len(yi): continue
                        direct = np.average(q[:, j, yi, xi], axis=-1, weights=np.cos(np.deg2rad(lat[yi])))
                    else:
                        yi = int(np.flatnonzero(lat == x)[0])
                        xi = np.flatnonzero((lon <= 133) & valid[j, yi])
                        if not len(xi): continue
                        direct = q[:, j, yi, xi].mean(-1)
                    np.testing.assert_allclose(direct, floats(g['q_annual'][:, j, k]), atol=1e-12)
                    fit = linregress(YEARS[12:], direct[12:])
                    np.testing.assert_allclose(fit.slope, float(g['trend'][j, k]), atol=1e-12)
                    np.testing.assert_allclose(fit.pvalue, float(g['trend_p'][j, k]), atol=1e-10)
                    np.testing.assert_allclose(direct[12:].mean()-direct[:13].mean(), float(g['change'][j, k]), atol=1e-12)
                    count += 1
    (HERE/'checks.json').write_text(json.dumps(dict(status='PASS', independent_scalar_checks=count,
        old_cache_overlap_exact=True, original_worktree_and_inputs_unchanged=True,
        ea_sections_sha256=sha(HERE/'ea_sections.nc'), code_sha256=sha(__file__)), indent=2)+'\n')
    print(f'PASS: {count} independent averages/fits; original worktree and inputs unchanged', flush=True)


def render():
    from netCDF4 import Dataset
    sys.path.insert(0, str(BASE/'era5_moistening_presentation_20260929'))
    import render as style
    from matplotlib.colors import BoundaryNorm
    from run_sections import floats
    plt = style.plt
    with Dataset(HERE/'ea_sections.nc') as d:
        groups = {axis: {k: floats(v[:]) for k, v in g.variables.items()} for axis, g in d.groups.items()}
    for kind, limit, unit in [('trend', .08, style.QTREND), ('change', .6, style.Q)]:
        for axes in [('EW', 'NS'), ('EW',)]:
            if kind == 'change' and len(axes) == 1: continue
            fig = plt.figure(figsize=(11.6 if len(axes) == 2 else 6.5, 4.7))
            gs = fig.add_gridspec(2, len(axes), height_ratios=[9, 1], left=.075 if len(axes) == 2 else .13,
                                 right=.87, top=.89, bottom=.15, hspace=.10, wspace=.13)
            for col, axis in enumerate(axes):
                g = groups[axis]; x, p = g['x'], g['level']
                ax = fig.add_subplot(gs[0, col]); ax.set_facecolor('#dedede')
                mesh = ax.pcolormesh(x, p, np.ma.masked_invalid(g[kind]), cmap='BrBG',
                    norm=BoundaryNorm(np.linspace(-limit, limit, 17), 256, extend='both'), shading='auto', rasterized=True)
                cont = ax.contour(x, p, g['P1'], levels=np.arange(2, 21, 2), colors='#555555', linewidths=.6)
                ax.clabel(cont, fmt='%g', fontsize=8, inline=True)
                low = np.where((g['coverage'] > 0) & (g['coverage'] < .5), 1., np.nan)
                if np.isfinite(low).any(): ax.contourf(x, p, low, levels=[.5, 1.5], colors='none', hatches=['////'])
                ii, jj = np.indices(g[kind].shape)
                sig = (g[kind+'_p'] < .05) & (g['coverage'] >= .5) & (jj % 4 == 0) & np.isfinite(g[kind])
                ax.scatter(x[jj[sig]], p[ii[sig]], s=2, c='black', alpha=.45, linewidths=0, zorder=4)
                ax.set_ylim(1000, 500); ax.set_xlim(x[0], x[-1]); ax.set_yticks([1000, 925, 850, 700, 600, 500])
                ax.tick_params(labelbottom=False, labelleft=col == 0)
                if col == 0: ax.set_ylabel('Pressure [hPa]')
                for lev in (925, 850): ax.axhline(lev, color='.3', ls=':', lw=.5)
                if axis == 'EW': ax.axvline(133, color='.3', ls='--', lw=.7)
                style.panel(ax, chr(97+col), 'EW: 20–53°N mean' if axis == 'EW' else 'NS: 95–133°E mean')
                strip = fig.add_subplot(gs[1, col], sharex=ax)
                frac = g['surface_land_fraction']*100
                strip.fill_between(x, 0, frac, color='#ac956b', linewidth=0)
                strip.fill_between(x, frac, 100, color='#96c4db', linewidth=0)
                strip.set_ylim(0, 100); strip.set_yticks([0, 100]); strip.tick_params(axis='y', labelsize=7, labelleft=col == 0)
                if col == 0: strip.set_ylabel('Land\n[%]', fontsize=8)
                strip.set_xticks([95, 110, 120, 133, 145] if axis == 'EW' else [20, 30, 40, 50])
                strip.set_xlabel('Longitude [°E]' if axis == 'EW' else 'Latitude [°N]')
            pos = ax.get_position()
            style.colorbar(fig, mesh, [.90, pos.y0, .012, pos.height], limit, unit, 'section-colorbar')
            stem = 'ea_section_'+kind+('_ew' if len(axes) == 1 else '')
            for suffix in ('.pdf', '.png'):
                fig.savefig(HERE/(stem+suffix), dpi=200, bbox_inches='tight', pad_inches=.06)
            plt.close(fig)
            print('Rendered '+stem, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not args.verify_only: calculate()
    verify()
    if not args.verify_only: render()
