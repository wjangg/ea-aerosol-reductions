"""Physical-unit RAMIP preview; historical figures and inputs remain read-only."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from netCDF4 import Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISION = ROOT/'ANALYSIS/feedback_followup_20261019/ramip_figure_revision'
A1 = ROOT/'ANALYSIS/feedback_followup_20261019/A1/results.json'
RAW = Path('/geodata3/ginseng15/compound/ramip/mmm')
REPO = ROOT/'.worktrees/era5-moistening-20260929'
MAP_LIMITS = (.3, .2)  # K/decade and g/kg/decade; separate physical scales.


def physical_fields(temperature, humidity):
    t, q = np.asarray(temperature, float), np.asarray(humidity, float)
    if t.shape != q.shape or t.ndim != 2:
        raise ValueError('Expected matching two-dimensional raw trend fields')
    return t*10., q*10000.


def physical_regional(result):
    models = result['models']
    summaries = result['summaries']

    def vector(model, key, field):
        # A1 already stores humidity in g/kg; both variables need only year→decade.
        return np.array([summaries[model][v][key][field] for v in ('t', 'q')])*10

    for model in models+['MMM']:
        np.testing.assert_allclose(vector(model, 'beta_case', 'mean')
                                   - vector(model, 'beta_control', 'mean'),
                                   vector(model, 'delta_beta', 'mean'), rtol=0, atol=1e-12)
    return dict(models=models,
                points=np.array([vector(m, 'delta_beta', 'mean') for m in models]),
                sd=np.array([vector(m, 'delta_beta', 'sd') for m in models]),
                mmm=vector('MMM', 'delta_beta', 'mean'),
                mmm_sd=vector('MMM', 'delta_beta', 'sd'),
                scenario_points=np.array([vector('MMM', k, 'mean') for k in ('beta_control', 'beta_case')]),
                scenario_sd=np.array([vector('MMM', k, 'sd') for k in ('beta_control', 'beta_case')]))


def draw_response(ax, regional):
    p = regional
    centers = np.vstack([p['points'], p['mmm'], p['scenario_points']])
    halfwidths = np.vstack([p['sd'], p['mmm_sd'], p['scenario_sd']])
    low, high = np.minimum((centers-halfwidths).min(axis=0), 0), np.maximum((centers+halfwidths).max(axis=0), 0)
    margin = .06*(high-low)
    low = np.floor((low-margin)/.2)*.2
    high = np.ceil((high+margin)/.2)*.2
    for x, y, width, height, color in [
        (0, 0, high[0], high[1], '#f9e7e7'),
        (low[0], 0, -low[0], high[1], '#edf6f4'),
        (low[0], low[1], -low[0], -low[1], '#eeedf8'),
        (0, low[1], high[0], -low[1], '#f5f0e2'),
    ]:
        ax.add_patch(Rectangle((x, y), width, height, color=color, zorder=0))
    ax.axhline(0, color='#555555', lw=.7)
    ax.axvline(0, color='#555555', lw=.7)
    for i, (model, point, sd) in enumerate(zip(p['models'], p['points'], p['sd'])):
        ax.errorbar(*point, xerr=sd[0], yerr=sd[1], fmt='o',
                    color=plt.get_cmap('Set1')(i), markeredgecolor='black',
                    markersize=6.5, ecolor='#999999', elinewidth=.8, capsize=2,
                    label=model, zorder=4)
    ax.errorbar(*p['mmm'], xerr=p['mmm_sd'][0], yerr=p['mmm_sd'][1], fmt='D',
                markerfacecolor='white', markeredgecolor='black', markeredgewidth=1.4,
                color='black', markersize=8, elinewidth=1.5, capsize=3,
                label='MMM (E − C)', zorder=6)
    for point, sd, marker, color, label in zip(
            p['scenario_points'], p['scenario_sd'], ('s', '*'), ('#4e5964', '#007f80'),
            ('C: SSP370 (MMM)', 'E: SSP370-eas126aer (MMM)')):
        ax.errorbar(*point, xerr=sd[0], yerr=sd[1], fmt=marker, color=color,
                    markersize=8 if marker == 's' else 12, markeredgecolor='white',
                    markeredgewidth=.7, elinewidth=1.2, capsize=3,
                    label=label, zorder=7)
    ax.annotate('', xy=p['scenario_points'][1], xytext=p['scenario_points'][0],
                arrowprops=dict(arrowstyle='->', color='#333333', lw=1.2, shrinkA=7, shrinkB=9))
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
           xlabel=r'Temperature trend (K decade$^{-1}$)',
           ylabel=r'Specific humidity trend (g kg$^{-1}$ decade$^{-1}$)')
    ax.set_aspect('auto')
    ax.yaxis.set_ticks_position('left')
    ax.yaxis.set_label_position('left')
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.2))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.2))
    ax.tick_params(labelsize=9)


def physical_legend(ax, source):
    tlim, qlim = MAP_LIMITS
    legend = ax.inset_axes([.805, .17, .17, .30])
    xs, ys = np.linspace(-tlim, tlim, 120), np.linspace(-qlim, qlim, 120)
    x, y = np.meshgrid(xs, ys)
    legend.imshow(source.r7sd.bivariate_rgb(x/tlim, y/qlim, 1.), origin='lower',
                  extent=(-tlim, tlim, -qlim, qlim), aspect='auto')
    for fraction in np.linspace(-1, 1, 11):
        legend.axvline(fraction*tlim, color='k', lw=.3, alpha=.5)
        legend.axhline(fraction*qlim, color='k', lw=.3, alpha=.5)
    legend.set(xticks=[-tlim, 0, tlim], yticks=[-qlim, 0, qlim])
    legend.set_xlabel(r'$\beta_T$ (K decade$^{-1}$)', fontsize=7, labelpad=1)
    legend.set_ylabel(r'$\beta_q$ (g kg$^{-1}$ decade$^{-1}$)', fontsize=7, labelpad=1)
    legend.tick_params(labelsize=7, length=2, pad=1)
    for label in legend.get_xticklabels()+legend.get_yticklabels()+[legend.xaxis.label, legend.yaxis.label]:
        label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=.95, pad=.6))
    legend.set_zorder(8)


def source_module():
    path = ROOT/'ANALYSIS/part1_compound/fig_part1_ramip_4panel.py'
    spec = importlib.util.spec_from_file_location('ramip_physical_source', path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    return source


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source_paths = [A1, REVISION/'revised_payload.pkl', REVISION/'statistics.json',
                    REVISION/'fig02_ramip.png',
                    ROOT/'ANALYSIS/part1_compound/fig_part1_ramip_4panel.py',
                    REPO/'paper/manuscript.tex', REPO/'research_figure_list_2026-10-03_EN.tex',
                    REPO/'figures/research_figure_list_20261003/compact/fig02_ramip.png']
    for var in ('tas', 'q2m_derived'):
        source_paths.extend([RAW/f'MMM_{var}_beta_forced_w2035-2049_2deg_raw.nc',
                             RAW/f'MMM_{var}_sigma_bar_2deg.nc'])
    protected = {str(path): sha(path) for path in source_paths}
    with (REVISION/'revised_payload.pkl').open('rb') as stream:
        data = pickle.load(stream)
    original = copy.deepcopy(data)
    p = data['payload']
    raw, normalized_errors = {}, {}
    for var, key in [('tas', 'bt_std'), ('q2m_derived', 'bq_std')]:
        with Dataset(RAW/f'MMM_{var}_beta_forced_w2035-2049_2deg_raw.nc') as ds:
            np.testing.assert_array_equal(ds['lat'][:], p['lat_2d'])
            np.testing.assert_array_equal(ds['lon'][:], p['lon_2d'])
            assert int(ds.n_models) == 9 and ds.window == '2035-2049'
            raw[var] = np.ma.filled(ds['beta_mmm'][:], np.nan).astype(float)
        with Dataset(RAW/f'MMM_{var}_sigma_bar_2deg.nc') as ds:
            sigma = np.ma.filled(ds['sigma_bar_mmm'][:], np.nan).astype(float)
        restored = raw[var]/sigma
        np.testing.assert_allclose(restored, p[key], rtol=2e-7, atol=1e-10)
        normalized_errors[var] = float(np.nanmax(np.abs(restored-p[key])))
    t, q = physical_fields(raw['tas'], raw['q2m_derived'])
    regional = physical_regional(json.loads(A1.read_text()))
    assert regional['models'] == p['common_models']
    np.testing.assert_allclose(regional['scenario_points'][1]-regional['scenario_points'][0], regional['mmm'], atol=1e-12)
    with plt.rc_context(plt.rcParamsDefault):
        source = source_module()
        source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA = 'sigma', 1.
        baseline = source.make_figure(data)
        source.draw_c_legend = lambda ax, vmax: physical_legend(ax, source)
        fig = source.make_figure(data)
        ax_a, ax_c, cax, ax_b, ax_d, ax_leg, ax_top = fig.axes
        fig.set_size_inches(14., 8.6)
        height = source.MAP_ASPECT*.41*14/8.6
        for ax, bounds in [(ax_a, [.05, .63, .41, height]),
                           (ax_c, [.05, .21, .41, height]),
                           (cax, [.47, .63, .010, height]),
                           (ax_b, [.595, .63, .36, height-.025]),
                           (ax_top, [.595, .63, .36, height-.025]),
                           (ax_d, [.575, .21, .385, height])]:
            ax.set_position(bounds)
        ax_leg.remove()
        for text in list(fig.texts):
            text.remove()
        for x, y, letter in [(.05, .63+height+.018, 'a'), (.595, .63+height+.018, 'b'),
                             (.05, .21+height+.018, 'c'), (.575, .21+height+.018, 'd')]:
            fig.text(x, y, letter, fontsize=13, fontweight='bold')
        for ax in (ax_a, ax_c):
            for line in list(ax.lines):
                if (np.array_equal(line.get_xdata(), [95, 133, 133, 95, 95])
                        and np.array_equal(line.get_ydata(), [20, 20, 53, 53, 20])):
                    line.remove()
        rgba = source.r7sd.bivariate_rgb(np.where(p['lsm_2d'], t/MAP_LIMITS[0], np.nan),
                                        np.where(p['lsm_2d'], q/MAP_LIMITS[1], np.nan), 1.)
        ax_c.images[0].remove()
        ax_c.imshow(rgba, extent=(p['lon_2d'].min(), p['lon_2d'].max(),
                                 p['lat_2d'].min(), p['lat_2d'].max()),
                    origin='lower' if p['lat_2d'][0] < p['lat_2d'][-1] else 'upper',
                    transform=source.PR, interpolation='nearest', zorder=1.5)
        assert ax_c.images[0].get_array().shape == baseline.axes[1].images[0].get_array().shape, 'Physical map must retain the projected raster grid'
        ax_c.set_title('JJA 2035–2049 | E − C', fontsize=12, fontweight='bold')
        ax_d.clear()
        draw_response(ax_d, regional)
        ax_d.set_title('EA land trends | JJA 2035–2049', fontsize=12, fontweight='bold', pad=10)
        handles, labels = ax_d.get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.515, .12),
                   ncol=3, fontsize=8, frameon=False, columnspacing=1., handletextpad=.5)
        fig.text(.575, .018, 'Circles: E − C. Bars: ±1 SD; model members or 9 model means (MMM).', fontsize=8)
        fig.text(.575, .001, 'C → E arrow: added trend from East Asian aerosol reductions.', fontsize=8)
        # Non-target data and the approved paired humidity hatching remain exact.
        for key in original:
            if key != 'payload':
                np.testing.assert_equal(data[key], original[key])
        for key in p:
            np.testing.assert_equal(p[key], original['payload'][key])
        for before, after in zip(baseline.axes[3].lines, ax_b.lines):
            np.testing.assert_array_equal(before.get_xdata(), after.get_xdata())
            np.testing.assert_array_equal(before.get_ydata(), after.get_ydata())
        for before, after in zip(baseline.axes[1].collections, ax_c.collections):
            np.testing.assert_equal(before.get_array(), after.get_array())
        fig.canvas.draw()
        clipping = []
        for container in ax_d.containers:
            for collection in container.lines[2]:
                for segment in collection.get_segments():
                    if (segment[:, 0].min() < ax_d.get_xlim()[0] or segment[:, 0].max() > ax_d.get_xlim()[1]
                            or segment[:, 1].min() < ax_d.get_ylim()[0] or segment[:, 1].max() > ax_d.get_ylim()[1]):
                        clipping.append(segment.tolist())
        assert not clipping
        for extension, dpi in [('png', 220), ('pdf', 300)]:
            fig.savefig(HERE/f'fig02_physical.{extension}', dpi=dpi, bbox_inches='tight', pad_inches=.10)
        plt.close(baseline)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 6))
        draw_response(ax, regional)
        ax.set_title('RAMIP | EA land | JJA 2035–2049', fontsize=13)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.), frameon=False, fontsize=9)
        fig.text(.1, .01, 'Circles: paired E − C responses. C/E: scenario MMM. Bars: ±1 SD, not confidence intervals.', fontsize=9)
        fig.subplots_adjust(bottom=.14)
        fig.savefig(HERE/'fig02d_physical_detail.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
    np.savez_compressed(HERE/'physical_fields.npz', temperature_K_decade=t,
                        humidity_gkg_decade=q, latitude=p['lat_2d'], longitude=p['lon_2d'],
                        land=p['lsm_2d'], humidity_significant=p['sig_q'])
    shutil.copy2(REVISION/'fig02_ramip.png', HERE/'fig02_normalized_comparison.png')
    assert all(sha(path) == digest for path, digest in protected.items())
    checks = dict(source_sha256=protected, sources_unchanged=True,
                  scenario_points=regional['scenario_points'].tolist(),
                  scenario_sd=regional['scenario_sd'].tolist(),
                  added_trend=regional['mmm'].tolist(), added_trend_sd=regional['mmm_sd'].tolist(),
                  regional_units=['K decade-1', 'g kg-1 decade-1'],
                  map_conversion={'tas': 10, 'q2m_derived': 10000},
                  normalized_grid_reconstruction_max_error=normalized_errors,
                  map_limits=list(MAP_LIMITS), hatching_preserved=True,
                  uncertainty='paired-member SD (10 per model); intermodel SD (9 means) for all MMM markers',
                  no_errorbar_clipping=True, original_data_unchanged=True,
                  note='Normalized comparison is the approved paired-SD revision, not the older Overleaf 95% CI version.',
                  outputs_sha256={p.name: sha(p) for p in HERE.glob('*') if p.suffix in ('.png', '.pdf', '.npz')})
    (HERE/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps({k: checks[k] for k in ('scenario_points', 'added_trend', 'sources_unchanged', 'no_errorbar_clipping')}, indent=2))


if __name__ == '__main__':
    main()
