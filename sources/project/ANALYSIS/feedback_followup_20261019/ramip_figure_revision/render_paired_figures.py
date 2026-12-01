"""Render paired-statistics figures without shadowing the legacy renderer."""
import copy
import hashlib
import io
import json
from pathlib import Path
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPO = ROOT/'.worktrees/era5-moistening-20260929'
ORIGINAL = REPO/'figures/research_figure_list_20261003/compact'
sys.path.insert(0, str(ROOT/'ANALYSIS/figure_list_20261003'))
import build_compact as compact


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def remove_outlines(fig):
    for ax in fig.axes:
        if hasattr(ax, 'projection'):
            for line in list(ax.lines):
                if (np.array_equal(line.get_xdata(), [95, 133, 133, 95, 95])
                        and np.array_equal(line.get_ydata(), [20, 20, 53, 53, 20])):
                    line.remove()


def pixels(fig, dpi, pad, bbox='tight'):
    stream = io.BytesIO()
    fig.savefig(stream, format='png', dpi=dpi, bbox_inches=bbox, pad_inches=pad)
    return np.asarray(Image.open(stream)).copy()


def figure_two(statistics):
    with (ROOT/'ANALYSIS/figure_list_20261003/ramip_land_fix/corrected_payload.pkl').open('rb') as stream:
        data = pickle.load(stream)
    revised = copy.deepcopy(data)
    maps = np.load(HERE/'paired_humidity_map.npz')
    revised['payload']['sig_q'] = maps['significant']
    for metric, axis in [('t', 'T'), ('q', 'Q')]:
        revised['payload']['pts_'+axis+'_err'] = np.array([
            r['normalized_sd'] for r in statistics['regional'][metric]['models']])
    # Do not propagate the stale old Em-Cbar sample array into the new payload.
    revised['payload'].pop('land_member_slopes_normalized')
    revised['payload']['uncertainty'] = statistics['spread']
    with plt.rc_context(plt.rcParamsDefault):
        source = compact.r.load_module(ROOT/'ANALYSIS/part1_compound/fig_part1_ramip_4panel.py', 'paired_ramip_figure')
        baseline = source.make_figure(data)
        remove_outlines(baseline)
        before = pixels(baseline, source.DPI, .1)
        np.testing.assert_array_equal(before, np.asarray(Image.open(ORIGINAL/'fig02_ramip.png')))
        saved = source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA
        try:
            source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA = 'sigma', 1.
            fig = source.make_figure(revised)
        finally:
            source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA = saved
        remove_outlines(fig)
        for key in ('bt_std', 'bq_std', 'pts_T', 'pts_Q', 'mmm_T_v', 'mmm_Q_v',
                    'inter_T_sig', 'inter_Q_sig'):
            np.testing.assert_array_equal(data['payload'][key], revised['payload'][key])
        np.testing.assert_array_equal(baseline.axes[1].images[0].get_array(), fig.axes[1].images[0].get_array())
        after = pixels(fig, source.DPI, .1)
        assert before.shape == after.shape
        # The entire upper row (AOD map and series) must remain pixel-identical.
        cutoff = int(before.shape[0]*.42)
        np.testing.assert_array_equal(before[:cutoff], after[:cutoff])
        fig.savefig(HERE/'fig02_ramip.png', dpi=source.DPI, bbox_inches='tight')
        ax = fig.axes[4]
        clipped = []
        for i, model in enumerate(revised['payload']['common_models']):
            for axis, limits in [('T', ax.get_xlim()), ('Q', ax.get_ylim())]:
                center = revised['payload']['pts_'+axis][i]
                sd = revised['payload']['pts_'+axis+'_err'][i]
                if center-sd < limits[0] or center+sd > limits[1]:
                    clipped.append(dict(model=model, axis=axis, low=float(center-sd), high=float(center+sd)))
        plt.close(baseline)
        plt.close(fig)
        # A separate full-range diagnostic makes the preserved zoom transparent.
        fig, ax = plt.subplots(figsize=(7.2, 6))
        p = revised['payload']
        limit = max(float(np.max(np.abs(p['pts_'+a])+p['pts_'+a+'_err'])) for a in ('T','Q'))*1.08
        saved_limit = source.r7sd.SCATTER_AXIS_LIM
        try:
            source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA = 'sigma', 1.
            source.r7sd.SCATTER_AXIS_LIM = limit
            source.r7sd.draw_panel_b(ax, revised['payload'])
        finally:
            source.r7sd.ERRORBAR_TYPE, source.r7sd.ERRORBAR_SIGMA = saved
            source.r7sd.SCATTER_AXIS_LIM = saved_limit
        ax.set(xlim=(-limit,limit), ylim=(-limit,limit))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.set_title('EA land: paired-member SD and intermodel SD')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02,1), frameon=False)
        fig.savefig(HERE/'fig02d_full_range.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    with (HERE/'revised_payload.pkl').open('wb') as stream:
        pickle.dump(revised, stream)
    return dict(original_redraw_pixel_exact=True, central_fields_and_points_exact=True,
                upper_row_pixel_exact=True, unchanged_zoom_clipped_bars=clipped,
                mmm_halfwidth_ratio=3/1.96)


def wet_bulb(statistics):
    fig = compact.wet_bulb()
    compact.manuscript_style(fig, 'figS07_tw')
    remove_outlines(fig)
    before = pixels(fig, 150, .07)
    np.testing.assert_array_equal(before, np.asarray(Image.open(ORIGINAL/'figS07_tw.png')))
    ax = fig.axes[-1]
    maps = [(a.collections[0].get_array().copy(), a.collections[1].get_offsets().copy())
            for a in fig.axes if hasattr(a, 'projection')]
    values = statistics['regional']['tw']
    assert len(ax.containers) == 10
    limits = []
    for i, (container, row) in enumerate(zip(ax.containers, values['models']+[values['mmm']])):
        center = row['mean']*10
        half = (row['sd'] if i < 9 else row['intermodel_sd'])*10
        p = row['p'] if i < 9 else row['pooled_p']
        line, caps, collections = container.lines
        np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), [center], rtol=0, atol=1e-15)
        y = float(line.get_ydata()[0])
        color = plt.get_cmap('Set1')(i) if i < 9 else '#222222'
        line.set_markerfacecolor(color if p < .1 else 'white')
        line.set_markeredgecolor('black' if i < 9 and p < .1 else color)
        assert len(caps) == 2 and len(collections) == 1
        caps[0].set_xdata([center-half])
        caps[1].set_xdata([center+half])
        collections[0].set_segments([[[center-half,y],[center+half,y]]])
        np.testing.assert_allclose(collections[0].get_segments()[0][:,0], [center-half,center+half])
        limits.extend([center-half,center+half])
    span = max(limits)-min(limits)
    ax.set_xlim(min(limits)-.08*span, max(limits)+.08*span)
    for a, (field, dots) in zip([a for a in fig.axes if hasattr(a, 'projection')], maps):
        np.testing.assert_array_equal(a.collections[0].get_array(), field)
        np.testing.assert_array_equal(a.collections[1].get_offsets(), dots)
    after = pixels(fig, 150, .07)
    # New SD bounds change the right-hand tick labels and tight-crop width;
    # the left-hand map pixels and vertical extent must still match exactly.
    assert before.shape[0] == after.shape[0]
    cutoff = int(min(before.shape[1], after.shape[1])*.70)
    np.testing.assert_array_equal(before[:,:cutoff], after[:,:cutoff])
    for extension, dpi in [('png',150), ('pdf',240)]:
        fig.savefig(HERE/f'figS07_tw.{extension}', dpi=dpi, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)
    return dict(original_redraw_pixel_exact=True, ERA5_fields_stippling_pixel_exact=True,
                centers_exact=True, old_image_shape=list(before.shape), new_image_shape=list(after.shape),
                significance_threshold=.1, mmm_paired_p=values['mmm']['pooled_p'],
                mmm_halfwidth_ratio=values['mmm']['intermodel_sd']/values['mmm']['old_ci95_half'])


def main():
    originals = [REPO/'research_figure_list_2026-10-03_EN.tex'] + list(ORIGINAL.glob('*'))
    protected = {str(p): sha(p) for p in originals if p.is_file()}
    statistics = json.loads((HERE/'statistics.json').read_text())
    checks = dict(fig2=figure_two(statistics), S6=wet_bulb(statistics))
    assert all(sha(p) == digest for p, digest in protected.items())
    checks['preserved_original_sha256'] = protected
    checks['new_output_sha256'] = {p.name: sha(p) for p in HERE.iterdir() if p.suffix in ('.png','.pdf')}
    (HERE/'render_validation.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k in ('fig2','S6')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
