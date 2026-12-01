"""Approved compact publication list; read-only reuse of validated analyses."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import warnings

import build as old
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.text import Text
from netCDF4 import Dataset
from PIL import Image, ImageDraw

r, tw, np, plt = old.r, old.tw, old.np, old.plt
HERE, ROOT, REPO, MODEL, TW = old.HERE, old.ROOT, old.REPO, old.MODEL, old.TW
BASE = old.OUT
OUT = BASE/'compact'
PANELS, CHECKS = {}, {}
OUTLINE_BASELINE = '578a648a41882fe8a20be21235bf1f70846ee3cb'
LABELS = {'BCSO2': r'$\Delta$(BC+SO$_2$)', 'CO2': r'$\Delta$(CO$_2$)',
          'BC': r'$\Delta$(BC)', 'SO2': r'$\Delta$(SO$_2$)',
          'BCSO2_SST': r'$\Delta$(BC+SO$_2$+SST)'}
r.LABELS.update(LABELS)
tw.LABELS.update(LABELS)


def protect():
    path = HERE/'compact_protected_sources.json'
    if path.exists():
        saved = json.loads(path.read_text())
    else:
        saved = old.protect()
        tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=REPO).decode().split('\0')
        sources = [REPO/p for p in tracked if p and p != 'research_figure_list_2026-10-03_EN.tex']
        sources += [ROOT/'ANALYSIS/part1_compound/moisture_circ_metrics.csv',
                    ROOT/'ANALYSIS/era5_moistening_deck_20260930/ea_sections.nc',
                    Path('/geodata3/ginseng15/part1_compound/ramip_stagem/cache_sst_ramip_tos.npz')]
        saved.update({str(p): old.sha(p) for p in sources})
        path.write_text(json.dumps(saved, indent=2)+'\n')
    assert all(old.sha(p) == value for p, value in saved.items()), 'A protected original changed'
    return saved


def manuscript_style(fig, name):
    """Black, separate panel letters/titles with comparable printed type sizes."""
    for ax in fig.axes:
        for location in ('left', 'center', 'right'):
            title = ax.get_title(loc=location)
            if not title:
                continue
            match = re.match(r'^([a-h]) {2,}(.+)', title, flags=re.S)
            if match:
                letter, title = match.groups()
                if not any(t.get_text() == letter for t in ax.texts):
                    ax.text(0, 1.025, letter, transform=ax.transAxes, va='bottom')
            if hasattr(ax, '_colorbar'):
                title = title.strip('[]')
            ax.set_title('', loc=location)
            ax.set_title(title, loc='center', color='black', weight='bold', pad=8)
    for text in fig.findobj(Text):
        text.set_color('black')
    # Match typography after A4 fitting, rather than using equal native sizes
    # on source figures with very different widths. Two passes account for
    # the small change in the tight bounding box caused by the first pass.
    for _ in range(2):
        fig.canvas.draw()
        bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        height_mm = 205 if name == 'figS06_sst_response' else 211
        scale = min(186 / (25.4*(bounds.width+.14)), height_mm / (25.4*(bounds.height+.14)))
        for ax in fig.axes:
            ax.title.set_fontsize((8 if hasattr(ax, '_colorbar') else 9.5)/scale)
            ax.tick_params(labelsize=8/scale)
            for label in (ax.xaxis.label, ax.yaxis.label):
                label.set_fontsize(8.5/scale)
            for text in ax.texts:
                if re.fullmatch('[a-h]', text.get_text()):
                    text.set(position=(-.075, 1.025), fontsize=10/scale,
                             weight='bold', ha='left', va='bottom')
                elif text.get_rotation() == 90 or '\\Delta' in text.get_text():
                    text.set_fontsize(9/scale)
            if ax.get_legend():
                for text in ax.get_legend().get_texts():
                    text.set_fontsize(8.5/scale)
        for legend in fig.legends:
            for text in legend.get_texts():
                text.set_fontsize(8.5/scale)
    CHECKS.setdefault('printed_style', {})[name] = dict(title_pt=9.5, panel_letter_pt=10, text_color='black')


def remove_repeated_ea_outlines(fig, name, dpi, pad, reference, keep_first=False):
    """Remove only the native EA Line2D artists; prove all other pixels match."""
    original_dpi = fig.dpi
    fig.set_dpi(dpi)
    def pixels():
        stream = io.BytesIO()
        fig.savefig(stream, format='png', dpi=dpi, bbox_inches='tight', pad_inches=pad)
        return np.asarray(Image.open(stream)).copy()
    before = pixels()
    archived = subprocess.check_output(['git', 'show', f'{OUTLINE_BASELINE}:{reference}'], cwd=REPO)
    np.testing.assert_array_equal(before, np.asarray(Image.open(io.BytesIO(archived))),
                                  err_msg=f'{name}: native redraw changed existing content')
    outlines = [line for ax in fig.axes if hasattr(ax, 'projection') for line in ax.lines
                if np.array_equal(line.get_xdata(), [95,133,133,95,95])
                and np.array_equal(line.get_ydata(), [20,20,53,53,20])]
    removed = outlines[1:] if keep_first else outlines
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    allowed = Image.new('1', (before.shape[1], before.shape[0]))
    draw = ImageDraw.Draw(allowed)
    strokes = []
    for line in removed:
        xy = line.get_transform().transform(line.get_xydata())
        xy[:, 0] -= (bounds.x0-pad)*dpi
        xy[:, 1] = before.shape[0] - (xy[:, 1]-(bounds.y0-pad)*dpi)
        width = int(np.ceil(line.get_linewidth()*dpi/72))+10
        draw.line([tuple(v) for v in xy], fill=1, width=width, joint='curve')
        for x, y in xy:
            draw.ellipse((x-width/2, y-width/2, x+width/2, y+width/2), fill=1)
        strokes.append(dict(vertices=xy.tolist(), width=width))
        line.remove()
    after = pixels()
    assert before.shape == after.shape, f'{name}: layout changed'
    changed = np.any(before != after, axis=2)
    outside = int(np.count_nonzero(changed & ~np.asarray(allowed, dtype=bool)))
    assert outside == 0, (name, outside, np.argwhere(changed & ~np.asarray(allowed, dtype=bool))[:10].tolist(), strokes)
    CHECKS.setdefault('ea_outline_display', {})[name] = dict(
        before=len(outlines), removed=len(removed), remaining=len(outlines)-len(removed),
        reference_commit=OUTLINE_BASELINE, reference_asset=reference,
        matches_previous_artwork_before_removal=True,
        changed_pixels_outside_outline_strokes=outside, changed_pixels=int(changed.sum()),
        removed_strokes=strokes)
    fig.set_dpi(original_dpi)


def save(fig, name, panels):
    assert not [t.get_text() for t in fig.texts if t.get_text()], 'No overall title or embedded caption'
    manuscript_style(fig, name)
    if name == 'fig03_grims_tq':
        fig.canvas.draw()
        upper, lower = fig.axes[0].get_position(), fig.axes[4].get_position()
        box = fig.legends[0].get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        assert lower.y1 < box.y0 < box.y1 < upper.y0
        assert upper.x0 < box.x0 < box.x1 < fig.axes[1].get_position().x1
    if name == 'figS07_tw':
        # This approved layout replaces the old four-panel artwork, so a
        # pixel-only comparison is inapplicable; preserve both native fields.
        maps = [ax for ax in fig.axes if hasattr(ax, 'projection')]
        arrays = [(ax.collections[0].get_array().copy(), ax.collections[1].get_offsets().copy()) for ax in maps]
        outlines = [line for ax in maps for line in ax.lines
                    if np.array_equal(line.get_xdata(), [95,133,133,95,95])
                    and np.array_equal(line.get_ydata(), [20,20,53,53,20])]
        assert len(maps) == len(outlines) == 2
        for line in outlines:
            line.remove()
        for ax, (field, dots) in zip(maps, arrays):
            np.testing.assert_array_equal(ax.collections[0].get_array(), field)
            np.testing.assert_array_equal(ax.collections[1].get_offsets(), dots)
        CHECKS.setdefault('ea_outline_display', {})[name] = dict(
            before=2, removed=2, remaining=0, verification='native_fields_and_stippling',
            native_fields_and_stippling_unchanged=True)
    else:
        remove_repeated_ea_outlines(fig, name, 150, .07, str((OUT/f'{name}.png').relative_to(REPO)))
    for suffix, dpi in [('pdf', 240), ('png', 150)]:
        fig.savefig(OUT/f'{name}.{suffix}', dpi=dpi, bbox_inches='tight', pad_inches=.07)
    PANELS[name] = panels
    plt.close(fig)
    print(f'Saved {name}: {panels} panels.', flush=True)


def original_observation_and_ramip(selected):
    for module, name, reference in [
            ('fig_part1_compound_4panel.py', 'fig01_observed',
             'figures/research_figure_list_20260907/fig_part1_obs.png'),
            ('fig_part1_ramip_4panel.py', 'fig02_ramip',
             str((OUT/'fig02_ramip.png').relative_to(REPO)))]:
        if name != selected:
            continue
        with plt.rc_context(plt.rcParamsDefault):
            source = r.load_module(ROOT/'ANALYSIS/part1_compound'/module, name+'_outline_only')
            if name == 'fig01_observed':
                data = source.load_data()
            else:
                with (HERE/'ramip_land_fix/corrected_payload.pkl').open('rb') as stream:
                    data = pickle.load(stream)
            fig = source.make_figure(data)
            remove_repeated_ea_outlines(fig, name, source.DPI, .1, reference,
                                       keep_first=name == 'fig01_observed')
            fig.savefig(OUT/f'{name}.png', dpi=source.DPI, bbox_inches='tight')
            plt.close(fig)
            print(f'Saved {name}: original panels, outline-only edit.', flush=True)
    (HERE/f'{selected}_outline_validation.json').write_text(
        json.dumps(CHECKS['ea_outline_display'], indent=2)+'\n')


def checked_map(maps, ref, keys, cases, expected):
    fig, checks = r.build_map(maps, ref, keys, cases)
    for check in checks:
        row = expected[check['metric'], check['case']+'-CTRLNS']
        np.testing.assert_allclose(
            [check['mean'], check['mean']-check['ci95_half'], check['mean']+check['ci95_half'], check['p']],
            [float(row[k]) for k in ('difference', 'ci95_low', 'ci95_high', 'p')], atol=1e-9, rtol=0)
    CHECKS.setdefault('native_map_checks', []).extend(checks)
    return fig


def main3(cmaps, cref, expected):
    fig = checked_map(cmaps, cref, ('tas', 'huss'), ('BCSO2', 'CO2'), expected)
    cases = ('CO2', 'BCSO2', 'BC', 'SO2')
    for i, key in enumerate(('tas', 'huss')):
        ax = fig.axes[i*4+2]
        ax.clear()
        old.draw_forest(ax, {c: expected[key, c+'-CTRLNS'] for c in cases}, cases,
                        r.ROWS[key][1].strip('[]'), labels=False)
        ax.text(0, 1.025, 'cf'[i], transform=ax.transAxes, fontsize=12.5, weight='bold', va='bottom')
        if i == 0:
            ax.set_title('EA land mean', fontsize=12, weight='bold', pad=8)
        ax.xaxis.set_major_locator(r.style.MaxNLocator(nbins=3))
    fig.canvas.draw()
    upper, lower = fig.axes[0].get_position(), fig.axes[4].get_position()
    right = fig.axes[1].get_position().x1
    handles = [Line2D([], [], marker='o', color=r.COLORS[c], lw=0, label=tw.LABELS[c]) for c in cases]
    legend = fig.legend(handles=handles, loc='center', ncol=4, frameon=False, fontsize=10,
                        handlelength=.9, handletextpad=.35, columnspacing=1.3,
                        bbox_to_anchor=((upper.x0+right)/2, (upper.y0+lower.y1)/2))
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    assert lower.y1 < box.y0 < box.y1 < upper.y0
    assert upper.x0 < box.x0 < box.x1 < right
    CHECKS['main3_legend_between_rows'] = True
    save(fig, 'fig03_grims_tq', 6)


def grouped_forest(ax, expected, keys, cases, labels, unit):
    offsets = np.linspace(-.24, .24, len(cases))
    records = []
    for i, key in enumerate(keys):
        for offset, case in zip(offsets, cases):
            row = expected[key, case+'-CTRLNS']
            mean, lo, hi, p = [float(row[k]) for k in ('difference', 'ci95_low', 'ci95_high', 'p')]
            tw.point(ax, i+offset, mean, lo, hi, r.COLORS[case], p < .05)
            records.append(dict(metric=key, case=case, mean=mean, low=lo, high=hi, p=p))
    ax.axvline(0, color='.65', lw=.8, zorder=0)
    ax.set(yticks=range(len(keys)), yticklabels=labels, ylim=(len(keys)-.4, -.6), xlabel=unit)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.margins(x=.16)
    return records


def main4(expected):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), gridspec_kw={'width_ratios': [1, 1.25, 1.5]})
    fig.subplots_adjust(left=.08, right=.99, top=.85, bottom=.28, wspace=.57)
    records = []
    settings = [
        (('aod550_total',), ('BC', 'SO2', 'BCSO2'), ['Total AOD'], 'AOD', 'a  Aerosol optical\ndepth'),
        (('irf_toa', 'atmabs', 'irf_sfc'), ('BC', 'SO2', 'BCSO2'), ['TOA', 'Atmosphere', 'Surface'],
         r'W m$^{-2}$', 'b  Aerosol SW\nradiation'),
        (('swnet', 'lwnet', 'hfss', 'hfls'), ('BCSO2', 'CO2'), ['Net SW', 'Net LW', 'Sensible', 'Latent'],
         r'W m$^{-2}$', 'c  Surface energy\nfluxes')]
    for ax, (keys, cases, labels, unit, title) in zip(axes, settings):
        records.extend(grouped_forest(ax, expected, keys, cases, labels, unit))
        ax.set_title(title, loc='left', fontsize=11, weight='bold', pad=12)
    fig.legend(handles=[Line2D([], [], marker='o', color=r.COLORS[c], lw=0, label=tw.LABELS[c])
                        for c in ('CO2', 'BCSO2', 'BC', 'SO2')],
               loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.55, .015))
    CHECKS['main4_regional_records'] = records
    save(fig, 'fig04_radiation_energy', 3)


def humidity_structure():
    source = r.load_module(ROOT/'ANALYSIS/wrapup/subtasks/deck_20260907/make_revision_plots.py', 'cc_compact')
    captured = []
    source.save = lambda fig, name: captured.append(fig)
    source.thermodynamics()
    fig, = captured
    for text in list(fig.texts):
        text.remove()
    fig.set_size_inches(11.2, 6.8)
    for i, ax in enumerate(fig.axes):
        ax.set_position([.09+i*.43, .64, .36, .28])
        ax.set_title(f'{"ab"[i]}  '+ax.get_title(), loc='left', fontsize=12)
        ax.set_title('', loc='center')
    CHECKS['thermodynamic_terms'] = [[float(p.get_height()) for p in ax.patches] for ax in fig.axes]
    np.testing.assert_allclose(CHECKS['thermodynamic_terms'], [[.098,-.330,-.010],[.267,.081,-.008]], atol=1e-12)
    with Dataset(ROOT/'ANALYSIS/era5_moistening_deck_20260930/ea_sections.nc') as ds:
        groups = {axis: {key: np.asarray(np.ma.filled(value[:], np.nan), float)
                        for key, value in group.variables.items()} for axis, group in ds.groups.items()}
    for i, name in enumerate(('EW', 'NS')):
        g = groups[name]
        x, pressure = g['x'], g['level']
        ax = fig.add_axes([.09+i*.43, .18, .36, .27])
        ax.set_facecolor('#dedede')
        mesh = ax.pcolormesh(x, pressure, g['trend'], cmap='BrBG',
                    norm=BoundaryNorm(np.linspace(-.08,.08,17),256,extend='both'), shading='auto', rasterized=True)
        np.testing.assert_array_equal(np.ma.filled(mesh.get_array(), np.nan).reshape(g['trend'].shape), g['trend'])
        cont = ax.contour(x, pressure, g['P1'], levels=np.arange(2,21,2), colors='#555555', linewidths=.6)
        ax.clabel(cont, fmt='%g', fontsize=8)
        low = np.where((g['coverage'] > 0) & (g['coverage'] < .5), 1., np.nan)
        if np.isfinite(low).any():
            ax.contourf(x, pressure, low, levels=[.5,1.5], colors='none', hatches=['////'])
        ii, jj = np.indices(g['trend'].shape)
        sig = (g['trend_p'] < .05) & (g['coverage'] >= .5) & (jj % 4 == 0) & np.isfinite(g['trend'])
        ax.scatter(x[jj[sig]], pressure[ii[sig]], s=2, color='black', alpha=.45, linewidths=0)
        ax.set(ylim=(1000,500), xlim=(x[0],x[-1]), yticks=[1000,925,850,700,600,500])
        ax.tick_params(labelbottom=False, labelleft=i == 0, labelsize=9)
        if i == 0:
            ax.set_ylabel('Pressure [hPa]')
            ax.axvline(133, color='.3', ls='--', lw=.7)
        for level in (925,850):
            ax.axhline(level, color='.3', ls=':', lw=.5)
        ax.set_title(('c  20–53°N mean' if i == 0 else 'd  95–133°E mean'), loc='left', fontsize=12, weight='bold')
        strip = fig.add_axes([.09+i*.43, .105, .36, .04], sharex=ax)
        fraction = g['surface_land_fraction']*100
        strip.fill_between(x, 0, fraction, color='#ac956b', linewidth=0)
        strip.fill_between(x, fraction, 100, color='#96c4db', linewidth=0)
        strip.set(ylim=(0,100), yticks=[0,100], xticks=[95,110,120,133,145] if i == 0 else [20,30,40,50])
        strip.tick_params(axis='y', labelsize=7, labelleft=i == 0)
        strip.tick_params(axis='x', labelsize=9)
        strip.set_xlabel('Longitude [°E]' if i == 0 else 'Latitude [°N]')
        if i == 0:
            strip.set_ylabel('Land\n[%]', fontsize=8)
    cax = fig.add_axes([.94,.18,.012,.27])
    cb = fig.colorbar(mesh, cax=cax, ticks=[-.08,-.04,0,.04,.08], extend='both')
    cb.ax.set_title(r'g kg$^{-1}$ yr$^{-1}$', fontsize=8, pad=8)
    cb.ax.tick_params(labelsize=9)
    CHECKS['section_fields_exact'] = 2
    save(fig, 'figS02_humidity_structure', 4)


def remove_map_labels(ax, letter):
    for text in list(ax.texts):
        if len(text.get_text()) == 1:
            text.set_text(letter)
        else:
            text.remove()
    ax.set_title('')


def energy_maps(cmaps, cref, expected):
    keys = ('swnet','lwnet','hfss','hfls')
    fig = checked_map(cmaps, cref, keys, ('BCSO2','CO2'), expected)
    axes = list(fig.axes)
    fig.set_size_inches(7.6, 9.0)
    for i, (key, title) in enumerate(zip(keys, ('Net SW','Net LW','Sensible heat','Latent heat'))):
        group, col = divmod(i, 2)
        a, b, forest, cax = axes[i*4:i*4+4]
        forest.remove()
        for row, ax in enumerate((a,b)):
            remove_map_labels(ax, chr(97+group*4+row*2+col))
            ax.set_position([.13+col*.435, (.81,.61,.32,.12)[group*2+row], .365, .16])
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1, labelsize=9)
            if row == 0:
                ax.set_title(title, fontsize=11, weight='bold', pad=8)
            if col == 0:
                ax.text(-.26,.5, tw.LABELS[('BCSO2','CO2')[row]], transform=ax.transAxes,
                        rotation=90, ha='center', va='center', fontsize=10, weight='bold',
                        color=r.COLORS[('BCSO2','CO2')[row]])
        cax.clear()
        cax.set_position([.13+col*.435,.56 if group == 0 else .05,.365,.012])
        cb = fig.colorbar(a.collections[0], cax=cax, orientation='horizontal', ticks=r.ROWS[key][4], extend='both')
        cb.set_label(r'W m$^{-2}$', fontsize=9)
        cb.ax.tick_params(labelsize=9)
    save(fig, 'figS04_energy_maps', 8)


def species_temperature_humidity(cmaps, cref, expected):
    fig = checked_map(cmaps, cref, ('tas', 'huss'), ('BC', 'SO2'), expected)
    axes = list(fig.axes)
    for row in range(2):
        left, right, forest, cax = axes[row*4:row*4+4]
        forest.remove()
        for col, ax in enumerate((left, right)):
            for text in ax.texts:
                if len(text.get_text()) == 1:
                    text.set_text('abcd'[row*2+col])
    save(fig, 'figS07_species_tq', 4)


def species_optics(chem, ref, expected):
    keys = ('aod550_bc','aod550_so4','irf_toa','irf_sfc')
    cases = ('BC','SO2','BCSO2')
    fig = checked_map(chem, ref, keys, cases, expected)
    axes = list(fig.axes)
    fig.set_size_inches(7.6, 9.2)
    keep = {0,4,6,9,10,11,12,14,15,16,17,19}
    for i, ax in enumerate(axes):
        if i not in keep:
            ax.remove()
    for i, (idx, cbidx, title) in enumerate(((0,4,r'BC AOD: $\Delta$(BC)'),(6,9,r'Sulfate AOD: $\Delta$(SO$_2$)'))):
        ax = axes[idx]
        remove_map_labels(ax, 'ab'[i])
        ax.set_position([.14+i*.435,.81,.35,.15])
        ax.tick_params(labelleft=i == 0, labelbottom=False, labelsize=9)
        ax.set_title(title, color=r.COLORS[('BC','SO2')[i]], fontsize=10, weight='bold', pad=8)
        cax = axes[cbidx]
        cax.clear()
        cax.set_position([.14+i*.435,.783,.35,.009])
        cb = fig.colorbar(ax.collections[0], cax=cax, orientation='horizontal',
                         ticks=r.ROWS[keys[i]][4], extend='both')
        cb.ax.tick_params(labelsize=8)
    for col, key in enumerate(('irf_toa','irf_sfc')):
        for row, case in enumerate(cases):
            ax = axes[10+col*5+row]
            remove_map_labels(ax, chr(99+row*2+col))
            ax.set_position([.14+col*.435,.585-row*.215,.35,.15])
            ax.tick_params(labelleft=col == 0, labelbottom=row == 2, labelsize=9)
            if row == 0:
                ax.set_title('TOA IRF' if col == 0 else 'Surface IRF', fontsize=11, weight='bold', pad=8)
            if col == 0:
                ax.text(-.27,.5,tw.LABELS[case], transform=ax.transAxes,
                        rotation=90, va='center', ha='center', fontsize=10, weight='bold', color=r.COLORS[case])
        cax = axes[14+col*5]
        cax.clear()
        cax.set_position([.14+col*.435,.075,.35,.012])
        cb = fig.colorbar(ax.collections[0], cax=cax, orientation='horizontal', ticks=r.ROWS[key][4], extend='both')
        cb.set_label(r'W m$^{-2}$', fontsize=9)
        cb.ax.tick_params(labelsize=9)
    save(fig, 'figS05_species_optics', 8)


def sst_response(cmaps, cref, expected):
    fig = checked_map(cmaps, cref, ('tas','huss'), ('BCSO2_SST',), expected)
    axes = list(fig.axes)
    fig.set_size_inches(7.2, 9.6)
    for i, key in enumerate(('tas','huss')):
        ax, forest, cax = axes[i*3:i*3+3]
        forest.remove()
        remove_map_labels(ax, 'bc'[i])
        ax.set_position([.14,.38-i*.32,.68,.28])
        ax.tick_params(labelleft=True, labelbottom=True, labelsize=9)
        ax.set_title(r.ROWS[key][0]+': '+LABELS['BCSO2_SST'], color='black', fontsize=12, weight='bold', pad=8)
        cax.clear()
        fig.canvas.draw()
        pos = ax.get_position()
        cax.set_position([pos.x1+.02,pos.y0,.015,pos.height])
        cb = fig.colorbar(ax.collections[0], cax=cax, ticks=r.ROWS[key][4], extend='both')
        cb.ax.set_title(r.ROWS[key][1].strip('[]'), fontsize=9, pad=8)
        cb.ax.tick_params(labelsize=9)
    cache = Path('/geodata3/ginseng15/part1_compound/ramip_stagem/cache_sst_ramip_tos.npz')
    with np.load(cache) as data:
        lat, lon = data['lat'], data['lon']
        ramip = data['tos'].astype(float)
    model_maps = (ramip[:,1,20:35]-ramip[:,0,20:35]).mean(1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        field = np.nanmean(model_maps, axis=0)
    sig = np.isfinite(field) & ((np.sign(model_maps) == np.sign(field)[None]).sum(0) >= 6)
    reference = json.loads((ROOT/'ANALYSIS/wrapup/subtasks/figure3_restore_era5_d0ca709/sst_figure_validation.json').read_text())
    assert hashlib.sha256(field.tobytes()).hexdigest() == reference['data_hashes']['ramip_map']
    assert hashlib.sha256(sig.tobytes()).hexdigest() == reference['data_hashes']['ramip_stippling']
    ax = fig.add_axes([.14,.70,.68,.28], projection=r.ccrs.PlateCarree(central_longitude=130))
    mesh = ax.pcolormesh(lon, lat, field, cmap='RdBu_r', norm=BoundaryNorm(np.arange(-.5,.501,.05),256,extend='both'),
                        transform=r.ccrs.PlateCarree(), shading='auto', rasterized=True)
    np.testing.assert_array_equal(np.ma.filled(mesh.get_array(),np.nan).ravel(),field.ravel())
    xx, yy = np.meshgrid(lon,lat)
    ax.scatter(xx[sig],yy[sig],s=.6,c='black',alpha=.4,linewidths=0,transform=r.ccrs.PlateCarree(),rasterized=True)
    ax.coastlines(linewidth=.6)
    ax.set_extent([60,200,-15,60], crs=r.ccrs.PlateCarree())
    ax.set_xticks([60,90,120,150,180], crs=r.ccrs.PlateCarree())
    ax.set_yticks([0,20,40,60], crs=r.ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(r.style.LongitudeFormatter())
    ax.yaxis.set_major_formatter(r.style.LatitudeFormatter())
    ax.tick_params(labelsize=9)
    ax.plot([95,133,133,95,95],[20,20,53,53,20],color='black',lw=.8,transform=r.ccrs.PlateCarree())
    ax.set_title('RAMIP SST pattern, 2035–2049',fontsize=11,weight='bold',pad=8)
    ax.text(0,1.035,'a',transform=ax.transAxes,fontsize=12.5,weight='bold',va='bottom')
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1+.02,pos.y0,.015,pos.height])
    cb = fig.colorbar(mesh,cax=cax,ticks=[-.5,-.25,0,.25,.5],extend='both')
    cb.ax.set_title('K',fontsize=9)
    CHECKS['sst_pattern_and_sign_agreement_exact'] = True
    save(fig,'figS06_sst_response',3)


def wet_bulb():
    captured = []
    original = tw.save
    try:
        tw.save = lambda fig,name: captured.append(fig)
        tw.era5()
    finally:
        tw.save = original
    fig, = captured
    first, second, cax, series = list(fig.axes)
    series.remove()
    fig.set_size_inches(13.5,4.9)
    for i, ax in enumerate((first, second)):
        ax.set_position([.055+i*.29,.18,.23,.69])
        ax.set_anchor('N')
        ax.set_title(f'{"ab"[i]}  ERA5\n{("1999–2011", "2011–2023")[i]}',
                     loc='left',fontsize=12,weight='bold')
    fig.canvas.draw()
    pos=second.get_position()
    cax.set_position([pos.x1+.008,pos.y0,.011,pos.height])
    cax.set_title('°C\ndecade$^{-1}$', fontsize=8)
    ax=fig.add_axes([.805,pos.y0,.18,pos.height])
    rows = [v for v in old.rows(TW/'ramip_summary.csv') if v['mask']=='EA_land' and v['basis']=='monthly_OLS' and v['metric']=='tw']
    for y,row in enumerate(rows):
        color=plt.get_cmap('Set1')(y)
        filled=float(row['p']) < .05
        artist=tw.point(ax,y,*[float(row[k])*10 for k in ('difference','ci95_low','ci95_high')],color,filled)
        artist.lines[0].set_markeredgecolor('black' if filled else color)
        for bar in (*artist.lines[1],*artist.lines[2]):
            bar.set_color('gray')
        for cap in artist.lines[1]:
            cap.set_markeredgecolor('gray')
    mean,=[v for v in old.rows(TW/'ramip_mmm.csv') if v['mask']=='EA_land' and v['basis']=='monthly_OLS' and v['metric']=='tw']
    significant=float(mean['ci95_low']) > 0 or float(mean['ci95_high']) < 0
    tw.point(ax,10,*[float(mean[k])*10 for k in ('mean','ci95_low','ci95_high')],'#222222',significant,'D')
    tw.era_style.forest_base(ax,r'°C decade$^{-1}$')
    ax.set(yticks=list(range(9))+[10],yticklabels=[v['model'] for v in rows]+['MMM'],ylim=(10.8,-.8))
    ax.tick_params(labelsize=8)
    ax.set_title('c  RAMIP\nEA land',loc='left',fontsize=12,weight='bold')
    CHECKS['wet_bulb_display'] = dict(tw.CHECKS)
    return fig


def rebuild_wet_bulb():
    """Update S6 only; preserve all other figures and the approved slide deck."""
    protected = protect()
    record = json.loads((OUT/'validation.json').read_text())
    paths = [OUT/name for name in record['output_sha256'] if not name.startswith('figS07_tw.')]
    paths += list((REPO/'figures/wet_bulb_discussion_20261003').glob('*'))
    paths += [REPO/('wet_bulb_analysis_2026-10-04_EN.'+suffix) for suffix in ('tex','pdf')]
    preserved = {str(p):old.sha(p) for p in paths if p.is_file()}
    save(wet_bulb(),'figS07_tw',3)
    assert all(old.sha(p) == digest for p,digest in preserved.items())
    assert protected == protect()
    record['panels']['figS07_tw'] = 3
    record['wet_bulb_display'] = CHECKS['wet_bulb_display']
    record['printed_style']['figS07_tw'] = CHECKS['printed_style']['figS07_tw']
    record['ea_outline_display']['figS07_tw'] = CHECKS['ea_outline_display']['figS07_tw']
    record['wet_bulb_revision'] = dict(layout='one row: ERA5 1999–2011, ERA5 2011–2023, RAMIP',
                                      preserved_sha256=preserved)
    for suffix in ('pdf','png'):
        name='figS07_tw.'+suffix
        record['output_sha256'][name] = old.sha(OUT/name)
    (OUT/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'PASS: S6 revised; {len(preserved)} other figure/deck assets unchanged.',flush=True)


def main(layout_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    before=protect()
    expected={(v['metric'],v['contrast']):v for file in [MODEL/'03_climate_response/response_summary.csv',
                MODEL/'02_chem_radiation/chemistry_summary.csv',MODEL/'02_chem_radiation/radiation_summary.csv']
              for v in old.rows(file) if v['region']=='ea_land' and v['season']=='JJA'}
    climate=r.load_module(MODEL/'03_climate_response/climate_response.py','compact_climate_readonly')
    cmaps,cref,_,_=climate.load_climate_data()
    if layout_only:
        previous=json.loads((OUT/'validation.json').read_text())
        PANELS.update(previous['panels'])
        CHECKS.update({k:v for k,v in previous.items() if k not in ('status','panels','protected_sha256','output_sha256')})
        CHECKS['native_map_checks']=[]
    else:
        main3(cmaps,cref,expected)
        main4(expected)
        species_temperature_humidity(cmaps,cref,expected)
    energy_maps(cmaps,cref,expected)
    sst_response(cmaps,cref,expected)
    chemistry=r.load_module(MODEL/'02_chem_radiation/chem_radiation.py','compact_chemistry_readonly')
    _,ce=chemistry.load_cache_entries('cache_index.json')
    _,ge=chemistry.load_cache_entries('grims_cache_index.json','CREATED')
    maps,_,ref,_=chemistry.load_maps(ce,ge,MODEL/'02_chem_radiation/absorption_radiation_jja.npz')
    species_optics(maps['JJA'],ref,expected)
    if not layout_only:
        humidity_structure()
        save(wet_bulb(),'figS07_tw',3)
    ramip = HERE/'ramip_land_fix'
    ramip_record = json.loads((ramip/'validation.json').read_text())
    assert ramip_record['status'] == 'PASS' and ramip_record['axes_limits'] == [-.029, .029]
    assert old.sha(ramip/'fig02_ramip.png') == ramip_record['image_sha256']
    # Isolate the legacy drawers' module-level plotting state and Cartopy caches.
    for name in ('fig01_observed', 'fig02_ramip'):
        subprocess.run([sys.executable, '-B', __file__, '--native-figure', name], check=True)
        CHECKS.setdefault('ea_outline_display', {}).update(
            json.loads((HERE/f'{name}_outline_validation.json').read_text()))
    ramip_record['scope'] = ('Land-error correction before EA-outline removal. '
                             'Final publication pixels are checked in validation.json.')
    (OUT/'ramip_land_error_validation.json').write_text(json.dumps(ramip_record, indent=2)+'\n')
    shutil.copy2(ramip/'member_error_comparison.csv', OUT/'ramip_member_error_comparison.csv')
    assert before == protect()
    (OUT/'validation.json').write_text(json.dumps(dict(status='PASS',panels=PANELS,**CHECKS,
        protected_sha256=before,output_sha256={p.name:old.sha(p) for p in sorted(OUT.iterdir()) if p.suffix in ('.pdf','.png')}),indent=2)+'\n')
    print('PASS: compact figures retain original fields, estimates, intervals and protected sources.',flush=True)


def compile_document():
    stem=REPO/'research_figure_list_2026-10-03_EN'
    for _ in range(2):
        run=subprocess.run(['pdflatex','-recorder','-interaction=nonstopmode','-halt-on-error',stem.name+'.tex'],
                           cwd=REPO,capture_output=True,text=True)
        assert run.returncode == 0,run.stdout[-7000:]
    assert not re.search(r'Overfull|undefined references|Rerun to get cross-references|destination with the same identifier',stem.with_suffix('.log').read_text())
    assets=set()
    for line in stem.with_suffix('.fls').read_text().splitlines():
        if line.startswith('INPUT '):
            path=(REPO/line[6:]).resolve()
            if path.is_relative_to(REPO/'figures') and path.suffix in ('.pdf','.png'):
                assets.add(path)
    assert len(assets)==10,f'Unexpected figure count: {len(assets)}'
    fonts=subprocess.run(['pdffonts',str(stem.with_suffix('.pdf'))],capture_output=True,text=True,check=True)
    assert not fonts.stderr,fonts.stderr
    assert all(line.split()[-5]=='yes' for line in fonts.stdout.splitlines()[2:])
    info=subprocess.check_output(['pdfinfo',str(stem.with_suffix('.pdf'))],text=True)
    pages=int(re.search(r'Pages:\s+(\d+)',info)[1])
    assert pages==10,f'Unexpected page count: {pages}'
    assets.update([stem.with_suffix('.tex'),stem.with_suffix('.pdf')])
    protect()
    (OUT/'document_validation.json').write_text(json.dumps(dict(status='PASS',pages=pages,source_assets=10,
        all_fonts_embedded=True,sha256={str(p):old.sha(p) for p in sorted(assets)}),indent=2)+'\n')
    print('PASS: 10-page figure-only portrait list compiled twice; exact inputs and embedded fonts verified.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--document-only',action='store_true')
    parser.add_argument('--layout-only',action='store_true',help='Rebuild only the three revised SI layouts')
    parser.add_argument('--wet-bulb-only',action='store_true',help='Rebuild only the ERA5/RAMIP S6 figure')
    parser.add_argument('--native-figure', choices=('fig01_observed', 'fig02_ramip'))
    args=parser.parse_args()
    if args.native_figure:
        original_observation_and_ramip(args.native_figure)
    elif args.wet_bulb_only:
        rebuild_wet_bulb()
        compile_document()
    else:
        if not args.document_only:
            main(args.layout_only)
        compile_document()
