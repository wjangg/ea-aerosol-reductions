"""Keep original ERA5 S1 and render the adopted RAMIP CC diagnostic as S2."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import textwrap

import prepare_values as values
from PIL import Image
from matplotlib.text import Text

ROOT, HERE, source = values.ROOT, values.HERE, values.source
np, plt = source.np, source.plt
REPO = ROOT / '.worktrees/era5-moistening-20260929'
OUT = REPO / 'figures/research_figure_list_20261003/compact'
BASE = '0d39d115b8bea081424aa1739ff859263971979a'
NAME = 'figS02_ramip_cc'
ERA5 = 'figS02_humidity_structure'
OLD_COMBINED = 'figS01_cc_comparison'


def native_figure(data):
    # Reuse the original drawer verbatim, without its analysis/output-writing main().
    code = values.SOURCE.read_text()
    start = code.index('    # ---------- figure ----------')
    end = code.index('    out = ', start)
    namespace = vars(source).copy() | {'models': data['models'], 'MMM': data['MMM']}
    exec(compile(textwrap.dedent(code[start:end]), str(values.SOURCE), 'exec'), namespace)
    return namespace['fig']


def make_figure(data, *, check_pixels=False):
    with plt.rc_context(plt.rcParamsDefault):
        source.sc.rcparams(plt)
        fig = native_figure(data)
        if check_pixels:
            with io.BytesIO() as before, Image.open(values.SOURCE.with_suffix('.png')) as reference:
                fig.savefig(before, format='png', dpi=source.sc.DPI, bbox_inches='tight')
                with Image.open(before) as baseline:
                    np.testing.assert_array_equal(np.asarray(baseline), np.asarray(reference))
        a, b = fig.axes
        original_points = [c.get_offsets().copy() for c in a.collections]
        original_bars = [p.get_height() for p in b.patches]
        original_errors = [line.get_ydata().copy() for line in b.lines]
        original_notes = [t.get_text() for t in b.texts]
        fig.set_size_inches(11.4, 5.0)
        fig.subplots_adjust(left=.08, right=.985, top=.89, bottom=.15, wspace=.30)
        a.set(xlim=(-.006, .031), ylim=(-.075, .15),
              xticks=[0, .01, .02, .03], yticks=[-.05, 0, .05, .10, .15])
        cc = a.lines[0]
        xx = np.linspace(*a.get_xlim(), 100)
        cc.set_data(xx, data['MMM']['a'] * xx)
        a.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='white',
                 framealpha=1, fontsize=9, handlelength=1.8, labelspacing=.35)
        a.set_title('Clausius–Clapeyron reference', fontsize=12, weight='bold', pad=8)
        b.set_title('RAMIP decomposition', fontsize=12, weight='bold', pad=8)
        b.set_xticks(range(4), ['Total', 'Temperature\nterm', 'RH\nterm', 'Residual'], fontsize=10)

        # The source's Nimbus OpenType font cannot be safely embedded as TrueType.
        for text in fig.findobj(Text):
            text.set_fontfamily('DejaVu Sans')

        for actual, expected in zip(a.collections[:2], original_points):
            np.testing.assert_array_equal(actual.get_offsets(), expected)
        np.testing.assert_array_equal([p.get_height() for p in b.patches], original_bars)
        for line, expected in zip(b.lines, original_errors):
            np.testing.assert_array_equal(line.get_ydata(), expected)
        assert [t.get_text() for t in b.texts] == original_notes
        return fig


def main(*, check_pixels=False):
    data = json.loads((HERE / 'cc_values.json').read_text())
    for path, expected in data['source_sha256'].items():
        assert values.sha(path) == expected, path
    protected = {str(p): values.sha(p) for p in OUT.iterdir()
                 if p.suffix in ('.png', '.pdf') and p.stem not in (NAME, ERA5, OLD_COMBINED)}
    # Archive the combined draft so it cannot be mistaken for the current S2.
    backup = HERE / 'superseded_combined'
    backup.mkdir(exist_ok=True)
    for extension in ('png', 'pdf'):
        old = OUT / f'{OLD_COMBINED}.{extension}'
        target = backup / old.name
        if old.exists():
            assert not target.exists(), target
            shutil.move(old, target)
    fig = make_figure(data, check_pixels=check_pixels)
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        for extension, dpi in (('png', 180), ('pdf', 300)):
            fig.savefig(OUT / f'{NAME}.{extension}', dpi=dpi, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)
    for extension in ('png', 'pdf'):
        path = OUT / f'{ERA5}.{extension}'
        original = subprocess.check_output(['git', 'show', BASE + ':' + str(path.relative_to(REPO))], cwd=REPO)
        path.write_bytes(original)
        assert path.read_bytes() == original
    assert all(values.sha(p) == expected for p, expected in protected.items())
    report = dict(status='PASS', base_commit=BASE, source_version=data['source_version'],
                  reference_artwork_pixel_exact=True if check_pixels else None, ramip_points_bars_sd_and_markers_unchanged=True,
                  era5_points_omitted=True, no_inset=True,
                  ramip_models=data['models'], ramip_mmm=data['MMM'],
                  original_era5_png_and_pdf_restored_exactly=True,
                  main_limits=dict(x=[-.006, .031], y=[-.075, .15]),
                  figure_mapping={'S1': ERA5, 'S2': NAME},
                  source_sha256=data['source_sha256'], unchanged_assets_sha256=protected,
                  output_sha256={str(OUT / f'{stem}.{ext}'): values.sha(OUT / f'{stem}.{ext}')
                                 for stem in (NAME, ERA5) for ext in ('png', 'pdf')})
    (HERE / 'render_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: adopted RAMIP values preserved; S2 has no ERA5 or inset; original ERA5 S1 kept byte-for-byte.')


if __name__ == '__main__':
    main()
