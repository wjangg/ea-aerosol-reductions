"""Draw local layout proofs using the manuscript maps and regional response estimates."""
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
STYLE = OUT.parent / "grims_bivariate_figures_20261115" / "manuscript_style"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-layout-review-mpl")
sys.path.insert(0, str(STYLE))
import aligned_preview as aligned
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator

cross, style, source = aligned.cross, aligned.p, aligned.src
paper, np, plt = cross.proof, aligned.np, aligned.plt


def export(fig, name):
    for extension, dpi in (("png", 170), ("pdf", 260)):
        fig.savefig(OUT / f"{name}.{extension}", dpi=dpi, facecolor="white")
    plt.close(fig)


def vertical_maps():
    fields = source.fields(include_pvalues=True)
    width, height = 5.50, 8.65
    map_width = 4.74
    map_height = map_width * 53 / 108
    fig = plt.figure(figsize=(width, height))
    axes, keys = [], []
    for letter, case, bottom in zip("abc", ("CO2", "BCSO2", "BCSO2_SST"), (5.94, 3.17, .40)):
        rect = aligned.rect(fig, .59, bottom, map_width, map_height)
        ax = style.map_panel(fig, rect, case, fields[case][1], letter,
                             left=True, directional_hatching=True)
        ax.tick_params(axis="x", labelbottom=(letter == "c"))
        axes.append(ax)
        if letter == "a":
            keys.append(cross.mean_on_key(ax, "CO2", "BCSO2", experiment_symbols=True, outlined=("CO2",)))
        if letter == "c":
            keys.append(cross.mean_on_key(ax, case, experiment_symbols=True, outlined=(case,)))
        directions = [c.get_segments() for c in ax.collections if isinstance(c, LineCollection)]
        assert len(directions) == 2
        for lines, sign in zip(directions, (1, -1)):
            delta = np.diff(lines, axis=1)[:, 0]
            assert (delta[:, 0] > 0).all() and (sign * delta[:, 1] > 0).all()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        np.testing.assert_allclose(ax.bbox.size / fig.dpi, [map_width, map_height])
        np.testing.assert_allclose(ax.get_extent(source.PR), [60, 168, 10, 63])
        np.testing.assert_allclose(ax.bbox.x0, axes[0].bbox.x0)
    for upper, lower in zip(axes, axes[1:]):
        assert upper.get_tightbbox(renderer).y0 > lower.get_tightbbox(renderer).y1
    np.testing.assert_allclose(keys[0].bbox.size, keys[1].bbox.size)
    export(fig, "fig03_vertical")


def regional_responses():
    fixed = ("CO2", "BCSO2", "BC", "SO2")
    species = ("BC", "SO2")
    aerosols = ("BCSO2", *species)
    with_sst = (*aerosols, "BCSO2_SST")
    panels = (
        (("irf_toa", "atmabs", "irf_sfc"), (r"TOA $\Delta$DRE", "Atmospheric\nabsorption", r"Surface $\Delta$DRE"),
         aerosols, "Aerosol SW radiative effects"),
        (("swnet",), ("",), fixed, "Net surface SW (all sky)"),
        (("hfss",), ("",), fixed, "Sensible heat"),
        (("hfls",), ("",), with_sst, "Latent heat"),
        (("tas",), ("",), species, r"$\mathbf{T_{2m}}$"),
        (("huss",), ("",), with_sst, r"$\mathbf{q_{2m}}$"),
    )
    summary = paper.summaries()
    fig = plt.figure(figsize=(9.65, 6.75))
    axes = []
    for i, (metrics, labels, cases, title) in enumerate(panels):
        row, col = divmod(i, 2)
        y, h = ((4.72, 1.52), (2.85, .94), (1.01, .94))[row]
        ax = fig.add_axes(aligned.rect(fig, (1.08, 5.90)[col], y, 3.54, h))
        letter = "abcdef"[i]
        if row == 0:
            paper.response_panel(ax, summary, metrics, labels, cases, letter, title)
        else:
            metric = metrics[0]
            legend_order = (*fixed, "BCSO2_SST")
            for case in cases:
                paper.estimate(ax, summary, metric, case, legend_order.index(case), "fig4"+letter)
            ax.axvline(0, color=".6", lw=.7, zorder=0)
            unit = {"hfss": r"W m$^{-2}$", "hfls": r"W m$^{-2}$", "tas": "K", "huss": r"g kg$^{-1}$"}[metric]
            ax.set(yticks=[], ylim=(4.55, -.55), xlabel=unit)
            ax.spines[["left", "top", "right"]].set_visible(False)
            ax.margins(x=.12)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            paper.panel(ax, letter, title, offset=-.16)
        ax.tick_params(labelsize=10)
        ax.xaxis.label.set_fontsize(10.5)
        if i == 1:
            ax.set_ylim(.39, -.39)
        elif i == 0:
            for separator in (.5, 1.5):
                ax.axhline(separator, color=".68", lw=.85, ls=(0, (5, 3)), zorder=1)
        if metrics in (("huss",), ("hfls",)):
            # Keep the published Fig. 5 horizontal scales when moving its two summaries.
            metric = metrics[0]
            ticks = [-.1, 0, .1, .2] if metric == "huss" else [-1.5, 0, 1.5, 3]
            lo = min(float(summary[metric, c]["ci95_low"]) for c in aerosols)
            hi = max(float(summary[metric, c]["ci95_high"]) for c in aerosols)
            margin = (hi - lo) * .12
            ax.set(xlim=(lo-margin, hi+margin), xticks=ticks)
        for container, (metric, case) in zip(ax.containers, ((m, c) for m in metrics for c in cases), strict=True):
            line = container.lines[0]
            expected = summary[metric, case]
            assert line.get_color() == paper.COLORS[case]
            assert line.get_markerfacecolor() == (paper.COLORS[case] if float(expected["p"]) < .05 else "white")
            low, high = container.lines[2][0].get_segments()[0][:, 0]
            assert ax.get_xlim()[0] < low < high < ax.get_xlim()[1]
        axes.append(ax)
    legend = fig.legend(handles=[style.circle_key(k) for k in (*fixed, "BCSO2_SST")],
                        loc="lower center", bbox_to_anchor=(.535, .005), ncol=5,
                        frameon=False, fontsize=10, columnspacing=1.8, handlelength=2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for i, ax in enumerate(axes):
        np.testing.assert_allclose(ax.bbox.x0, axes[i % 2].bbox.x0)
        np.testing.assert_allclose(ax.bbox.width, axes[0].bbox.width)
        if i >= 2:
            gap = axes[i-2].get_tightbbox(renderer).y0 - ax.get_tightbbox(renderer).y1
            assert gap > 2, (i, gap)
        assert fig.bbox.contains(*ax.get_tightbbox(renderer).get_points()[0])
        assert fig.bbox.contains(*ax.get_tightbbox(renderer).get_points()[1])
    for left, right in ((axes[2], axes[3]), (axes[4], axes[5])):
        def heights(ax):
            return {item.lines[0].get_color(): ax.transData.transform((0, item.lines[0].get_ydata()[0]))[1]
                    for item in ax.containers}
        lhs, rhs = heights(left), heights(right)
        for color in lhs.keys() & rhs.keys():
            np.testing.assert_allclose(lhs[color], rhs[color])
    assert legend.get_window_extent(renderer).y1 < min(ax.get_tightbbox(renderer).y0 for ax in axes[-2:])
    export(fig, "fig04_regional")


if __name__ == "__main__":
    with plt.rc_context(paper.RC):
        vertical_maps()
        regional_responses()
