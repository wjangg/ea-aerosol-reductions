"""Local Figure 3/4 proofs with a shared map key and a common experiment order."""
from draw_proofs import OUT, aligned, cross, export, np, paper, plt, source, style
from matplotlib.ticker import MaxNLocator

CASES = ("CO2", "BCSO2", "BC", "SO2", "BCSO2_SST")


def shared_matrix(ax):
    key = cross.matrix_axes(ax, [.800, .118, .175, .175*108/53])
    # Draw the widest interval first to keep the nearly coincident q means visible.
    for case, marker, size, width in (("BCSO2_SST", "s", 4.5, 1.70),
                                      ("BCSO2", "^", 3.8, .95),
                                      ("CO2", "o", 3.9, 1.15)):
        rows = [source.summary[metric, case] for metric in ("tas", "huss")]
        mean, low, high = [np.array([float(row[k]) for row in rows])
                           for k in ("difference", "ci95_low", "ci95_high")]
        color = paper.COLORS[case]
        bars = key.errorbar(*mean, xerr=[[mean[0]-low[0]], [high[0]-mean[0]]],
                            yerr=[[mean[1]-low[1]], [high[1]-mean[1]]], fmt="none",
                            ecolor=color, elinewidth=width, capsize=2.2, capthick=1.0, zorder=4)
        for dimension, lines in enumerate(bars.lines[2]):
            np.testing.assert_allclose(lines.get_segments()[0][:, dimension],
                                       [low[dimension], high[dimension]])
            limits = [key.get_xlim(), key.get_ylim()][dimension]
            assert limits[0] < low[dimension] < high[dimension] < limits[1]
        point, = key.plot(*mean, marker=marker, ms=size, linestyle="none",
                          mfc=color, mec=color if marker == "^" else "white",
                          mew=.55, zorder=7)
        np.testing.assert_allclose([point.get_xdata()[0], point.get_ydata()[0]], mean)
    return key


def figure3():
    fields = source.fields(include_pvalues=True)
    fig = plt.figure(figsize=(5.50, 8.65))
    axes = []
    for letter, case, bottom in zip("abc", ("CO2", "BCSO2", "BCSO2_SST"), (5.94, 3.17, .40)):
        rect = aligned.rect(fig, .59, bottom, 4.74, 4.74*53/108)
        ax = style.map_panel(fig, rect, case, fields[case][1], letter, left=True, directional_hatching=True)
        ax.tick_params(axis="x", labelbottom=(letter == "c"))
        assert ax.get_title() == paper.LABELS[case] and ax.title.get_color() == paper.COLORS[case]
        if letter == "a":
            key = shared_matrix(ax)
        axes.append(ax)
    fig.canvas.draw()
    assert [len(ax.child_axes) for ax in axes] == [1, 0, 0]
    for ax in axes:
        np.testing.assert_allclose(ax.bbox.size, axes[0].bbox.size)
    bounds = key.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    fig.savefig(OUT / "fig03_filled_matrix_detail.png", bbox_inches=bounds.padded(.04),
                dpi=360, facecolor="white")
    export(fig, "fig03_filled_markers")


def figure4():
    panels = (
        (("irf_toa", "irf_sfc"), "Aerosol SW DRE"),
        (("swnet",), "Net surface SW (all sky)"),
        (("hfls",), "Latent heat"),
        (("huss",), r"$\mathbf{q_{2m}}$"),
    )
    summary = paper.summaries()
    fig = plt.figure(figsize=(9.65, 5.15))
    axes = []
    for i, (metrics, title) in enumerate(panels):
        row, col = divmod(i, 2)
        y, h = ((2.85, 1.79), (.94, 1.06))[row]
        ax = fig.add_axes(aligned.rect(fig, (1.09, 5.90)[col], y, 3.54, h))
        for group, metric in enumerate(metrics):
            for pos, case in enumerate(CASES):
                paper.estimate(ax, summary, metric, case, group*6+pos, "fig4"+"abcd"[i])
        ax.axvline(0, color=".6", lw=.7, zorder=0)
        if i == 0:
            ax.axhline(5, color=".68", lw=.85, ls=(0, (5, 3)), zorder=1)
            ax.set(yticks=[2, 8], yticklabels=[r"TOA $\Delta$DRE", r"Surface $\Delta$DRE"], ylim=(10.7, -.7))
        else:
            ax.set(yticks=[], ylim=(4.55, -.55))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(labelsize=10)
        ax.set_xlabel(r"g kg$^{-1}$" if metrics == ("huss",) else r"W m$^{-2}$", fontsize=10.5)
        ax.margins(x=.12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        paper.panel(ax, "abcd"[i], title, offset=-.16)
        for container, (metric, case) in zip(ax.containers, ((m, c) for m in metrics for c in CASES), strict=True):
            data = summary[metric, case]
            line = container.lines[0]
            assert line.get_color() == paper.COLORS[case]
            assert line.get_markerfacecolor() == (paper.COLORS[case] if float(data["p"]) < .05 else "white")
            low, high = container.lines[2][0].get_segments()[0][:, 0]
            assert ax.get_xlim()[0] < low < high < ax.get_xlim()[1]
        axes.append(ax)
    legend = fig.legend(handles=[style.circle_key(c) for c in CASES], loc="lower center",
                        bbox_to_anchor=(.535, .004), ncol=5, frameon=False, fontsize=10,
                        columnspacing=1.8, handlelength=2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert [len(ax.containers) for ax in axes] == [10, 5, 5, 5]
    for top, bottom in zip(axes[:2], axes[2:]):
        assert top.get_tightbbox(renderer).y0 > bottom.get_tightbbox(renderer).y1 + 2
        assert bottom.get_tightbbox(renderer).y0 > legend.get_window_extent(renderer).y1 + 2
    for ax in axes:
        assert all(fig.bbox.contains(*point) for point in ax.get_tightbbox(renderer).get_points())
    export(fig, "fig04_five_cases")


if __name__ == "__main__":
    with plt.rc_context(paper.RC):
        figure3()
        figure4()
