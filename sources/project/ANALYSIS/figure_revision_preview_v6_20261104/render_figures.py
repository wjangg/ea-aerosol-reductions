"""Local figure proof, regenerated from the approved renderers and numerical inputs."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-figures-20261104-mpl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
A = HERE.parent
MODEL = A / "research_reanalysis_20260921"
POSTER = A / "agu26_poster_20261102"
COLORS = dict(CO2="#E69F00", BCSO2="black", BC="#1E90FF", SO2="#DC143C", BCSO2_SST="#2CA02C")
LABELS = dict(CO2=r"$\Delta$(CO$_2$)", BCSO2=r"$\Delta$(BC+SO$_2$)",
              BC=r"$\Delta$(BC)", SO2=r"$\Delta$(SO$_2$)",
              BCSO2_SST=r"$\Delta$(BC+SO$_2$+$\Delta$SST)")
RC = {"font.family": "DejaVu Sans", "font.size": 11, "mathtext.default": "regular",
      "pdf.fonttype": 42, "text.color": "black", "axes.labelcolor": "black",
      "xtick.color": "black", "ytick.color": "black", "axes.unicode_minus": True}
AUDIT = {"status": "RUNNING", "maps": [], "intervals": [], "figures": {}}
INPUTS = {}


def protect(path):
    path = Path(path)
    INPUTS[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, protect(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def rows(path):
    with protect(path).open() as stream:
        return list(csv.DictReader(stream))


def panel(ax, letter, title="", offset=-.08):
    ax.text(offset, 1.035, letter, transform=ax.transAxes, fontsize=14,
            weight="bold", va="bottom")
    if title:
        ax.set_title(title, fontsize=13, weight="bold", pad=8)


def save(fig, name, letters):
    fig.canvas.draw()
    inset_bounds = []
    renderer = fig.canvas.get_renderer()
    for parent in fig.axes:
        for child in parent.child_axes:
            if child.get_label() == "EA land mean":
                bounds = child.get_tightbbox(renderer)
                assert parent.bbox.contains(bounds.x0, bounds.y0) and parent.bbox.contains(bounds.x1, bounds.y1)
                inset_bounds.append(bounds.transformed(parent.transAxes.inverted()).bounds)
    for suffix, dpi in (("png", 190), ("pdf", 260)):
        fig.savefig(HERE / f"{name}.{suffix}", dpi=dpi, bbox_inches="tight", pad_inches=.09)
    AUDIT["figures"][name] = dict(panels=letters, size_inches=fig.get_size_inches().tolist(),
                                 mean_insets=len(inset_bounds), inset_bounds=inset_bounds)
    plt.close(fig)
    print(f"Rendered {name}", flush=True)


def figure1():
    # The poster's globe projects the physical fields; no existing image is read.
    sys.path.insert(0, str(POSTER))
    globe = module(POSTER / "render_v2.py", "proof_globe")
    protect(POSTER / "render.py")
    obs = []
    for path, period in ((POSTER / "era5_northern_land_1999_2011.npz", (1999, 2011)),
                         (A / "discussion_overview_20261028/global_globe/era5_global_physical_trends.npz", (2011, 2023))):
        with np.load(protect(path)) as data:
            np.testing.assert_array_equal(data["period"], period)
            obs.append(tuple(data[k].copy() for k in ("latitude", "longitude", "t", "q", "land")))
    coasts = globe.coastline_paths()
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(10, 6.6))
        globe_axes = []
        for i, (data, title) in enumerate(zip(obs, ("1999-2011", "2011-2023"))):
            globe.globe(fig, (80 + 420*i, 45, 380, 480), data, coasts)
            ax = fig.axes[-1]
            globe_axes.append(ax)
            for collection in ax.collections:
                collection.set_linewidth(.55)
            for line in ax.lines:
                line.set_linewidth(1.15)
            for patch in ax.patches:
                patch.set_linewidth(.75)
            panel(ax, "ab"[i], title, offset=.02)
        fig.canvas.draw()
        globe_bottoms = [globe.equator_boundary().transformed(gax.transData).get_extents().y0
                         for gax in globe_axes]
        key_bottom = fig.transFigure.inverted().transform((0, globe_bottoms[0]))[1]
        key = fig.add_axes([.4572, key_bottom, .0456, .0456*10/6.6])
        xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 151), np.linspace(-1.5, 1.5, 151))
        key.imshow(globe.colour(xx, yy, False), extent=(-1.5, 1.5, -1.5, 1.5), origin="lower")
        key.axvline(0, color=".35", lw=.5)
        key.axhline(0, color=".35", lw=.5)
        key.set(xticks=[-1.5, 0, 1.5], yticks=[-1.5, 0, 1.5])
        key.tick_params(labelsize=6, length=2, pad=1)
        key.set_xlabel(r"$T_{2m}$"+"\n"+r"[K decade$^{-1}$]", fontsize=6, labelpad=1)
        key.set_ylabel(r"$q_{2m}$"+"\n"+r"[g kg$^{-1}$ decade$^{-1}$]", fontsize=6, labelpad=1)
        key.yaxis.tick_right()
        key.yaxis.set_label_position("right")
        key.yaxis.set_label_coords(1.56, -.1)

        aod_color, co2_color, hh_color = "#1E90FF", "black", "#E34B3F"
        ax = fig.add_axes([.08, .105, .80, .27])
        ax.axvspan(2011, 2023, color="#F7EBC5", alpha=.75, lw=0, zorder=0)
        ax.axvline(2011, color="#B4A275", lw=.8, ls="--", zorder=0)
        aod = rows(A / "aod_land_sensitivity_20261021/annual_aod.csv")
        handles = []
        for dataset, style in (("MERRA-2", "-"), ("MODIS", "--")):
            use = [r for r in aod if r["dataset"] == dataset and r["mask"] == "land" and 1999 <= int(r["year"]) <= 2023]
            years = np.array([int(r["year"]) for r in use])
            np.testing.assert_array_equal(years, np.arange(1999 if dataset == "MERRA-2" else 2005, 2024))
            line, = ax.plot(years, [float(r["aod"]) for r in use], style, color=aod_color,
                            lw=2.5, label=f"{dataset} AOD")
            handles.append(line)
        ax.set(xlim=(1998.6, 2023.4), xticks=[1999, 2005, 2011, 2017, 2023],
               ylim=(.12, .56), yticks=[.2, .3, .4, .5], xlabel="Year")
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_color(aod_color)
        ax.tick_params(axis="y", colors=aod_color)
        ax.yaxis.label.set_color(aod_color)
        co2 = ax.twinx()
        trace = [r for r in rows(A / "input_validation_baseline/tables/co2_timeseries.csv")
                 if r["source"] == "NOAA" and 1999 <= int(r["year"]) <= 2023]
        np.testing.assert_array_equal([int(r["year"]) for r in trace], np.arange(2000, 2024))
        line, = co2.plot([int(r["year"]) for r in trace], [float(r["mean"]) for r in trace],
                         color=co2_color, lw=2.2, label=r"CO$_2$")
        handles.append(line)
        co2.set(ylim=(365, 440), yticks=[370, 390, 410, 430])
        co2.text(1, 1.045, "[ppm]", transform=co2.transAxes, ha="center", fontsize=9, color=co2_color)
        co2.tick_params(axis="y", colors=co2_color)
        co2.yaxis.label.set_color(co2_color)
        for side in ("top", "left", "bottom"):
            co2.spines[side].set_visible(False)
        co2.spines["right"].set_color(co2_color)
        hh = ax.twinx()
        hh.spines["right"].set_position(("outward", 44))
        with np.load(protect(A / "part1_compound/fig4panel_data.npz")) as data:
            take = (data["yr_hh"] >= 1999) & (data["yr_hh"] <= 2023)
            years, values = data["yr_hh"][take], data["ts_hh"][take]
            np.testing.assert_array_equal(years, np.arange(1999, 2024))
            line, = hh.plot(years, values, "o-", color=hh_color, lw=2.2, ms=4,
                            label="Hot-humid frequency")
            np.testing.assert_array_equal(line.get_ydata(), values)
        handles.append(line)
        hh.set(ylim=(0, 1), yticks=[0, .2, .4, .6, .8])
        hh.text(1 + 44/(72*10*.80), 1.045, "[months/JJA]", transform=hh.transAxes,
                ha="center", fontsize=8.5, color=hh_color)
        hh.tick_params(axis="y", colors=hh_color)
        hh.yaxis.label.set_color(hh_color)
        for side in ("top", "left", "bottom"):
            hh.spines[side].set_visible(False)
        hh.spines["right"].set_color(hh_color)
        legend = ax.legend(handles=handles, loc="upper left", ncol=4,
                  frameon=False, prop={"size": 9.5, "style": "italic"},
                  handlelength=2.1, columnspacing=1.2, borderaxespad=.65)
        panel(ax, "c", offset=-.08)
        fig.canvas.draw()
        boundary = sum((globe_axes[0].get_position().x1, globe_axes[1].get_position().x0))/2
        split = fig.transFigure.inverted().transform(ax.transData.transform((2011, 0)))[0]
        np.testing.assert_allclose(boundary, split, atol=1e-12, rtol=0)
        np.testing.assert_allclose(key.bbox.y0, globe_bottoms, atol=1e-10, rtol=0)
        key_display_bounds = key.get_tightbbox(fig.canvas.get_renderer())
        key_bounds = key_display_bounds.transformed(fig.transFigure.inverted())
        assert key_bounds.y0 > ax.get_position().y1
        np.testing.assert_allclose(key.get_position().x0+key.get_position().width/2, split, atol=1e-12, rtol=0)
        key_parts = [key.bbox] + [label.get_window_extent(fig.canvas.get_renderer())
                     for label in [key.xaxis.label, key.yaxis.label, *key.get_xticklabels(), *key.get_yticklabels()]]
        assert all(not globe.equator_boundary().transformed(gax.transData).intersects_bbox(bounds)
                   for gax in globe_axes for bounds in key_parts), "Matrix or labels overlap a globe"
        bounds = legend.get_window_extent(fig.canvas.get_renderer())
        assert ax.bbox.contains(bounds.x0, bounds.y0) and ax.bbox.contains(bounds.x1, bounds.y1)
        assert all(label.get_fontstyle() == "italic" for label in legend.get_texts())
        assert not any(axis.get_ylabel() for axis in (ax, co2, hh))
        AUDIT["figure1"] = dict(periods=[[1999, 2011], [2011, 2023]], aod_window=[1999, 2023],
                               co2_window=[2000, 2023], frequency_window=[1999, 2023],
                               shading="2011-2023 analysis period, not breakpoint confidence interval",
                               bivariate_ranges=[1.5, 1.5], series_axes=3,
                               globe_boundary_x=boundary, year_2011_x=split,
                               matrix_location="between the globes, color square bottom aligned with both globe bottoms",
                               matrix_bottom_aligned=True,
                               matrix_clear_of_globes=True,
                               legend_inside=True, legend_italic=True,
                               colors=dict(aod=aod_color, co2=co2_color, hot_humid=hh_color))
        save(fig, "fig01_observed", "abc")


def figure2():
    # Run the unchanged four-panel renderer, redirecting only its local outputs.
    renderer = module(A / "fig2_outline_revision_20261023/render.py", "proof_fig2")
    renderer.HERE = HERE
    renderer.main()
    (HERE / "validation.json").rename(HERE / "fig2_validation.json")
    AUDIT["figures"]["fig02_ramip"] = dict(panels="abcd", unchanged_four_panel_layout=True)


def summaries():
    result = {}
    for path in (MODEL / "03_climate_response/response_summary.csv", MODEL / "02_chem_radiation/radiation_summary.csv"):
        for row in rows(path):
            if row["region"] == "ea_land" and row["season"] == "JJA":
                result[row["metric"], row["contrast"].removesuffix("-CTRLNS")] = row
    for row in rows(A / "feedback_followup_20261020/A3/summary.csv"):
        if row["metric"] == "clear":
            result["clear", row["experiment"]] = row
    return result


def estimate(ax, summary, metric, case, y, panel_name, compact=False):
    row = summary[metric, case]
    mean, low, high, p = [float(row[k]) for k in ("difference", "ci95_low", "ci95_high", "p")]
    assert int(row["n_case"]) == 20
    artist = ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt="o", color=COLORS[case],
                        mfc=COLORS[case] if p < .05 else "white", ms=3.5 if compact else 6.4,
                        mew=.9 if compact else 1.35, lw=.9 if compact else 1.35,
                        capsize=1.8 if compact else 3, zorder=3)
    np.testing.assert_allclose(artist.lines[0].get_xdata(orig=False), [mean], rtol=0, atol=0)
    np.testing.assert_allclose(artist.lines[2][0].get_segments()[0][:, 0], [low, high], rtol=0, atol=1e-12)
    AUDIT["intervals"].append(dict(panel=panel_name, metric=metric, case=case, mean=mean,
                                   low=low, high=high, p=p, method="Welch, 20 annual JJA means"))


def mean_inset(parent, summary, metric, cases, name):
    # Southeast ocean space keeps the means beside the maps without covering mainland results.
    ax = parent.inset_axes([.755, .18, .215, .22])
    ax.set_label("EA land mean")
    for i, case in enumerate(cases):
        estimate(ax, summary, metric, case, i, name, compact=True)
    ax.axvline(0, color=".6", lw=.5, zorder=0)
    ax.set(ylim=(len(cases)-.5, -.5), yticks=[])
    ax.set_xlabel("[K]" if metric == "tas" else r"[g kg$^{-1}$]", fontsize=6.5, labelpad=1)
    ax.set_title("EA land mean", fontsize=6.5, pad=2)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(.6)
    ax.tick_params(axis="x", labelsize=6.5, length=2, pad=1)
    ax.margins(x=.14)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=2))
    return ax


def grims_fields():
    native = module(A / "kms_poster_sst_20261005/render.py", "proof_native_grims")
    protect(Path(native.r.__file__))
    climate = module(MODEL / "03_climate_response/climate_response.py", "proof_climate")
    index = json.loads(protect(MODEL / "01_data_qc/grims_cache_index.json").read_text())["entries"]
    cache_stats = {r["path"]: (Path(r["path"]).stat().st_size, Path(r["path"]).stat().st_mtime_ns) for r in index}
    maps, reference, _, _ = climate.load_climate_data()
    result = {}
    with np.load(protect(POSTER / "grims_five_cases_2015_2034.npz")) as old:
        for case in COLORS:
            for j, key in enumerate(("tas", "huss")):
                difference, pvalue = native.r.style.map_difference(maps[case][key], maps["CTRLNS"][key])
                np.testing.assert_allclose(difference, old[case][j], atol=1e-9, rtol=0)
                result[case, key] = difference, pvalue
    mask = native.r.style.grid_masks(reference["lat"], reference["lon"], reference["land"])["ea_land"]
    weights = np.cos(np.deg2rad(reference["lat"]))[:, None] * np.ones((1, len(reference["lon"])))
    summary = summaries()
    for case, key in result:
        checked = native.r.style.welch_result(
            [native.r.style.area_mean(f, weights, mask) for f in maps[case][key]],
            [native.r.style.area_mean(f, weights, mask) for f in maps["CTRLNS"][key]])
        expected = summary[key, case]
        np.testing.assert_allclose([checked["mean"], checked["mean"]-checked["ci95_half"],
                                   checked["mean"]+checked["ci95_half"], checked["p"]],
                                  [float(expected[k]) for k in ("difference", "ci95_low", "ci95_high", "p")],
                                  atol=1e-9, rtol=0)
    assert cache_stats == {p: (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in cache_stats}
    AUDIT["climate_checks"] = dict(caches=len(cache_stats), years=[2015, 2034],
                                   ten_fields_match_existing_maps=True, ten_regional_statistics_match=True)
    return native.r, reference, result, summary


def climate_map(fig, rect, r, ref, fields, case, key, letter, title="", left=True, bottom=True, box=False):
    lat, lon, land = ref["lat"], ref["lon"], ref["land"].astype(bool)
    difference, pvalue = fields[case, key]
    _, _, cmap_name, levels, ticks, _ = r.ROWS[key]
    cmap = r.BUBR if cmap_name == "BuBr" else plt.get_cmap(cmap_name)
    norm = r.style.BoundaryNorm(levels, cmap.N, extend="both")
    pr = r.ccrs.PlateCarree()
    ax = fig.add_axes(rect, projection=pr)
    ax.set_anchor("N")
    plotted = np.where(land, difference, np.nan)
    image = ax.pcolormesh(lon, lat, plotted, cmap=cmap, norm=norm, shading="auto", transform=pr, rasterized=True)
    np.testing.assert_array_equal(np.ma.filled(image.get_array(), np.nan).ravel(), plotted.ravel())
    lon2, lat2 = np.meshgrid(lon, lat)
    significant = (pvalue < .05) & np.isfinite(plotted)
    dots = ax.scatter(lon2[significant], lat2[significant], s=1, color="black", alpha=.45,
                      linewidths=0, transform=pr, rasterized=True)
    np.testing.assert_array_equal(dots.get_offsets(), np.column_stack((lon2[significant], lat2[significant])))
    ax.coastlines(linewidth=.55)
    if box:
        ax.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color="black", lw=.9, transform=pr)
    ax.set_extent([60, 168, 10, 63], crs=pr)
    ax.set_xticks([60, 90, 120, 150], crs=pr)
    ax.set_yticks([20, 40, 60], crs=pr)
    ax.xaxis.set_major_formatter(r.style.LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(r.style.LatitudeFormatter())
    ax.tick_params(labelsize=10, length=2.5, labelleft=left, labelbottom=bottom)
    panel(ax, letter, title)
    AUDIT["maps"].append(dict(panel=letter, case=case, metric=key, mask="land", cells_unchanged=True,
                              stippling_unchanged=True, levels=levels.tolist()))
    return ax, image, ticks


def colorbar(fig, rect, image, ticks, label=""):
    cb = fig.colorbar(image, cax=fig.add_axes(rect), orientation="horizontal", ticks=ticks, extend="both")
    cb.ax.tick_params(labelsize=10, length=2.5)
    if label:
        cb.set_label(label, fontsize=10, labelpad=3)


def figure3(r, ref, fields, summary):
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(9.4, 5.4))
        for j, key in enumerate(("tas", "huss")):
            x = .105 + .46*j
            for i, case in enumerate(("CO2", "BCSO2")):
                ax, image, ticks = climate_map(fig, [x, .59-.39*i, .39, .335], r, ref, fields,
                    case, key, "abcd"[2*i+j], r"$\mathbf{T_{2m}}$" if j == 0 and i == 0 else
                    (r"$\mathbf{q_{2m}}$" if i == 0 else ""), left=j == 0, bottom=i == 1, box=i == j == 0)
                if j == 0:
                    ax.text(-.22, .5, LABELS[case], transform=ax.transAxes, rotation=90,
                            va="center", ha="center", fontsize=12, color=COLORS[case], weight="bold")
            mean_inset(ax, summary, key, ("CO2", "BCSO2"), "fig3"+"cd"[j]+"_inset")
            colorbar(fig, [x, .115, .39, .014], image, ticks,
                     r"$\Delta T_{2m}$ [K]" if j == 0 else r"$\Delta q_{2m}$ [g kg$^{-1}$]")
        save(fig, "fig03_fixed_sst", "abcd")


def response_panel(ax, summary, metrics, metric_labels, cases, letter, title, figure="fig4"):
    offsets = np.linspace(-.25, .25, len(cases)) if len(cases) > 1 else [0]
    for i, metric in enumerate(metrics):
        for off, case in zip(offsets, cases):
            estimate(ax, summary, metric, case, i+off, figure+letter)
    ax.axvline(0, color=".6", lw=.7, zorder=0)
    unit = "K" if metrics == ("tas",) else (r"g kg$^{-1}$" if metrics == ("huss",) else r"W m$^{-2}$")
    ax.set(yticks=range(len(metrics)), yticklabels=metric_labels,
           ylim=(len(metrics)-.5, -.5), xlabel=unit)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=.12)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    panel(ax, letter, title, offset=-.16)


def figure4(summary):
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(10.2, 6.5))
        a = fig.add_axes([.17, .61, .31, .29])
        b = fig.add_axes([.65, .61, .31, .29])
        c = fig.add_axes([.17, .12, .31, .27])
        d = fig.add_axes([.65, .12, .31, .27])
        response_panel(a, summary, ("irf_toa", "atmabs", "irf_sfc"),
                       (r"TOA $\Delta$DRE", "Atmospheric\nabsorption", r"Surface $\Delta$DRE"),
                       ("BCSO2", "BC", "SO2"), "a", "Aerosol SW radiative effects")
        for y in (.5, 1.5):
            a.axhline(y, color=".68", lw=.85, ls=(0, (5, 3)), zorder=1)
        cases = ("CO2", "BCSO2", "BC", "SO2")
        response_panel(b, summary, ("swnet",), ("",), cases, "b", "Net surface SW (all sky)")
        response_panel(c, summary, ("hfss",), ("",), cases, "c", "Sensible heat")
        response_panel(d, summary, ("tas",), ("",), ("BC", "SO2"), "d", r"$\mathbf{T_{2m}}$")
        legend = fig.legend(handles=[Line2D([], [], color=COLORS[k], marker="o", linestyle="-", lw=1.6,
                                          markersize=6, label=LABELS[k]) for k in cases],
                   loc="center", bbox_to_anchor=(.56, .49), ncol=4, frameon=False,
                   fontsize=10.5, columnspacing=2.0, handlelength=2.6, numpoints=1)
        fig.canvas.draw()
        for top, bottom in ((a, c), (b, d)):
            np.testing.assert_allclose([top.get_position().x0, top.get_position().width],
                                       [bottom.get_position().x0, bottom.get_position().width], rtol=0, atol=0)
        legend_box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        assert c.get_position().y1 < legend_box.y0 < legend_box.y1 < a.get_position().y0
        assert all(h.get_linestyle() == "-" and h.get_marker() == "o" for h in legend.legend_handles)
        AUDIT["figure4"] = dict(aligned_columns=True, legend_between_rows=True,
                                legend_symbols="line-circle-line",
                                variable_separators=[.5, 1.5],
                                common_encoding="horizontal estimates, experiment colors, consistent case order")
        save(fig, "fig04_radiation_energy", "abcd")


def figure5(r, ref, fields, summary):
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(9.4, 5.9))
        cases = ("BCSO2", "BC", "SO2")
        for j, (metric, title) in enumerate((("huss", r"$\mathbf{q_{2m}}$"),
                                            ("hfls", "Latent heat"))):
            ax = fig.add_axes([.105+.46*j, .72, .39, .19])
            response_panel(ax, summary, (metric,), ("",), cases, "ab"[j], title, figure="fig5")
        fig.legend(handles=[Line2D([], [], color=COLORS[k], marker="o", lw=1.35, label=LABELS[k])
                            for k in cases], loc="center", bbox_to_anchor=(.53, .59),
                   ncol=3, frameon=False, fontsize=10, columnspacing=2.0, handlelength=2)
        fig.text(.53, .535, LABELS["BCSO2_SST"], ha="center", fontsize=12,
                 weight="bold", color=COLORS["BCSO2_SST"])
        for j, key in enumerate(("tas", "huss")):
            x = .105+.46*j
            ax, image, ticks = climate_map(fig, [x, .15, .39, .31], r, ref, fields, "BCSO2_SST", key,
                "cd"[j], r"$\mathbf{T_{2m}}$" if j == 0 else r"$\mathbf{q_{2m}}$", left=j == 0, box=j == 0)
            ax.title.set_color(COLORS["BCSO2_SST"])
            mean_inset(ax, summary, key, ("BCSO2", "BCSO2_SST"), "fig5"+"cd"[j]+"_inset")
            colorbar(fig, [x, .071, .39, .013], image, ticks,
                     r"$\Delta T_{2m}$ [K]" if j == 0 else r"$\Delta q_{2m}$ [g kg$^{-1}$]")
        save(fig, "fig05_humidity_sst", "abcd")


def supplementary_aod():
    from cartopy import feature as cfeature

    sys.path.insert(0, str(A / "part1_compound"))
    original = module(A / "part1_compound/fig_part1_compound_4panel.py", "proof_observed_source")
    with np.load(protect(A / "part1_compound/fig4panel_data.npz")) as saved:
        data = {key: saved[key].copy() for key in saved.files}
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(7, 4))
        ax = fig.add_axes([.09, .14, .77, .73], projection=original.PR)
        cax = fig.add_axes([.89, .17, .025, .67])
        # Load the coastline CRS before the first draw, including standalone renders.
        cfeature.COASTLINE.geometries()
        # Keep the original top margin when the map is exported without a panel label.
        original.draw_aod_map(fig, ax, cax, data, " ")
        for line in list(ax.lines):
            line.remove()
        save(fig, "supp_observed_aod", "")


def main():
    figure1()
    figure2()
    print("Loading the existing validated GRIMs caches", flush=True)
    r, ref, fields, summary = grims_fields()
    figure3(r, ref, fields, summary)
    figure4(summary)
    figure5(r, ref, fields, summary)
    supplementary_aod()
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha for path, sha in INPUTS.items())
    assert [(r["case"], r["metric"]) for r in AUDIT["maps"]].count(("BCSO2", "huss")) == 1
    assert all(AUDIT["figures"][name]["mean_insets"] == 2 for name in ("fig03_fixed_sst", "fig05_humidity_sst"))
    AUDIT.update(status="PASS", inputs_unchanged=True, source_sha256=INPUTS,
                 overlays_on_existing_images=False, overleaf_push=False)
    (HERE / "validation.json").write_text(json.dumps(AUDIT, indent=2)+"\n")
    print("PASS: numerical inputs, grid fields, stippling, intervals and layout checks passed.", flush=True)


if __name__ == "__main__":
    main()
