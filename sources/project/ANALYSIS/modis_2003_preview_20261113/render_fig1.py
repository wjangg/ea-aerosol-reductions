"""MODIS-only Figure 1 preview using recalculated 2003-2023 land means."""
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
        # Raise the key slightly within the Pacific of panel a, keeping its size.
        key_center = fig.transFigure.inverted().transform(
            globe_axes[0].transData.transform(globe.forward(165, 27)))
        key_width = .05
        key_center[0] += (.065-key_width)/2  # Keep the previous right edge over the Pacific.
        key_height = key_width*10/6.6
        key = fig.add_axes([key_center[0]-key_width/2,
                            key_center[1]-key_height/2, key_width, key_height])
        # Match the Figure 2 matrix styling while retaining Figure 1's scale.
        protect(A / "part1_compound/fig_part1_ramip_4panel.py")
        xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 120), np.linspace(-1.5, 1.5, 120))
        key.imshow(globe.colour(xx, yy, False), extent=(-1.5, 1.5, -1.5, 1.5), origin="lower")
        edges = globe.ramip_palette._band_edges_from(
            globe.ramip_palette.N_LEVELS, globe.ramip_palette.BAND_EDGES)
        for edge in edges:
            if edge == 0:
                continue
            for sign in (1, -1):
                key.axvline(sign*edge*1.5, color="k", lw=.3, alpha=.5)
                key.axhline(sign*edge*1.5, color="k", lw=.3, alpha=.5)
        key.axvline(0, color="k", lw=.5)
        key.axhline(0, color="k", lw=.5)
        key.set(xticks=[-1.5, 0, 1.5], yticks=[-1.5, 0, 1.5])
        key.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}"))
        key.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:g}"))
        key.tick_params(labelsize=6, length=2, pad=1.5)
        key.set_xlabel("[K/decade]", fontsize=8, labelpad=1)
        key.set_ylabel(r"[g kg$^{-1}$/decade]", fontsize=8, labelpad=1)
        for spine in key.spines.values():
            spine.set_linewidth(.8)
        for x, y, label in ((.75, .75, "Hot\nHumid"),
                            (-.75, .75, "Cool\nHumid"),
                            (-.75, -.75, "Cool\nDry"),
                            (.75, -.75, "Hot\nDry")):
            key.text(x, y, label, ha="center", va="center", fontsize=5.5,
                     fontweight="bold", fontfamily="Nimbus Sans")
        for label in [*key.get_xticklabels(), *key.get_yticklabels(),
                      key.xaxis.label, key.yaxis.label]:
            label.set_fontfamily("Nimbus Sans")
        key.patch.set_alpha(0)

        aod_color, co2_color, hh_color = "#1E90FF", "black", "#E34B3F"
        ax = fig.add_axes([.08, .155, .80, .27])
        ax.axvspan(2011, 2023, color="#F7EBC5", alpha=.75, lw=0, zorder=0)
        ax.axvline(2011, color="#B4A275", lw=.8, ls="--", zorder=0)
        aod = rows(HERE / "annual_aod.csv")
        handles = []
        for dataset, style in (("MODIS", "-"),):
            use = [r for r in aod if r["dataset"] == dataset and r["mask"] == "land" and 1999 <= int(r["year"]) <= 2023]
            years = np.array([int(r["year"]) for r in use])
            np.testing.assert_array_equal(years, np.arange(2003, 2024))
            line, = ax.plot(years, [float(r["aod"]) for r in use], style, color=aod_color,
                            lw=2.5, label="AOD")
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
        legend = ax.legend(handles=handles, loc="upper left", ncol=3,
                  frameon=False, prop={"size": 9.5, "style": "italic"},
                  handlelength=2.1, columnspacing=1.2, borderaxespad=.65)
        panel(ax, "c", offset=-.08)
        fig.canvas.draw()
        boundary = sum((globe_axes[0].get_position().x1, globe_axes[1].get_position().x0))/2
        split = fig.transFigure.inverted().transform(ax.transData.transform((2011, 0)))[0]
        np.testing.assert_allclose(boundary, split, atol=1e-12, rtol=0)
        key_bounds = key.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        assert key_bounds.y0 > ax.get_position().y1
        assert globe.equator_boundary().contains_point(globe.forward(165, 27))
        np.testing.assert_allclose(key.bbox.width, key.bbox.height, atol=1e-10, rtol=0)
        bounds = legend.get_window_extent(fig.canvas.get_renderer())
        assert ax.bbox.contains(bounds.x0, bounds.y0) and ax.bbox.contains(bounds.x1, bounds.y1)
        assert all(label.get_fontstyle() == "italic" for label in legend.get_texts())
        assert not any(axis.get_ylabel() for axis in (ax, co2, hh))
        AUDIT["figure1"] = dict(periods=[[1999, 2011], [2011, 2023]], aod_window=[2003, 2023],
                               co2_window=[2000, 2023], frequency_window=[1999, 2023],
                               shading="2011-2023 analysis period, not breakpoint confidence interval",
                               bivariate_ranges=[1.5, 1.5], series_axes=3,
                               globe_boundary_x=boundary, year_2011_x=split,
                               matrix_location="panel a Pacific, right edge preserved from v12",
                               matrix_anchor_lon_lat=[165, 27],
                               matrix_center_figure=key_center.tolist(),
                               matrix_width_ratio_to_v6=key_width/.0456,
                               matrix_tick_fontsize=6, matrix_label_fontsize=8,
                               matrix_quadrant_fontsize=5.5, matrix_label_backgrounds=False,
                               matrix_style="Figure 2 quadrant labels, band grid, left y-axis, unit-only labels",
                               matrix_labels_single_line=True,
                               panel_c_bounds=ax.get_position().bounds,
                               legend_inside=True, legend_italic=True,
                               colors=dict(aod=aod_color, co2=co2_color, hot_humid=hh_color))
        save(fig, "fig01_observed", "abc")


if __name__ == "__main__":
    figure1()
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha for path, sha in INPUTS.items())
    AUDIT.update(status="PASS", inputs_unchanged=True, source_sha256=INPUTS,
                 overlays_on_existing_images=False, overleaf_push=False)
    (HERE / "validation.json").write_text(json.dumps(AUDIT, indent=2)+"\n")
    print("PASS: MODIS-only 2003-2023 preview; original inputs and other series preserved.", flush=True)
