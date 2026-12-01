#!/usr/bin/env python3
"""Isolated contourf preview using the approved 2026-09-16 map/forest layout.

Reads validated session-1 caches, checks session-3 regional results, and writes
only a new preview directory. No regridding, smoothing, or block bootstrap.
"""

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1]
OLD = ANALYSIS / "figure_list_refresh_20260916"
QC = HERE.parent / "01_data_qc"
SUMMARY = HERE.parent / "03_climate_response/response_summary.csv"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-contourf-preview-mpl")
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location("approved_figure_style", OLD / "run_refresh.py")
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
np, plt, ccrs = style.np, style.plt, style.ccrs
CASES = ("BCSO2", "CO2")


def read_inputs():
    index = json.loads((QC / "grims_cache_index.json").read_text())
    assert index["method_version"] == "session1-grims-monthly-v1"
    entries = {(row["experiment"], row["year"]): row for row in index["entries"]}
    data, sources = {}, []
    for case in ("CTRLNS", *CASES):
        annual = {key: [] for key in ("tas", "huss")}
        for year in range(2015, 2035):
            row = entries[case, year]
            assert row["status"] == "CREATED"
            path = Path(row["path"])
            sources.append({"path": str(path), "sha256": style.sha256(path)})
            with np.load(path, allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata_json"]))
                assert metadata["experiment"] == case and metadata["year"] == year
                assert metadata["method_version"] == "session1-grims-monthly-v1"
                np.testing.assert_array_equal(cache["months"], np.arange(1, 13))
                for key in ("lat", "lon", "land"):
                    if key not in data:
                        data[key] = cache[key].copy()
                    np.testing.assert_array_equal(cache[key], data[key])
                units = {key: value["units"] for key, value in metadata["variables"].items()}
                assert units["tas"] == "K" and units["huss"] == "kg kg-1"
                for key in annual:
                    values = cache[key][5:8].astype(float)
                    assert values.shape == (3, 94, 192) and np.isfinite(values).all()
                    if key == "huss":
                        values *= 1000.0
                    annual[key].append(values.mean(axis=0))
        for key in annual:
            data[f"{case}_{key}"] = np.stack(annual[key])
    assert np.all(np.diff(data["lat"]) < 0) and np.all(np.diff(data["lon"]) > 0)
    mask = style.grid_masks(data["lat"], data["lon"], data["land"])["ea_land"]
    assert int(mask.sum()) == 274
    weights = np.cos(np.deg2rad(data["lat"]))[:, None] * np.ones((1, len(data["lon"])))
    with SUMMARY.open() as stream:
        expected = {(row["metric"], row["contrast"]): row for row in csv.DictReader(stream)
                    if row["region"] == "ea_land" and row["season"] == "JJA"}
    summary = {}
    for key in ("tas", "huss"):
        ctl = [style.area_mean(field, weights, mask) for field in data[f"CTRLNS_{key}"]]
        for case in CASES:
            values = [style.area_mean(field, weights, mask) for field in data[f"{case}_{key}"]]
            result = style.welch_result(values, ctl)
            reference = expected[key, f"{case}-CTRLNS"]
            np.testing.assert_allclose(
                [result["mean"], result["mean"] - result["ci95_half"],
                 result["mean"] + result["ci95_half"], result["p"]],
                [float(reference[name]) for name in ("difference", "ci95_low", "ci95_high", "p")],
                atol=1e-9, rtol=0,
            )
            summary[key, case] = result
    return data, summary, sources


def build_figure(data, summary):
    # Layout, labels, colors and fixed intervals from run_refresh.build_formal_figure.
    lat, lon, land = data["lat"], data["lon"], data["land"].astype(bool)
    lon2, lat2 = np.meshgrid(lon, lat)
    projection = ccrs.PlateCarree()
    figure = plt.figure(figsize=(9.5, 5.1))
    grid = figure.add_gridspec(
        2, 4, left=0.077, right=0.985, bottom=0.14, top=0.90,
        hspace=0.30, wspace=0.08, width_ratios=[1, 1, 0.18, 0.72],
    )
    layout_checks = []
    for row_index, (key, row_label, unit, cmap_name) in enumerate(style.FORMAL_ROWS["thermodynamic"]):
        levels, ticks = style.FORMAL_LEVELS[key]
        cmap = plt.get_cmap(cmap_name)
        norm = style.BoundaryNorm(levels, cmap.N, extend="both")
        map_axes = []
        for column, case in enumerate(CASES):
            difference, pvalue = style.map_difference(data[f"{case}_{key}"], data[f"CTRLNS_{key}"])
            axis = figure.add_subplot(grid[row_index, column], projection=projection)
            map_axes.append(axis)
            plotted = np.ma.masked_where(~land, difference)
            image = axis.contourf(
                lon, lat, plotted, levels=levels, cmap=cmap, norm=norm,
                extend="both", corner_mask=True, transform=projection,
            )
            significant = (pvalue < 0.05) & land & np.isfinite(difference)
            axis.scatter(lon2[significant], lat2[significant], s=1, color="black", alpha=0.45,
                         linewidths=0, transform=projection, rasterized=True)
            axis.coastlines(linewidth=0.55)
            axis.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20],
                      color="black", linewidth=0.9, transform=projection)
            axis.set_extent([60, 168, 10, 63], crs=projection)
            axis.set_xticks([60, 90, 120, 150], crs=projection)
            axis.set_yticks([20, 40, 60], crs=projection)
            axis.xaxis.set_major_formatter(style.LongitudeFormatter(zero_direction_label=True))
            axis.yaxis.set_major_formatter(style.LatitudeFormatter())
            axis.tick_params(labelsize=9, length=2.5, labelbottom=row_index == 1, labelleft=column == 0)
            axis.text(0, 1.025, chr(97 + row_index * 3 + column), transform=axis.transAxes,
                      fontsize=12.5, fontweight="bold", va="bottom")
            if row_index == 0:
                axis.set_title(style.CASE_LABELS[case], color=style.CASE_COLORS[case],
                               fontsize=12.0, fontweight="bold", pad=8)
        row_artist = map_axes[0].text(
            -0.20, 0.5, row_label, rotation=90, va="center", ha="center",
            transform=map_axes[0].transAxes, fontsize=13, fontweight="bold",
        )
        forest = figure.add_subplot(grid[row_index, 3])
        forest.axvline(0, color="#687487", linewidth=0.9, zorder=1)
        endpoints = [0.0]
        for y, case in enumerate(CASES):
            result = summary[key, case]
            mean, half = result["mean"], result["ci95_half"]
            endpoints.extend([mean - half, mean + half])
            forest.errorbar(
                mean, y, xerr=half, fmt="o", color=style.CASE_COLORS[case],
                markerfacecolor=style.CASE_COLORS[case] if result["p"] < 0.05 else "white",
                markeredgewidth=1.5, markersize=7, linewidth=1.7,
                capsize=3.5, capthick=1.3, zorder=3,
            )
        lower, upper = min(endpoints), max(endpoints)
        pad = 0.14 * max(upper - lower, 1e-12)
        forest.set(xlim=(lower - pad, upper + pad), ylim=(1.55, -0.55), yticks=[])
        limits = forest.get_xlim()
        forest_ticks = style.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
        forest.set_xticks(forest_ticks[(forest_ticks >= limits[0]) & (forest_ticks <= limits[1])])
        forest.xaxis.set_major_formatter(style.FuncFormatter(lambda value, _: f"{value:g}"))
        forest.tick_params(axis="x", length=3, labelsize=10, pad=4)
        forest.set_xlabel(unit.strip("[]"), fontsize=10, labelpad=4)
        panel_letter = forest.text(0, 1.025, chr(97 + row_index * 3 + 2), transform=forest.transAxes,
                                   fontsize=12.5, fontweight="bold", va="bottom")
        if row_index == 0:
            forest.set_title(style.FOREST_TITLE, fontsize=12.5, fontweight="bold", pad=8)
        for side in ("left", "right", "top"):
            forest.spines[side].set_visible(False)
        forest.spines["bottom"].set_color("#748091")
        figure.canvas.draw()
        first_position, last_position = map_axes[0].get_position(), map_axes[-1].get_position()
        color_axis = figure.add_axes([last_position.x1 + 0.008, first_position.y0, 0.010, first_position.height])
        colorbar = figure.colorbar(image, cax=color_axis, ticks=ticks, extend="both")
        colorbar.ax.tick_params(labelsize=9, length=2.5)
        colorbar.ax.set_title(unit, fontsize=8.5, pad=5)
        forest_position = forest.get_position()
        forest.set_position([forest_position.x0, first_position.y0, forest_position.width, first_position.height])
        layout_checks.append((color_axis, forest, panel_letter, map_axes[0], row_artist))
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for color_axis, forest, panel_letter, first_map, row_artist in layout_checks:
        right = max(label.get_window_extent(renderer).x1 for label in color_axis.get_yticklabels() if label.get_visible())
        assert right + 5 < forest.get_window_extent(renderer).x0, "Colorbar labels overlap mean panel"
        assert not (forest.title.get_text() and panel_letter.get_window_extent(renderer).overlaps(forest.title.get_window_extent(renderer)))
        assert not any(row_artist.get_window_extent(renderer).overlaps(label.get_window_extent(renderer))
                       for label in first_map.get_yticklabels() if label.get_visible())
        assert not forest.get_yticklabels()
    return figure


def main():
    output = HERE / "contourf_preview"
    if output.exists():
        raise FileExistsError(f"Preserve existing preview; choose a new directory: {output}")
    protected = [OLD / "run_refresh.py", OLD / "refresh_analysis.py", SUMMARY,
                 QC / "grims_cache_index.json", OLD / "formal/fig_main_thermodynamic_response_jja.png"]
    before = {str(path): style.sha256(path) for path in protected}
    data, summary, sources = read_inputs()
    figure = build_figure(data, summary)
    for source in sources:
        assert style.sha256(Path(source["path"])) == source["sha256"]
    assert before == {str(path): style.sha256(path) for path in protected}
    output.mkdir()
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"fig_main_thermodynamic_response_jja_contourf.{suffix}", dpi=240)
    plt.close(figure)
    record = {
        "status": "PASS", "period": "2015-2034 JJA; equal monthly weighting",
        "ea_land_cells": 274, "style_source": str(OLD / "run_refresh.py"),
        "rendering": "contourf; native coordinates; masked ocean; no regridding or smoothing",
        "statistics": "Existing Welch intervals/dots retained; no block bootstrap",
        "summary_max_absolute_tolerance": 1e-9,
        "summary": {f"{key}/{case}": values for (key, case), values in summary.items()},
        "input_sources": sources, "protected_sha256": before,
        "outputs": {path.name: style.sha256(path) for path in sorted(output.iterdir())},
    }
    (output / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "output": str(output), "summary": record["summary"]}, indent=2))


if __name__ == "__main__":
    main()
