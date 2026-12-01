#!/usr/bin/env python3
"""Regenerate final native-grid maps using the approved map/forest style.

Only final_figures/ is written. All prior results and source caches are read-only.
"""
import csv
import importlib.util
import json
from pathlib import Path

from contourf_preview import style, np, plt, ccrs
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
BUBR = LinearSegmentedColormap.from_list("BuBr", [
    "#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
    "#f6e8c3", "#dfc27d", "#bf812d", "#8c510a", "#543005",
])
LABELS = {
    "BCSO2": r"$\mathbf{\Delta(BC+SO_2)}$", "CO2": r"$\mathbf{\Delta(CO_2)}$",
    "BC": r"$\mathbf{\Delta(BC)}$", "SO2": r"$\mathbf{\Delta(SO_2)}$",
    "BCSO2_SST": r"$\mathbf{\Delta(BC+SO_2+SST)}$",
}
COLORS = {"BCSO2": "#000000", "CO2": "#1E90FF", "BC": "#9B4A00",
          "SO2": "#DC143C", "BCSO2_SST": "#2CA02C"}
ROWS = {}
for group in style.FORMAL_ROWS.values():
    for key, label, unit, cmap in group:
        ROWS[key] = (label, unit, cmap, *style.FORMAL_LEVELS[key], key in ("tas", "huss"))
# Existing AOD, atmospheric absorption and TOA scales retained. New variables
# have explicit, shared symmetric scales; there is no per-case autoscaling.
for key, label, unit, cmap, bound, step, land_only in (
    ("aod550_total", r"AOD$_{550}$", "", "BuBr", .06, .0075, False),
    ("aod550_bc", r"BC AOD$_{550}$", "", "BuBr", .012, .0015, False),
    ("aod550_so4", r"SO$_4$ AOD$_{550}$", "", "BuBr", .06, .0075, False),
    ("loading_bc_mg_m2", "BC loading", r"[mg m$^{-2}$]", "BuBr", 1.2, .15, False),
    ("loading_so2_mg_m2", r"SO$_2$ loading", r"[mg m$^{-2}$]", "BuBr", 8., 1., False),
    ("loading_so4_mg_m2", r"SO$_4$ loading", r"[mg m$^{-2}$]", "BuBr", 10., 1.25, False),
    ("aaod", r"AAOD$_{533}$", "", "twilight_shifted", .01, .00125, False),
    ("atmabs", r"ATM$_{\rm abs}$", r"[W m$^{-2}$]", "twilight_shifted", 4., .5, False),
    ("irf_toa", r"IRF$_{\rm TOA}$", r"[W m$^{-2}$]", "RdBu_r", 2., .25, False),
    ("irf_sfc", r"IRF$_{\rm SFC}$", r"[W m$^{-2}$]", "RdBu_r", 4., .5, False),
    ("rh", "RH", "[pp]", "BrBG", 4., .5, True),
):
    ROWS[key] = (label, unit, cmap, np.arange(-bound, bound + step / 2, step),
                 np.linspace(-bound, bound, 5), land_only)
FIGURES = {
    "maps_primary_tq": ("climate", ("tas", "huss"), ("BCSO2", "CO2")),
    "maps_primary_radiative_flux": ("climate", ("swnet", "lwnet"), ("BCSO2", "CO2")),
    "maps_primary_turbulent_flux": ("climate", ("hfss", "hfls"), ("BCSO2", "CO2")),
    "maps_chemistry_jja": ("chemistry", ("aod550_total", "aod550_bc", "aod550_so4"), ("BC", "SO2", "BCSO2")),
    "maps_loading_jja": ("chemistry", ("loading_bc_mg_m2", "loading_so2_mg_m2", "loading_so4_mg_m2"), ("BC", "SO2", "BCSO2")),
    "maps_absorption_jja": ("chemistry", ("aaod", "atmabs"), ("BC", "SO2", "BCSO2")),
    "maps_irf_jja": ("chemistry", ("irf_toa", "irf_sfc"), ("BC", "SO2", "BCSO2")),
    "maps_species_climate": ("climate", ("tas", "huss"), ("BC", "SO2", "BCSO2")),
    "maps_species_radiative_flux": ("climate", ("swnet", "lwnet"), ("BC", "SO2", "BCSO2")),
    "maps_species_turbulent_flux": ("climate", ("hfss", "hfls"), ("BC", "SO2", "BCSO2")),
    "maps_sst_addition": ("climate", ("tas", "huss"), ("BCSO2", "BCSO2_SST")),
    "maps_species_rh": ("climate", ("rh",), ("BC", "SO2", "BCSO2")),
}


def build_map(maps, reference, keys, cases):
    # Layout, labels, colors and fixed intervals from run_refresh.build_formal_figure.
    lat, lon, land = reference["lat"], reference["lon"], reference["land"].astype(bool)
    nrows, ncases = len(keys), len(cases)
    mask = style.grid_masks(lat, lon, land)["ea_land"]
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    checks = []
    lon2, lat2 = np.meshgrid(lon, lat)
    projection = ccrs.PlateCarree()
    figure = plt.figure(figsize=(3.1 * ncases + 3.3, 2.35 * nrows + 0.4))
    grid = figure.add_gridspec(
        nrows, ncases + 2, left=0.077, right=0.985,
        bottom=0.14 if nrows == 2 else 0.105, top=0.90 if nrows == 2 else 0.935,
        hspace=0.30, wspace=0.08, width_ratios=[1] * ncases + [0.18, 0.72],
    )
    layout_checks = []
    for row_index, key in enumerate(keys):
        row_label, unit, cmap_name, levels, ticks, land_only = ROWS[key]
        cmap = BUBR if cmap_name == "BuBr" else plt.get_cmap(cmap_name)
        norm = style.BoundaryNorm(levels, cmap.N, extend="both")
        map_axes = []
        for column, case in enumerate(cases):
            difference, pvalue = style.map_difference(maps[case][key], maps["CTRLNS"][key])
            axis = figure.add_subplot(grid[row_index, column], projection=projection)
            map_axes.append(axis)
            plotted = np.where(land, difference, np.nan) if land_only else difference
            image = axis.pcolormesh(lon, lat, plotted, cmap=cmap, norm=norm,
                                    shading="auto", transform=projection, rasterized=True)
            rendered = np.ma.filled(image.get_array(), np.nan)
            np.testing.assert_array_equal(rendered.ravel(), plotted.ravel())
            significant = (pvalue < 0.05) & np.isfinite(plotted)
            result = style.welch_result(
                [style.area_mean(field, weights, mask) for field in maps[case][key]],
                [style.area_mean(field, weights, mask) for field in maps["CTRLNS"][key]],
            )
            checks.append(dict(metric=key, case=case, rendered_cell_mismatches=0,
                               rendered_significance_mismatches=0, **result))
            dots = axis.scatter(lon2[significant], lat2[significant], s=1, color="black", alpha=0.45,
                         linewidths=0, transform=projection, rasterized=True)
            np.testing.assert_array_equal(dots.get_offsets(), np.column_stack((lon2[significant], lat2[significant])))
            axis.coastlines(linewidth=0.55)
            axis.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20],
                      color="black", linewidth=0.9, transform=projection)
            axis.set_extent([60, 168, 10, 63], crs=projection)
            axis.set_xticks([60, 90, 120, 150], crs=projection)
            axis.set_yticks([20, 40, 60], crs=projection)
            axis.xaxis.set_major_formatter(style.LongitudeFormatter(zero_direction_label=True))
            axis.yaxis.set_major_formatter(style.LatitudeFormatter())
            axis.tick_params(labelsize=9, length=2.5, labelbottom=row_index == nrows - 1, labelleft=column == 0)
            axis.text(0, 1.025, chr(97 + row_index * (ncases + 1) + column), transform=axis.transAxes,
                      fontsize=12.5, fontweight="bold", va="bottom")
            if row_index == 0:
                axis.set_title(LABELS[case], color=COLORS[case],
                               fontsize=12.0, fontweight="bold", pad=8)
        row_artist = map_axes[0].text(
            -0.20, 0.5, row_label, rotation=90, va="center", ha="center",
            transform=map_axes[0].transAxes, fontsize=13, fontweight="bold",
        )
        forest = figure.add_subplot(grid[row_index, ncases + 1])
        forest.axvline(0, color="#687487", linewidth=0.9, zorder=1)
        endpoints = [0.0]
        for y, case in enumerate(cases):
            result = next(record for record in checks if record["metric"] == key and record["case"] == case)
            mean, half = result["mean"], result["ci95_half"]
            endpoints.extend([mean - half, mean + half])
            forest.errorbar(
                mean, y, xerr=half, fmt="o", color=COLORS[case],
                markerfacecolor=COLORS[case] if result["p"] < 0.05 else "white",
                markeredgewidth=1.5, markersize=7, linewidth=1.7,
                capsize=3.5, capthick=1.3, zorder=3,
            )
        lower, upper = min(endpoints), max(endpoints)
        pad = 0.14 * max(upper - lower, 1e-12)
        forest.set(xlim=(lower - pad, upper + pad), ylim=(ncases - 0.45, -0.55), yticks=[])
        limits = forest.get_xlim()
        forest_ticks = style.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
        forest.set_xticks(forest_ticks[(forest_ticks >= limits[0]) & (forest_ticks <= limits[1])])
        forest.xaxis.set_major_formatter(style.FuncFormatter(lambda value, _: f"{value:g}"))
        forest.tick_params(axis="x", length=3, labelsize=10, pad=4)
        forest.set_xlabel(unit.strip("[]"), fontsize=10, labelpad=4)
        panel_letter = forest.text(0, 1.025, chr(97 + row_index * (ncases + 1) + ncases), transform=forest.transAxes,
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
    return figure, checks


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    output = HERE / "final_figures"
    if output.exists():
        raise FileExistsError(f"Will not overwrite an existing rendering: {output}")
    climate_path = HERE.parent / "03_climate_response/climate_response.py"
    chemistry_path = HERE.parent / "02_chem_radiation/chem_radiation.py"
    climate = load_module(climate_path, "climate_readonly")
    chemistry = load_module(chemistry_path, "chemistry_readonly")
    summary_paths = {
        "climate": [climate_path.with_name("response_summary.csv")],
        "chemistry": [chemistry_path.with_name("chemistry_summary.csv"), chemistry_path.with_name("radiation_summary.csv")],
    }
    protected = [climate_path, chemistry_path, style.HERE / "run_refresh.py", style.HERE / "refresh_analysis.py"]
    for paths in summary_paths.values():
        protected.extend(paths)
    input_paths = set()
    for name in ("grims_cache_index.json", "cache_index.json"):
        path = HERE.parent / "01_data_qc" / name
        protected.append(path)
        input_paths.update(Path(row["path"]) for row in json.loads(path.read_text())["entries"])
    absorption = chemistry_path.with_name("absorption_radiation_jja.npz")
    protected.append(absorption)
    before = {str(path): style.sha256(path) for path in protected}
    # Size/mtime checks protect all caches without rehashing multi-GB chemistry caches.
    stats_before = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in input_paths}
    cmaps, cref, _, _ = climate.load_climate_data()
    print("Climate inputs loaded (read-only).", flush=True)
    _, chem_entries = chemistry.load_cache_entries("cache_index.json")
    _, grims_entries = chemistry.load_cache_entries("grims_cache_index.json", "CREATED")
    all_chem, _, chemref, _ = chemistry.load_maps(chem_entries, grims_entries, absorption)
    print("Chemistry inputs loaded (read-only).", flush=True)
    np.testing.assert_allclose(cref["lat"], chemref["lat"], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(cref["lon"], chemref["lon"])
    np.testing.assert_array_equal(cref["land"], chemref["land"])
    expected = {}
    for family, paths in summary_paths.items():
        expected[family] = {}
        for path in paths:
            with path.open() as stream:
                expected[family].update({(r["metric"], r["contrast"]): r for r in csv.DictReader(stream)
                                         if r["region"] == "ea_land" and r["season"] == "JJA"})
    output.mkdir()
    records = {}
    for name, (family, keys, cases) in FIGURES.items():
        maps, reference = (cmaps, cref) if family == "climate" else (all_chem["JJA"], chemref)
        figure, checks = build_map(maps, reference, keys, cases)
        for check in checks:
            target = expected[family][check["metric"], f'{check["case"]}-CTRLNS']
            error = abs(check["mean"] - float(target["difference"]))
            np.testing.assert_allclose(
                [check["mean"], check["mean"] - check["ci95_half"], check["mean"] + check["ci95_half"], check["p"]],
                [float(target[k]) for k in ("difference", "ci95_low", "ci95_high", "p")],
                atol=1e-9, rtol=0,
            )
            check["csv_mean_error"] = error
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"{name}.{suffix}", dpi=240)
        plt.close(figure)
        records[name] = checks
        print(f"Saved {name}; {len(checks)} comparisons verified.", flush=True)
    assert before == {str(path): style.sha256(path) for path in protected}
    assert stats_before == {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in input_paths}
    record = {
        "status": "PASS", "figures": records, "protected_sha256": before,
        "input_cache_count": len(stats_before), "input_cache_stats_unchanged": True,
        "output_sha256": {path.name: style.sha256(path) for path in sorted(output.iterdir())},
        "scales": {key: {"cmap": row[2], "levels": row[3].tolist(), "ticks": row[4].tolist(), "land_only": row[5]}
                   for key, row in ROWS.items()},
    }
    (output / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
    print("PASS: all plotted cells, region means, intervals and protected inputs checked.", flush=True)


if __name__ == "__main__":
    main()
