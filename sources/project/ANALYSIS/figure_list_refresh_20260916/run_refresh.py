#!/usr/bin/env python3
"""Build the 2026-09-16 GRIMs figures and local chemistry diagnostics."""

import argparse
import calendar
import csv
import hashlib
import importlib.util
import json
import os
import re
import struct
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/grims-figure-refresh-mpl")

import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from netCDF4 import Dataset
import numpy as np

from refresh_analysis import (
    area_mean,
    atmabs,
    derived_grims_fields,
    emission_check,
    grid_masks,
    jja_mean,
    map_difference,
    period_mean,
    relative_change,
    to_nc_grid,
    welch_result,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANALYSIS = ROOT / "ANALYSIS"
CHEM_ROOT = ANALYSIS / "chem_monthly_cache"
YEARS = np.arange(2015, 2035)
JJA = (6, 7, 8)
CASE_ROOTS = {
    "CTRLNS": Path("/data2/GRIMs_fixedSST/CTRLNS"),
    "BCSO2": Path("/data2/GRIMs_fixedSST/design_20260911/BCSO2_r2"),
    "CO2": Path("/data2/GRIMs_fixedSST/design_20260911/CO2_r2"),
}
CASE_SELECTORS = {
    "CTRLNS": "climate2/CTRLNS/CTRLNS",
    "BCSO2": "climate2/BCSO2/BCSO2_r2",
    "CO2": "climate2/CO2/CO2_r2",
}
CASE_LABELS = {
    "BCSO2": r"$\mathbf{\Delta(BC+SO_2)}$",
    "CO2": r"$\mathbf{\Delta(CO_2)}$",
}
CASE_COLORS = {"BCSO2": "#000000", "CO2": "#1E90FF"}
GRIMS_NAMES = ("tas", "huss", "rsds", "rsus", "rlds", "rlus", "hfss", "hfls")
FORMAL_ROWS = {
    "thermodynamic": (
        ("tas", r"T$_\mathrm{2m}$", "[K]", "RdBu_r"),
        ("huss", r"q$_\mathrm{2m}$", r"[g kg$^{-1}$]", "BrBG"),
    ),
    "surface_flux": (
        ("swnet", r"SW$_\mathrm{net}$", r"[W m$^{-2}$]", "RdBu_r"),
        ("lwnet", r"LW$_\mathrm{net}$", r"[W m$^{-2}$]", "RdBu_r"),
        ("hfss", "SH", r"[W m$^{-2}$]", "RdBu_r"),
        ("hfls", "LH", r"[W m$^{-2}$]", "RdBu_r"),
    ),
}
FOREST_TITLE = "EA land mean"
FORMAL_LEVELS = {
    "tas": (np.arange(-0.5, 0.501, 0.05), np.arange(-0.5, 0.501, 0.25)),
    "huss": (np.arange(-0.4, 0.401, 0.05), np.arange(-0.4, 0.401, 0.2)),
    "swnet": (np.arange(-10, 10.01, 1.25), np.arange(-10, 10.01, 5)),
    "lwnet": (np.arange(-6, 6.01, 0.75), np.arange(-6, 6.01, 3)),
    "hfss": (np.arange(-8, 8.01, 1.0), np.arange(-8, 8.01, 4)),
    "hfls": (np.arange(-10, 10.01, 1.25), np.arange(-10, 10.01, 5)),
}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_chem_caches():
    cache_module = load_module(CHEM_ROOT / "chem_monthly_cache.py", "chem_cache")
    config = json.loads((CHEM_ROOT / "config.json").read_text())
    selected = {}
    manifest = {}
    code_sha = cache_module.AUDIT.sha256(CHEM_ROOT / "chem_monthly_cache.py")
    audit_sha = cache_module.AUDIT.sha256(cache_module.AUDIT_PATH)
    for case_name, selector in CASE_SELECTORS.items():
        case = cache_module._find_case(config, selector)
        case_identity = cache_module._case_identity(case)
        destination = cache_module._cache_directory(config["cache_root"], case)
        selected[case_name] = {}
        manifest[case_name] = {}
        for year in YEARS:
            bpch, grims = cache_module._source_paths(case, int(year))
            found = cache_module._find_fast_skip(
                destination, int(year), case_identity, code_sha, audit_sha, bpch, grims
            )
            if not found:
                raise RuntimeError(f"No current validated chemistry cache: {case_name} {year}")
            path = Path(found["path"])
            with np.load(path, allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata_json"]))
                assert int(cache["year"]) == year
                np.testing.assert_array_equal(cache["months"], np.arange(1, 13))
                assert cache["aod550_total"].shape == (12, 94, 192)
                assert all(
                    np.isfinite(cache[key]).all()
                    for key in cache.files
                    if cache[key].dtype.kind in "fiu"
                )
            selected[case_name][int(year)] = path
            manifest[case_name][str(year)] = {
                "path": str(path),
                "cache_id": metadata["cache_id"],
                "source_bpch": metadata["sources"]["bpch"],
                "source_grims": metadata["sources"]["grims"],
            }
    return selected, manifest


def validate_grims_time(nc, year, month):
    values = np.asarray(nc["time"][:])
    units = getattr(nc["time"], "units", "")
    match = re.fullmatch(r"months since (\d{4})-(\d{1,2})(?:-1)?", units)
    if match is None or values.size != 1 or not float(values[0]).is_integer():
        raise ValueError(f"Unsupported time coordinate: {units}")
    offset = int(match[1]) * 12 + int(match[2]) - 1 + int(values[0])
    if offset != year * 12 + month - 1:
        raise ValueError(f"Time mismatch: {year}-{month:02d} {units} {values.tolist()}")


def build_grims_cache():
    output = HERE / "grims_jja.npz"
    audit = load_module(
        ROOT / "handoffs/climate1_output_audit_2015_20260911/audit_outputs.py",
        "audit_outputs_grid",
    )
    expected_lat, expected_lon, _, _ = audit.grid()
    stored = {"years": YEARS, "lat": expected_lat, "lon": expected_lon}
    source_manifest = {}
    sst_max = {"BCSO2": 0.0, "CO2": 0.0}
    raw_checks = []
    units_expected = {
        "tas": "K", "huss": "kg kg-1", "rsds": "W m-2", "rsus": "W m-2",
        "rlds": "W m-2", "rlus": "W m-2", "hfss": "W m-2", "hfls": "W m-2",
    }
    ctl_tsk = {}
    for case, root in CASE_ROOTS.items():
        case_fields = {key: [] for key in ("tas", "huss", "swnet", "lwnet", "hfss", "hfls")}
        source_manifest[case] = []
        for year in YEARS:
            monthly = {key: [] for key in GRIMS_NAMES}
            for month in JJA:
                path = root / str(year) / f"grims.{year}{month:02d}.monthly.nc"
                before = path.stat()
                with Dataset(path) as nc:
                    nc.set_auto_mask(False)
                    validate_grims_time(nc, int(year), month)
                    np.testing.assert_allclose(nc["lat"][:], expected_lat, atol=2e-6, rtol=0)
                    np.testing.assert_array_equal(nc["lon"][:], expected_lon)
                    for key in GRIMS_NAMES:
                        if getattr(nc[key], "units", "") != units_expected[key]:
                            raise ValueError(f"Unexpected units {path} {key}: {nc[key].units}")
                        values = np.asarray(nc[key][0], float)
                        if values.shape != (94, 192) or not np.isfinite(values).all():
                            raise ValueError(f"Invalid field {path} {key}")
                        monthly[key].append(values)
                    tsk = np.asarray(nc["tsk"][0], float)
                    if case == "CTRLNS":
                        ctl_tsk[(int(year), month)] = tsk
                    else:
                        ref = ctl_tsk[(int(year), month)]
                        ocean = np.asarray(nc["slimsk"][0]) == 0
                        sst_max[case] = max(sst_max[case], float(np.max(np.abs(tsk[ocean] - ref[ocean]))))
                    if year in (2015, 2034) and month == 7:
                        raw_checks.append({
                            "case": case, "year": int(year), "month": month,
                            "lat_index": 26, "lon_index": 62,
                            "tas": float(monthly["tas"][-1][26, 62]),
                            "huss": float(monthly["huss"][-1][26, 62]),
                        })
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f"GRIMs source changed while reading: {path}")
                source_manifest[case].append({
                    "path": str(path), "bytes": before.st_size, "mtime_ns": before.st_mtime_ns
                })
            fields = derived_grims_fields({key: jja_mean(monthly[key]) for key in GRIMS_NAMES})
            for key, values in fields.items():
                case_fields[key].append(values.astype(np.float32))
        for key, values in case_fields.items():
            stored[f"{case}_{key}"] = np.stack(values)
        print(f"GRIMs JJA {case} complete", flush=True)
    land = np.load(ANALYSIS / "jja_scan/annmap_cache_ns.npz", allow_pickle=False)["land"].astype(bool)
    with Dataset(CASE_ROOTS["CTRLNS"] / "2015/grims.201507.monthly.nc") as nc:
        current_land = np.asarray(nc["slimsk"][0]) > 0.5
    masks = grid_masks(expected_lat, expected_lon, land)
    if not np.array_equal(land[masks["ea_all"]], current_land[masks["ea_all"]]):
        raise RuntimeError("EA land mask differs from current CTRLNS slimsk")
    if int(masks["ea_all"].sum()) != 340 or int(masks["ea_land"].sum()) != 274:
        raise RuntimeError("EA grid-cell count changed")
    stored["land"] = land
    np.savez_compressed(output, **stored)
    return {
        "path": str(output), "sha256": sha256(output), "source_files": source_manifest,
        "raw_checks": raw_checks, "sst_ocean_max_abs_difference_K": sst_max,
        "ea_all_cells": 340, "ea_land_cells": 274,
    }


def read_absorption_bpch(path, year, month):
    wanted = {("AEROSWRF", 2), ("AEROSWRF", 3), ("AEROPROP", 1), ("AEROPROP", 2)}
    values = {}
    units = {}
    expected = (
        np.datetime64(f"{year:04d}-{month:02d}-01") - np.datetime64("1985-01-01")
    ).astype("timedelta64[h]").astype(int)
    with Path(path).open("rb") as stream:
        def record(eof=False):
            marker = stream.read(4)
            if eof and not marker:
                return None
            if len(marker) != 4:
                raise ValueError(f"Truncated BPCH marker: {path}")
            count = struct.unpack(">i", marker)[0]
            payload = stream.read(count)
            if len(payload) != count or stream.read(4) != marker:
                raise ValueError(f"Corrupt BPCH record: {path}")
            return payload
        def skip_record():
            marker = stream.read(4)
            if len(marker) != 4:
                raise ValueError(f"Truncated BPCH data marker: {path}")
            count = struct.unpack(">i", marker)[0]
            stream.seek(count, 1)
            if stream.read(4) != marker:
                raise ValueError(f"Corrupt BPCH data record: {path}")
        if not record().startswith(b"CTM bin 02") or len(record()) != 80:
            raise ValueError(f"Unsupported BPCH: {path}")
        while True:
            grid_header = record(eof=True)
            if grid_header is None:
                break
            variable_header = record()
            key = (variable_header[:40].decode().strip(), struct.unpack(">i", variable_header[40:44])[0])
            unit = variable_header[44:84].decode().strip()
            t0, t1 = struct.unpack(">2d", variable_header[84:100])
            ni, nj, nl, ii, jj, ll, skip = struct.unpack(">7i", variable_header[140:168])
            if key in wanted:
                raw = record()
                if (ni, nj, ii, jj, ll) != (192, 94, 1, 1, 1) or skip != len(raw) + 8:
                    raise ValueError(f"Unexpected BPCH grid: {path} {key}")
                if t0 != expected or t1 - t0 != calendar.monthrange(year, month)[1] * 24:
                    raise ValueError(f"Unexpected BPCH time: {path} {key}")
                if key in values:
                    raise ValueError(f"Duplicate BPCH variable: {path} {key}")
                values[key] = np.frombuffer(raw, ">f4").reshape(nl, nj, ni).astype(float)
                units[key] = unit
            else:
                skip_record()
    if set(values) != wanted:
        raise ValueError(f"Missing absorption diagnostics: {path} {wanted - set(values)}")
    toa = values[("AEROSWRF", 2)].sum(axis=0)
    surface = values[("AEROSWRF", 3)].sum(axis=0)
    optical_depth = values[("AEROPROP", 1)]
    single_scattering_albedo = values[("AEROPROP", 2)]
    aaod = (optical_depth * (1.0 - single_scattering_albedo)).sum(axis=0)
    output = {"aaod": to_nc_grid(aaod), "atmabs": to_nc_grid(atmabs(toa, surface))}
    if not all(np.isfinite(value).all() for value in output.values()):
        raise ValueError(f"Nonfinite absorption diagnostic: {path}")
    return output, {f"{key[0]}:{key[1]}": units[key] for key in sorted(units)}


def build_absorption_cache():
    output = HERE / "absorption_jja.npz"
    stored = {"years": YEARS}
    source_manifest = {}
    units = None
    raw_checks = []
    for case, root in CASE_ROOTS.items():
        yearly = {"aaod": [], "atmabs": []}
        source_manifest[case] = []
        for year in YEARS:
            monthly = {"aaod": [], "atmabs": []}
            for month in JJA:
                path = root / str(year) / f"ctm.bpch.{year}{month:02d}0100"
                before = path.stat()
                values, found_units = read_absorption_bpch(path, int(year), month)
                units = found_units if units is None else units
                if found_units != units:
                    raise ValueError(f"BPCH unit metadata changed: {path}")
                for key in monthly:
                    monthly[key].append(values[key])
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f"BPCH source changed while reading: {path}")
                source_manifest[case].append({
                    "path": str(path), "bytes": before.st_size, "mtime_ns": before.st_mtime_ns
                })
            for key in yearly:
                yearly[key].append(jja_mean(monthly[key]).astype(np.float32))
            if year in (2015, 2034):
                raw_checks.append({
                    "case": case, "year": int(year), "lat_index": 26, "lon_index": 62,
                    "aaod": float(yearly["aaod"][-1][26, 62]),
                    "atmabs": float(yearly["atmabs"][-1][26, 62]),
                })
        for key in yearly:
            stored[f"{case}_{key}"] = np.stack(yearly[key])
        print(f"Absorption JJA {case} complete", flush=True)
    np.savez_compressed(output, **stored)
    return {
        "path": str(output), "sha256": sha256(output), "units": units,
        "source_files": source_manifest, "raw_checks": raw_checks,
        "definition": "ATMabs = AEROSWRF:2 (TOA) - AEROSWRF:3 (surface); AAOD = sum(AEROPROP:1 * (1 - AEROPROP:2))",
    }


def formal_statistics(grims):
    lat, lon, land = grims["lat"], grims["lon"], grims["land"].astype(bool)
    masks = grid_masks(lat, lon, land)
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    rows = []
    for group_rows in FORMAL_ROWS.values():
        for key, label, unit, _ in group_rows:
            control = grims[f"CTRLNS_{key}"]
            for case in ("BCSO2", "CO2"):
                case_data = grims[f"{case}_{key}"]
                case_series = [area_mean(field, weights, masks["ea_land"]) for field in case_data]
                ctl_series = [area_mean(field, weights, masks["ea_land"]) for field in control]
                result = welch_result(case_series, ctl_series)
                rows.append({
                    "variable": key, "label": label, "unit": unit, "case": case,
                    "case_mean": float(np.mean(case_series)), "control_mean": float(np.mean(ctl_series)),
                    **result,
                })
    with (HERE / "formal_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def color_levels(differences):
    values = np.concatenate([np.abs(value[np.isfinite(value)]).ravel() for value in differences])
    limit = float(np.quantile(values, 0.99))
    locator = MaxNLocator(nbins=8, symmetric=True)
    ticks = locator.tick_values(-limit, limit)
    bound = max(abs(ticks[0]), abs(ticks[-1]))
    return np.linspace(-bound, bound, 17), np.linspace(-bound, bound, 5)


def build_formal_figure(grims, rows, stem):
    lat, lon, land = grims["lat"], grims["lon"], grims["land"].astype(bool)
    masks = grid_masks(lat, lon, land)
    weights = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    lon2, lat2 = np.meshgrid(lon, lat)
    projection = ccrs.PlateCarree()
    nrows, ncases = len(rows), 2
    figure = plt.figure(figsize=(3.1 * ncases + 3.3, 2.35 * nrows + 0.4))
    grid = figure.add_gridspec(
        nrows, ncases + 2, left=0.077, right=0.985,
        bottom=0.14 if nrows == 2 else 0.105,
        top=0.90 if nrows == 2 else 0.935,
        hspace=0.30, wspace=0.08,
        width_ratios=[1] * ncases + [0.18, 0.72],
    )
    summary = {(row["variable"], row["case"]): row for row in formal_statistics(grims)}
    layout_checks = []
    for row_index, (key, row_label, unit, cmap_name) in enumerate(rows):
        control = grims[f"CTRLNS_{key}"]
        differences = [map_difference(grims[f"{case}_{key}"], control) for case in ("BCSO2", "CO2")]
        levels, ticks = FORMAL_LEVELS[key]
        cmap = plt.get_cmap(cmap_name)
        norm = BoundaryNorm(levels, cmap.N, extend="both")
        map_axes = []
        for column, (case, (difference, pvalue)) in enumerate(zip(("BCSO2", "CO2"), differences)):
            axis = figure.add_subplot(grid[row_index, column], projection=projection)
            map_axes.append(axis)
            plotted = np.where(land, difference, np.nan) if key in ("tas", "huss") else difference
            image = axis.pcolormesh(lon, lat, plotted, cmap=cmap, norm=norm, shading="auto", transform=projection, rasterized=True)
            significant = (pvalue < 0.05) & np.isfinite(plotted)
            axis.scatter(lon2[significant], lat2[significant], s=1, color="black", alpha=0.45, linewidths=0, transform=projection, rasterized=True)
            axis.coastlines(linewidth=0.55)
            axis.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color="black", linewidth=0.9, transform=projection)
            axis.set_extent([60, 168, 10, 63], crs=projection)
            axis.set_xticks([60, 90, 120, 150], crs=projection)
            axis.set_yticks([20, 40, 60], crs=projection)
            axis.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
            axis.yaxis.set_major_formatter(LatitudeFormatter())
            axis.tick_params(labelsize=9, length=2.5,
                             labelbottom=row_index == nrows - 1,
                             labelleft=column == 0)
            axis.text(0, 1.025, chr(97 + row_index * (ncases + 1) + column),
                      transform=axis.transAxes, fontsize=12.5,
                      fontweight="bold", va="bottom")
            if row_index == 0:
                axis.set_title(CASE_LABELS[case], color=CASE_COLORS[case],
                               fontsize=12.0, fontweight="bold", pad=8)
        row_artist = map_axes[0].text(
            -0.20, 0.5, row_label, rotation=90, va="center", ha="center",
            transform=map_axes[0].transAxes, fontsize=13, fontweight="bold",
        )
        forest = figure.add_subplot(grid[row_index, ncases + 1])
        forest.axvline(0, color="#687487", linewidth=0.9, zorder=1)
        endpoints = [0.0]
        for y, case in enumerate(("BCSO2", "CO2")):
            result = summary[(key, case)]
            mean, half = result["mean"], result["ci95_half"]
            endpoints.extend([mean - half, mean + half])
            forest.errorbar(
                mean, y, xerr=half, fmt="o", color=CASE_COLORS[case],
                markerfacecolor=CASE_COLORS[case] if result["p"] < 0.05 else "white",
                markeredgewidth=1.5, markersize=7, linewidth=1.7,
                capsize=3.5, capthick=1.3, zorder=3,
            )
        lower, upper = min(endpoints), max(endpoints)
        pad = 0.14 * max(upper - lower, 1e-12)
        forest.set(xlim=(lower - pad, upper + pad), ylim=(ncases - 0.45, -0.55), yticks=[])
        limits = forest.get_xlim()
        forest_ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
        forest.set_xticks(forest_ticks[(forest_ticks >= limits[0]) & (forest_ticks <= limits[1])])
        forest.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        forest.tick_params(axis="x", length=3, labelsize=10, pad=4)
        forest.set_xlabel(unit.strip("[]"), fontsize=10, labelpad=4)
        panel_letter = forest.text(
            0, 1.025, chr(97 + row_index * (ncases + 1) + ncases),
            transform=forest.transAxes, fontsize=12.5,
            fontweight="bold", va="bottom",
        )
        if row_index == 0:
            forest.set_title(FOREST_TITLE, fontsize=12.5, fontweight="bold", pad=8)
        for side in ("left", "right", "top"):
            forest.spines[side].set_visible(False)
        forest.spines["bottom"].set_color("#748091")
        figure.canvas.draw()
        first_position, last_position = map_axes[0].get_position(), map_axes[-1].get_position()
        color_axis = figure.add_axes([last_position.x1 + 0.008, first_position.y0,
                                      0.010, first_position.height])
        colorbar = figure.colorbar(image, cax=color_axis, ticks=ticks, extend="both")
        colorbar.ax.tick_params(labelsize=9, length=2.5)
        colorbar.ax.set_title(unit, fontsize=8.5, pad=5)
        forest_position = forest.get_position()
        forest.set_position([forest_position.x0, first_position.y0,
                             forest_position.width, first_position.height])
        layout_checks.append((color_axis, forest, panel_letter, map_axes[0], row_artist))
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for color_axis, forest, panel_letter, first_map, row_artist in layout_checks:
        right = max(label.get_window_extent(renderer).x1
                    for label in color_axis.get_yticklabels() if label.get_visible())
        if right + 5 >= forest.get_window_extent(renderer).x0:
            raise RuntimeError("Colorbar labels overlap the EA-land panel")
        if forest.title.get_text() and panel_letter.get_window_extent(renderer).overlaps(forest.title.get_window_extent(renderer)):
            raise RuntimeError("Forest panel letter overlaps the title")
        if any(row_artist.get_window_extent(renderer).overlaps(label.get_window_extent(renderer))
               for label in first_map.get_yticklabels() if label.get_visible()):
            raise RuntimeError("Row label overlaps latitude labels")
        if forest.get_yticklabels():
            raise RuntimeError("EA-land panel must not show case labels")
    formal = HERE / "formal"
    formal.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(formal / f"{stem}.{suffix}", dpi=240)
    plt.close(figure)
    return {suffix: sha256(formal / f"{stem}.{suffix}") for suffix in ("pdf", "png")}


def load_chemistry(caches, absorption):
    variables = {
        "aod550_total": ("AOD550 total", "1"),
        "aod550_bc": ("BC AOD550", "1"),
        "aod550_so4": ("sulfate AOD550", "1"),
        "loading_bc_mg_m2": ("BC loading", "mg m-2"),
        "loading_so2_mg_m2": ("SO2 loading", "mg m-2"),
        "loading_so4_mg_m2": ("SO4 loading", "mg m-2"),
    }
    data = {period: {case: {key: [] for key in variables} for case in CASE_ROOTS} for period in ("JJA", "annual")}
    reference = None
    for case in CASE_ROOTS:
        for year in YEARS:
            with np.load(caches[case][int(year)], allow_pickle=False) as cache:
                if reference is None:
                    reference = {
                        "lat": cache["lat"].copy(), "lon": cache["lon"].copy(),
                        "area": cache["grid_area_m2"].copy(),
                        "reduction": cache["east_asia_reduction_mask"].astype(bool),
                    }
                else:
                    np.testing.assert_allclose(cache["lat"], reference["lat"], atol=2e-6, rtol=0)
                    np.testing.assert_array_equal(cache["lon"], reference["lon"])
                    np.testing.assert_allclose(cache["grid_area_m2"], reference["area"], rtol=1e-7)
                jja_mask = np.isin(cache["months"], JJA)
                for key in variables:
                    data["JJA"][case][key].append(period_mean(cache[key][jja_mask], cache["month_days"][jja_mask]))
                    data["annual"][case][key].append(period_mean(cache[key], cache["month_days"]))
        for period in data:
            for key in variables:
                data[period][case][key] = np.stack(data[period][case][key])
    for case in CASE_ROOTS:
        data["JJA"][case]["aaod"] = absorption[f"{case}_aaod"]
        data["JJA"][case]["atmabs"] = absorption[f"{case}_atmabs"]
    variables.update({"aaod": ("AAOD", "1"), "atmabs": ("ATMabs", "W m-2")})
    return data, variables, reference


def chemistry_summary(data, variables, reference, land):
    masks = grid_masks(reference["lat"], reference["lon"], land)
    np.testing.assert_array_equal(masks["reduction"], reference["reduction"])
    rows = []
    for period in ("JJA", "annual"):
        for key, (label, unit) in variables.items():
            if key not in data[period]["CTRLNS"]:
                continue
            for region in ("global", "ea_all", "ea_land", "reduction"):
                mask = masks[region]
                control = np.array([area_mean(field, reference["area"], mask) for field in data[period]["CTRLNS"][key]])
                for case in ("BCSO2", "CO2"):
                    values = np.array([area_mean(field, reference["area"], mask) for field in data[period][case][key]])
                    result = welch_result(values, control)
                    baseline = float(control.mean())
                    rows.append({
                        "metric": key, "label": label, "unit": unit, "period": period,
                        "region": region, "case": case, "control_mean": baseline,
                        "case_mean": float(values.mean()), "difference": result["mean"],
                        "relative_percent": relative_change(float(values.mean()), baseline) if abs(baseline) > 1e-12 else None,
                        "ci95_half": result["ci95_half"], "p": result["p"], "t": result["t"],
                    })
    with (HERE / "diagnostics/chemistry_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def build_emission_checks(caches):
    definitions = {
        "BC": ("emission_bc_anth_kg", 0.7),
        "SO2": ("emission_so2_anth_kg_s", 0.4),
    }
    rows = []
    control = {}
    for species, (key, _) in definitions.items():
        arrays = []
        for year in YEARS:
            with np.load(caches["CTRLNS"][int(year)], allow_pickle=False) as cache:
                arrays.append(cache[key].copy())
        control[species] = np.concatenate(arrays)
    with np.load(caches["CTRLNS"][2015], allow_pickle=False) as cache:
        mask = cache["east_asia_reduction_mask"].astype(bool)
    for case in ("BCSO2", "CO2"):
        for species, (key, reduced_factor) in definitions.items():
            arrays = []
            for year in YEARS:
                with np.load(caches[case][int(year)], allow_pickle=False) as cache:
                    arrays.append(cache[key].copy())
            actual = np.concatenate(arrays)
            result = emission_check(actual, control[species], mask)
            expected = reduced_factor if case == "BCSO2" else 1.0
            passed = abs(result["inside_mass_ratio"] - expected) <= 3e-5 and result["outside_changed_cells"] == 0
            rows.append({"case": case, "species": species, "expected_inside_ratio": expected,
                         **result, "status": "PASS" if passed else "FAIL"})
    with (HERE / "diagnostics/emission_check.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def build_diagnostic_map(data, rows, stem, land, lat, lon):
    projection = ccrs.PlateCarree()
    lon2, lat2 = np.meshgrid(lon, lat)
    figure, axes = plt.subplots(
        len(rows), 2, figsize=(8.8, 2.55 * len(rows)), subplot_kw={"projection": projection},
        squeeze=False,
    )
    for row_index, (key, label, unit) in enumerate(rows):
        control = data["JJA"]["CTRLNS"][key]
        differences = [map_difference(data["JJA"][case][key], control) for case in ("BCSO2", "CO2")]
        levels, ticks = color_levels([item[0] for item in differences])
        cmap = plt.get_cmap("RdBu_r")
        norm = BoundaryNorm(levels, cmap.N, extend="both")
        for column, (case, (difference, pvalue)) in enumerate(zip(("BCSO2", "CO2"), differences)):
            axis = axes[row_index, column]
            image = axis.pcolormesh(lon, lat, difference, cmap=cmap, norm=norm, shading="auto", transform=projection, rasterized=True)
            significant = (pvalue < 0.05) & np.isfinite(difference)
            axis.scatter(lon2[significant], lat2[significant], s=0.8, color="black", alpha=0.4, linewidths=0, transform=projection, rasterized=True)
            axis.coastlines(linewidth=0.5)
            axis.plot([95, 133, 133, 95, 95], [20, 20, 53, 53, 20], color="black", linewidth=0.8, transform=projection)
            axis.set_extent([60, 168, 10, 63], crs=projection)
            if row_index == 0:
                axis.set_title(CASE_LABELS[case], color=CASE_COLORS[case], fontsize=11.5, fontweight="bold")
            if column == 0:
                axis.text(-0.12, 0.5, label, rotation=90, va="center", transform=axis.transAxes, fontsize=10.5, fontweight="bold")
            colorbar = figure.colorbar(image, ax=axis, orientation="horizontal", pad=0.04, fraction=0.06, ticks=ticks, extend="both")
            colorbar.ax.tick_params(labelsize=7)
            colorbar.set_label(unit, fontsize=8)
    figure.tight_layout()
    output = HERE / "diagnostics" / f"{stem}.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return sha256(output)


def write_manifest(chem_manifest, grims_manifest, absorption_manifest, validation):
    manifest = {
        "created": "2026-09-16", "years": YEARS.tolist(), "jja_months": list(JJA),
        "cases": {
            "CTRLNS": {"paper": "CTL", "root": str(CASE_ROOTS["CTRLNS"])},
            "BCSO2": {"paper": "BC+SO2", "root": str(CASE_ROOTS["BCSO2"])},
            "CO2": {"paper": "CO2", "root": str(CASE_ROOTS["CO2"])},
        },
        "formal_jja_weighting": "equal mean of monthly June, July, August climatological means, matching existing formal GRIMs figures",
        "chemistry_period_weighting": "calendar-day weighting of monthly means",
        "statistics": "Welch independent two-sample t test across 20 annual means",
        "chemistry_caches": chem_manifest,
        "grims": grims_manifest,
        "absorption": absorption_manifest,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (HERE / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs", "outputs", "all"), nargs="?", default="all")
    args = parser.parse_args()
    (HERE / "formal").mkdir(exist_ok=True)
    (HERE / "diagnostics").mkdir(exist_ok=True)
    chem_paths, chem_manifest = select_chem_caches()
    if args.stage in ("inputs", "all"):
        grims_manifest = build_grims_cache()
        absorption_manifest = build_absorption_cache()
        (HERE / "input_manifests.json").write_text(json.dumps({
            "chemistry": chem_manifest, "grims": grims_manifest, "absorption": absorption_manifest
        }, indent=2) + "\n")
        if args.stage == "inputs":
            return
    else:
        stored = json.loads((HERE / "input_manifests.json").read_text())
        grims_manifest = stored["grims"]
        absorption_manifest = stored["absorption"]
    with np.load(HERE / "grims_jja.npz", allow_pickle=False) as source:
        grims = {key: source[key] for key in source.files}
    with np.load(HERE / "absorption_jja.npz", allow_pickle=False) as source:
        absorption = {key: source[key] for key in source.files}
    formal_rows = formal_statistics(grims)
    formal_hashes = {
        "thermodynamic": build_formal_figure(grims, FORMAL_ROWS["thermodynamic"], "fig_main_thermodynamic_response_jja"),
        "surface_flux": build_formal_figure(grims, FORMAL_ROWS["surface_flux"], "fig_supp_surface_flux_response_jja"),
    }
    chemistry, variables, reference = load_chemistry(chem_paths, absorption)
    summary_rows = chemistry_summary(chemistry, variables, reference, grims["land"].astype(bool))
    emission_rows = build_emission_checks(chem_paths)
    diagnostic_hashes = {
        "aod": build_diagnostic_map(chemistry, [
            ("aod550_total", "Total AOD550", "1"), ("aod550_bc", "BC AOD550", "1"),
            ("aod550_so4", "Sulfate AOD550", "1")
        ], "aod550_jja_changes", grims["land"], reference["lat"], reference["lon"]),
        "loading": build_diagnostic_map(chemistry, [
            ("loading_bc_mg_m2", "BC loading", r"mg m$^{-2}$"),
            ("loading_so2_mg_m2", "SO2 loading", r"mg m$^{-2}$"),
            ("loading_so4_mg_m2", "SO4 loading", r"mg m$^{-2}$")
        ], "loading_jja_changes", grims["land"], reference["lat"], reference["lon"]),
        "absorption": build_diagnostic_map(chemistry, [
            ("aaod", "AAOD", "1"), ("atmabs", "ATMabs", r"W m$^{-2}$")
        ], "absorption_jja_changes", grims["land"], reference["lat"], reference["lon"]),
    }
    validation = {
        "formal_rows": len(formal_rows), "chemistry_rows": len(summary_rows),
        "formal_output_sha256": formal_hashes, "diagnostic_output_sha256": diagnostic_hashes,
        "all_formal_values_finite": all(np.isfinite(float(row[key])) for row in formal_rows for key in ("case_mean", "control_mean", "mean", "ci95_half", "p", "t")),
        "all_chemistry_values_finite": all(np.isfinite(float(row[key])) for row in summary_rows for key in ("control_mean", "case_mean", "difference", "ci95_half", "p", "t")),
        "ea_land_cells": int(grid_masks(reference["lat"], reference["lon"], grims["land"])["ea_land"].sum()),
        "reduction_cells": int(reference["reduction"].sum()),
        "emission_checks": emission_rows,
        "all_emission_checks_pass": all(row["status"] == "PASS" for row in emission_rows),
    }
    write_manifest(chem_manifest, grims_manifest, absorption_manifest, validation)
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == "__main__":
    main()
